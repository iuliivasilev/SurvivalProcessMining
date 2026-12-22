"""Обёртка оценщика scikit-survival как модели времени ребра: :class:`SksurvEdge`."""
from copy import deepcopy

import numpy as np

from .edges import EdgeModel


class SksurvEdge(EdgeModel):
    """Любой оценщик scikit-survival с ``predict_survival_function`` (CoxPH, RSF, градиентный бустинг…)
    как :class:`~survpm.EdgeModel`: ``PerEdge(SksurvEdge(RandomSurvivalForest(n_estimators=100)))``.

    Нужны признаки (``fit(..., features=[...])``): без них оценщику не на чем учиться — используйте
    параметрическое ребро. S(t) у таких оценщиков ступенчатая, поэтому ``discrete = True``
    (правдоподобие по скачкам); после последнего времени обучения S(t) остаётся на последнем значении.
    Ребро без переходов в обучении не срабатывает никогда.
    """
    discrete = True

    def __init__(self, estimator):
        self.estimator = estimator
        self.model, self.never, self.domain = None, False, None

    def fit(self, durations, events, Z=None, **kw):
        from sksurv.util import Surv
        t, d = np.asarray(durations, float), np.asarray(events, bool)
        Z = np.empty((len(t), 0)) if Z is None else np.asarray(Z, float)
        if Z.shape[1] == 0:
            raise ValueError('SksurvEdge needs features: fit(log, features=[...]); without features use a '
                             'parametric edge ("weibull", "auto")')
        self.never = not d.any()
        if self.never:
            return self
        self.model = deepcopy(self.estimator).fit(Z, Surv.from_arrays(d, t))
        return self

    def survival(self, t, Z=None, **kw):
        t = np.atleast_1d(np.asarray(t, float))
        Z = np.zeros((1, 0)) if Z is None else np.asarray(Z, float)
        if self.never:
            return np.ones((len(Z), len(t)))
        if Z.shape[1] == 0:
            raise ValueError('SksurvEdge.survival needs the encoded features Z')
        out = np.empty((len(Z), len(t)))
        for i, fn in enumerate(self.model.predict_survival_function(Z)):
            lo, hi = fn.domain
            first = float(np.asarray(getattr(fn, 'x', [lo]))[0])   # до первого времени скачков S = 1
            values = fn(np.clip(t, lo, hi))
            out[i] = np.where(t < first, 1., values)
        return np.clip(out, 0., 1.)

    def describe(self):
        if self.never:
            return f'{type(self.estimator).__name__}: no transitions'
        return f'sksurv {type(self.estimator).__name__}'
