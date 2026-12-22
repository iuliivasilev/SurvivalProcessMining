"""Оценка готовых прогнозов выживания (кривые S(t) и/или риск) без модели."""
from __future__ import annotations

import warnings
from collections.abc import Mapping

from ..data import Outcomes
from .. import inputs as _in
from ..results import ComparabilityWarning
from .base import Evaluator


class SurvivalEvaluator(Evaluator):
    """Оценка прогнозов выживания (кривые S(t) и/или риск) без модели.

    Термины во всём API оценки: ``times`` — сетка переданных прогнозов S; ``horizons`` — горизонты
    вычисления метрик (IBS, td-AUC, IPCW C; по умолчанию квантили времён событий теста);
    ``risk_horizon`` — риск для C-index ``1 − S(h)``; ``rmst_horizon`` — верхняя граница RMST для
    риска −RMST (по умолчанию конец сетки прогноза; в :meth:`compare` — общий для всех моделей);
    ``km_horizon`` — конец окна сравнения с Каплан–Майером. ``train`` — обучающие исходы (EventLog,
    :class:`Outcomes` или пара массивов): по ним оценивается распределение цензуры.
    """
    groups = ('survival',)

    def __init__(self, metrics='survival', horizons=None, train=None, label='model', risk_horizon=None, *,
                 rmst_horizon=None, km_horizon=None):
        super().__init__(metrics, label)
        self.risk_horizon, self.rmst_horizon = _in.risk_options(risk_horizon, rmst_horizon)
        self.horizons = _in._grid(horizons)
        self.train = Outcomes.coerce(train, 'train')
        self.km_horizon = _in._float(km_horizon)

    @staticmethod
    def _test(test, durations, events):
        if test is not None and durations is not None:
            raise ValueError('Pass either test or durations/events')
        if test is None:
            if durations is None or events is None:
                raise ValueError('Observed outcomes are required: test= (EventLog/Outcomes) or durations= and events=')
            return Outcomes(durations, events)
        return Outcomes.coerce(test)

    def fixed(self, test, durations=None, events=None, train=None, **kwargs):
        if self.horizons is not None:
            return self
        from copy import copy
        same = copy(self)
        tr = Outcomes.coerce(train, 'train') if train is not None else self.train
        same.horizons = _in._horizons(self._test(test, durations, events), tr)
        same._default_horizons = True
        return same

    def inputs(self, predictions, test=None, *, times=None, case_ids=None, risk=None, durations=None, events=None,
               train=None):
        outcomes = self._test(test, durations, events)
        train = Outcomes.coerce(train, 'train') if train is not None else self.train
        preds = _in.align_predictions(predictions, outcomes, times, case_ids, risk)
        explicit = self.horizons is not None and not getattr(self, '_default_horizons', False)
        made = _in.survival_input(preds, outcomes, train, horizons=self.horizons, explicit=explicit,
                                  risk_horizon=self.risk_horizon, rmst_horizon=self.rmst_horizon,
                                  km_horizon=self.km_horizon, auto_rmst=getattr(self, '_auto_rmst', False))
        return {'survival': lambda: made}

    def compare(self, items, test=None, **kwargs):
        """Как :meth:`Evaluator.compare`, плюс общий для всех моделей горизонт RMST и окно
        Каплан–Майера: если сетки прогнозов кончаются в разное время, берётся самая короткая
        (с :class:`ComparabilityWarning`), чтобы риск и KM-метрики считались на одном интервале.
        Общий горизонт RMST касается только моделей, у которых риск считается по кривым."""
        pairs = list(items.items()) if isinstance(items, Mapping) else [(f'model_{i}', x) for i, x in enumerate(items)]
        outcomes = self._test(test, kwargs.get('durations'), kwargs.get('events'))
        ends, given = {}, {}
        for name, x in pairs:
            p = _in.align_predictions(x, outcomes, kwargs.get('times'), kwargs.get('case_ids'), kwargs.get('risk'))
            given[name] = p.risk is not None and self.risk_horizon is None
            if p.has_curves:
                ends[name] = float(p.times[-1])
        if len(set(given.values())) > 1 and any(s.metric.name in ('c_index', 'c_index_ipcw') for s in self.selected()):
            text = ', '.join(f'{k}: {"given risk scores" if v else "risk from the curves"}' for k, v in given.items())
            warnings.warn(f'C-index risk is formed differently across the models ({text}); the values are not '
                          'directly comparable', ComparabilityWarning, stacklevel=2)
        from copy import copy
        same = copy(self)
        ends_rmst = {k: v for k, v in ends.items() if not given[k]}
        if len(set(ends.values())) > 1:
            text = ', '.join(f'{k}: {v:g}' for k, v in ends.items())
            changed = []
            if self.rmst_horizon is None and self.risk_horizon is None and len(set(ends_rmst.values())) > 1:
                same.rmst_horizon = min(ends_rmst.values())
                same._auto_rmst = True
                changed.append(f'RMST risk uses tau = {same.rmst_horizon:g}')
            if self.km_horizon is None:
                same.km_horizon = min(min(ends.values()), float(outcomes.durations.max()))
                changed.append(f'the Kaplan-Meier window ends at {same.km_horizon:g}')
            if changed:
                warnings.warn(f'Prediction grids end at different times ({text}); for equal conditions '
                              + ' and '.join(changed), ComparabilityWarning, stacklevel=2)
        return Evaluator.compare(same, pairs and dict(pairs), test, **kwargs)
