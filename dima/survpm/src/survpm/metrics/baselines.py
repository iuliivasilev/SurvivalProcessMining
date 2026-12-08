"""Внешние базовые модели и метрики для готовых объектов (не ProcessModel).

Каждая группа метрик принимает «свой» объект, поэтому с теми же метриками сравниваются чужие
методы::

    survival_metrics(curves, test, train)    # кривые S(t) любой модели: case_id, horizon, survival
    net_metrics((net, im, fm), test)         # любая сеть Петри PM4Py (Inductive Miner, …)
    log_metrics(synthetic, test)             # любой синтетический журнал после prepare

Базовые кривые выживания по времени до терминала от старта трассы (сети процесса нет):

* :func:`km_curves` — Каплан–Майер по train, одна кривая на всех;
* :func:`cox_curves` — Кокс (scikit-survival) по признакам на старте трассы;
* :func:`rsf_curves` — Random Survival Forest (scikit-survival) по тем же признакам.
"""
import numpy as np
import pandas as pd

from ..encoding import FeatureEncoder
from .common import outcomes, prepared
from .survival import kaplan_meier, survival_metrics  # noqa: F401  (часть API модуля)


def _long(case_ids, times, S):
    return pd.DataFrame(dict(case_id=np.repeat(np.asarray(case_ids, dtype=object), len(times)),
                             horizon=np.tile(times, len(case_ids)), survival=np.asarray(S, float).ravel()))


def km_curves(train, test, times):
    """Каплан–Майер по исходам train: одна и та же кривая для каждой трассы test."""
    times = np.asarray(times, float)
    tr, te = outcomes(prepared(None, train)), outcomes(prepared(None, test))
    S = kaplan_meier(tr.duration, tr.event.astype(bool), times)
    return _long(te.case_id, times, np.tile(S, (len(te), 1)))


def start_features(log, features):
    """Признаки каждой трассы на момент её первого события (последнее значение не позже)."""
    from ..features import values_at
    oc = outcomes(log)
    X = values_at(pd.DataFrame(dict(case_id=oc.case_id, time=oc.entry)), log, features)
    missing = [f for f in features if f not in X.columns]
    if missing:
        raise KeyError(f'Features not in the log: {missing}')
    return oc, X[list(features)].reset_index(drop=True)


def sksurv_curves(estimator, train, test, features, times, log_features=()):
    """Кривые любой модели scikit-survival (``fit(X, y)``, ``predict_survival_function``) по
    признакам на старте трассы; признаки кодируются :class:`~survpm.FeatureEncoder` по train."""
    from sksurv.util import Surv
    times = np.asarray(times, float)
    train, test = prepared(None, train), prepared(None, test)
    tr, X_tr = start_features(train, features)
    te, X_te = start_features(test, features)
    encoder = FeatureEncoder(log_features=log_features).fit(X_tr)
    y = Surv.from_arrays(tr.event.astype(bool).to_numpy(), np.maximum(tr.duration.to_numpy(float), 1e-6))
    estimator.fit(encoder.transform(X_tr), y)
    S = []
    for fn in estimator.predict_survival_function(encoder.transform(X_te)):
        low, high = fn.domain
        S.append(np.where(times < low, 1., fn(np.clip(times, low, high))))
    return _long(te.case_id, times, np.array(S))


def cox_curves(train, test, features, times, alpha=1., log_features=()):
    """Модель Кокса (``CoxPHSurvivalAnalysis``, штраф ``alpha``) по признакам на старте трассы."""
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    return sksurv_curves(CoxPHSurvivalAnalysis(alpha=alpha), train, test, features, times, log_features)


def rsf_curves(train, test, features, times, seed=0, log_features=(), **kw):
    """Random Survival Forest по признакам на старте трассы (``kw`` — параметры леса)."""
    from sksurv.ensemble import RandomSurvivalForest
    params = dict(n_estimators=200, min_samples_leaf=10, random_state=seed, n_jobs=-1)
    params.update(kw)
    return sksurv_curves(RandomSurvivalForest(**params), train, test, features, times, log_features)


def net_metrics(net, test, metrics=None, label='model'):
    """Метрики сети Петри ``(net, im, fm)`` на журнале ``test`` после ``prepare`` (PM4Py-метрики)."""
    from .net import PETRI, NetMetrics
    return NetMetrics(list(PETRI) if metrics is None else metrics).table(net, test, label)


def log_metrics(synthetic, test, metrics=None, label='model'):
    """Метрики журналов: синтетический журнал против ``test`` (оба после ``prepare``)."""
    from .logs import LogMetrics
    return LogMetrics(metrics).table(None, test, label, synthetic=synthetic)


__all__ = ['km_curves', 'cox_curves', 'rsf_curves', 'sksurv_curves', 'start_features',
           'survival_metrics', 'net_metrics', 'log_metrics']
