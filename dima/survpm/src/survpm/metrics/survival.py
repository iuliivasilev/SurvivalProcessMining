"""Метрики выживания: насколько модель верно предсказывает время до терминала.

Все считаются по прогнозу «от старта» каждой тестовой трассы (``forecaster.survival`` на журнале,
обрезанном на первом событии) и по реальным исходам теста с цензурой:

* ``unseen_share``, ``nll_per_interval``, ``nll_per_trace`` — −log L тестовых интервалов
  (:meth:`ProcessModel.nll`); трассы с неизвестным переходом исключены, их доля — ``unseen_share``;
* ``km_sup``, ``km_l1_days`` — max и площадь |S̄_модели − S_KM теста| (S̄ — средняя по трассам кривая);
* ``logrank_statistic``, ``logrank_p`` — одновыборочный log-rank: наблюдённые завершения O против
  ожидаемых по модели E = Σ_i H_i(T_i); χ²(1) = (O − E)² / E;
* ``ibs`` — integrated Brier score с IPCW (по распределению цензуры train).

Сами метрики — в :mod:`survpm.metrics.builtin` (группы ``survival`` и ``likelihood``); здесь —
Каплан–Майер и прогноз модели от старта.
"""
import numpy as np
import pandas as pd

from .common import outcomes, prepared  # noqa: F401

NLL = ('unseen_share', 'nll_per_interval', 'nll_per_trace')
CURVES = ('km_sup', 'km_l1_days', 'logrank_statistic', 'logrank_p', 'ibs')


def kaplan_meier(durations, events, times):
    """Оценка Каплана–Майера S(t) в точках ``times``."""
    durations, events = np.asarray(durations, float), np.asarray(events, bool)
    event_times = np.unique(durations[events])
    ordered = np.sort(durations)
    at_risk = len(durations) - np.searchsorted(ordered, event_times, side='left')
    deaths = np.unique(durations[events], return_counts=True)[1] if len(event_times) else np.array([], int)
    S = np.cumprod(1 - deaths / np.maximum(at_risk, 1))
    position = np.searchsorted(event_times, np.asarray(times, float), side='right')
    return np.r_[1., S][position]


def predicted_survival(model, log, grid, forecaster=None):
    """S_i(t) от старта каждой трассы журнала: массив ``(трассы в порядке outcomes) × grid``.

    Одинаковые строки признаков на старте считаются один раз, только если прогноз объявил
    ``uses_only_X = True`` (Markov, Grid); иначе — ``forecaster.survival`` по журналу.
    """
    forecaster = forecaster if forecaster is not None else model.forecaster()
    oc = outcomes(log)
    from ..tasks import prefixes
    points = oc[['case_id', 'entry']].rename(columns={'entry': 'time'}).assign(point_id=oc.case_id, position=0)
    at_start = prefixes(log, points)
    if not getattr(forecaster, 'uses_only_X', False):
        # прогноз может зависеть от журнала, даты или объекта: честный вызов по каждому объекту
        table = forecaster.survival(at_start, grid)
        S = table.pivot(index='case_id', columns='horizon', values='survival').reindex(index=oc.case_id, columns=grid)
        return S.to_numpy(float)
    X, _ = forecaster.features(at_start)
    columns = [c for c in X.columns if c not in ('case_id', 'time')]
    key = X[columns].astype(str).agg('|'.join, axis=1)
    unique = X.loc[~key.duplicated()].assign(case_id=key[~key.duplicated()].to_numpy()).reset_index(drop=True)
    table = forecaster._survival(unique, grid)
    curves = {k: part.survival.to_numpy(float) for k, part in table.groupby('case_id', sort=False)}
    by_case = dict(zip(X.case_id, key))
    return np.array([curves[by_case[c]] for c in oc.case_id])


def survival_curves(model, test, times, forecaster=None):
    """Кривые S(t) модели от старта каждой трассы теста: ``case_id, horizon, survival``.

    Удобно посчитать один раз и передать в :func:`survpm.evaluate_survival` вместе с кривыми
    других моделей.
    """
    log = prepared(model, test)
    oc = outcomes(log)
    times = np.asarray(times, float)
    S = predicted_survival(model, log, times, forecaster)
    return pd.DataFrame(dict(case_id=np.repeat(oc.case_id.to_numpy(), len(times)),
                             horizon=np.tile(times, len(oc)), survival=S.ravel()))
