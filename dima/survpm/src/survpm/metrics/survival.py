"""Метрики выживания: насколько модель верно предсказывает время до терминала.

Все считаются по прогнозу «от старта» каждой тестовой трассы (``forecaster.survival`` на журнале,
обрезанном на первом событии) и по реальным исходам теста с цензурой:

* ``unseen_share``, ``nll_per_interval``, ``nll_per_trace`` — −log L тестовых интервалов
  (:meth:`ProcessModel.nll`); трассы с неизвестным переходом исключены, их доля — ``unseen_share``;
* ``km_sup``, ``km_l1_days`` — max и площадь |S̄_модели − S_KM теста| (S̄ — средняя по трассам кривая);
* ``logrank_statistic``, ``logrank_p`` — одновыборочный log-rank: наблюдённые завершения O против
  ожидаемых по модели E = Σ_i H_i(T_i); χ²(1) = (O − E)² / E;
* ``ibs`` — integrated Brier score с IPCW (нужен scikit-survival).
"""
import numpy as np
import pandas as pd
from scipy import stats

from .common import MetricGroup, outcomes, prepared

NLL = ('unseen_share', 'nll_per_interval', 'nll_per_trace')
CURVES = ('km_sup', 'km_l1_days', 'logrank_statistic', 'logrank_p', 'ibs')


def kaplan_meier(durations, events, times):
    """Оценка Каплана–Майера S(t) в точках ``times``."""
    durations, events = np.asarray(durations, float), np.asarray(events, bool)
    event_times = np.unique(durations[events])
    at_risk = np.array([(durations >= t).sum() for t in event_times])
    deaths = np.array([((durations == t) & events).sum() for t in event_times])
    S = np.cumprod(1 - deaths / np.maximum(at_risk, 1))
    position = np.searchsorted(event_times, np.asarray(times, float), side='right')
    return np.r_[1., S][position]


def predicted_survival(model, log, grid, forecaster=None):
    """S_i(t) от старта каждой трассы журнала: массив ``(трассы в порядке outcomes) × grid``.

    Одинаковые строки признаков на старте считаются один раз.
    """
    from ..forecasting import SimulationForecaster
    forecaster = forecaster if forecaster is not None else model.default_forecaster()
    oc = outcomes(log)
    at_start = log.cut(pd.Series(oc.entry.to_numpy(), index=oc.case_id))
    if isinstance(forecaster, SimulationForecaster):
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


class SurvivalMetrics(MetricGroup):
    """NLL, Каплан–Майер, log-rank, IBS. ``forecaster`` — прогноз (по умолчанию
    ``model.default_forecaster()``: Markov для экспоненциальных рёбер, иначе Grid);
    ``n_grid`` — точек на сетке времени."""
    level = 'survival'
    names = NLL + CURVES

    def __init__(self, metrics=None, forecaster=None, n_grid=400):
        super().__init__(metrics)
        self.forecaster, self.n_grid = forecaster, int(n_grid)

    def compute(self, model, test, forecaster=None, train=None, **context):
        out = {}
        if any(n in NLL for n in self.metrics):
            out.update(model.nll(test))
        if any(n in CURVES for n in self.metrics):
            out.update(self.curves(model, test, forecaster or self.forecaster, train))
        return out

    def curves(self, model, test, forecaster=None, train=None):
        log = prepared(model, test)
        oc = outcomes(log)
        T, d = oc.duration.to_numpy(float), oc.event.to_numpy(bool)
        if not len(oc) or T.max() <= 0:
            return {n: np.nan for n in CURVES}
        grid = np.linspace(0., T.max(), self.n_grid)
        S = predicted_survival(model, log, grid, forecaster)
        gap = np.abs(S.mean(axis=0) - kaplan_meier(T, d, grid))
        at_T = np.array([np.interp(t, grid, row) for t, row in zip(T, S)])
        expected = float(-np.log(np.clip(at_T, 1e-12, 1)).sum())
        observed = float(d.sum())
        statistic = (observed - expected) ** 2 / expected if expected > 0 else np.nan
        out = dict(km_sup=float(gap.max()), km_l1_days=float(np.trapezoid(gap, grid)),
                   logrank_statistic=statistic, logrank_p=float(stats.chi2.sf(statistic, 1)))
        if 'ibs' in self.metrics:
            out['ibs'] = self._ibs(model, train, T, d, grid, S)
        return out

    @staticmethod
    def _ibs(model, train, T, d, grid, S):
        from sksurv.metrics import integrated_brier_score
        from sksurv.util import Surv
        train = train if train is not None else getattr(model, 'train_log', None)
        if train is None:
            return np.nan
        tr = outcomes(prepared(model, train))
        # IPCW-веса по цензуре обучения: тестовые времена меньше последнего в обучении.
        keep = T < tr.duration.max()
        event_times = T[keep & d]
        if not len(event_times):
            return np.nan
        times = np.unique(np.quantile(event_times, np.linspace(.1, .8, 15)))
        times = times[(times > T[keep].min()) & (times < T[keep].max())]
        if len(times) < 2:
            return np.nan
        estimate = np.array([np.interp(times, grid, row) for row in S[keep]])
        return float(integrated_brier_score(Surv.from_arrays(tr.event.astype(bool), tr.duration),
                                            Surv.from_arrays(d[keep], T[keep]), estimate, times))
