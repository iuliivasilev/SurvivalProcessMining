"""Регрессионные тесты системы оценки: риск, сопоставление, память, состояние метрик."""
import importlib.util
import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest

import survpm as sp
from survpm.metrics import time as tm

HAS_SKSURV = importlib.util.find_spec('sksurv') is not None


def quiet(func, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return func(*args, **kw)


def value(table, metric, model=None):
    rows = table.loc[(table.metric == metric) & ((table.model == model) if model else True), 'value']
    return float(rows.iloc[0])


@pytest.fixture(scope='module')
def log():
    return sp.datasets.generate_ad_log(240, seed=11)


# --- 3.1: compare_survival не заменяет заданный риск общим τ RMST -----------------------------------

def test_compare_keeps_given_risk():
    A = sp.metrics.SurvivalPredictions([[1, .4], [1, .6]], [0, 1], risk=[0, 1])
    B = sp.metrics.SurvivalPredictions([[1, .4, .4], [1, .6, 0]], [0, 1, 10], risk=[0, 1])
    alone = value(sp.evaluate_survival(A, durations=[1, 2], events=[1, 1], metrics=['c_index']), 'c_index')
    both = quiet(sp.metrics.compare_survival, {'A': A, 'B': B}, durations=[1, 2], events=[1, 1], metrics=['c_index'])
    assert alone == 0.0
    assert value(both, 'c_index', 'A') == alone and value(both, 'c_index', 'B') == 0.0


def test_compare_warns_when_risk_is_formed_differently():
    A = sp.metrics.SurvivalPredictions([[1, .4], [1, .6]], [0, 1], risk=[0, 1])
    C = sp.metrics.SurvivalPredictions([[1, .4, .4], [1, .6, 0]], [0, 1, 10])
    with pytest.warns(sp.metrics.ComparabilityWarning, match='formed differently'):
        out = sp.metrics.compare_survival({'A': A, 'C': C}, durations=[1, 2], events=[1, 1], metrics=['c_index'])
    assert value(out, 'c_index', 'A') == 0.0
    # у C риск −RMST на своей сетке (до 10): RMST 4.3 и 3.5, риск выше у второго объекта → 0
    assert value(out, 'c_index', 'C') == 0.0


def test_explicit_rmst_horizon_with_given_risk_is_an_error():
    A = sp.metrics.SurvivalPredictions([[1, .4], [1, .6]], [0, 1], risk=[0, 1])
    with pytest.raises(ValueError, match='rmst_horizon'):
        sp.evaluate_survival(A, durations=[1, 2], events=[1, 1], metrics=['c_index'], rmst_horizon=1)


# --- 3.2: риск-Series сопоставляется по case_id, не по позиции ---------------------------------------

def _frame(order, values=None):
    values = values or {'a': [1, .5], 'b': [1, .5]}
    return pd.DataFrame(dict(case_id=np.repeat(order, 2), horizon=[0, 1] * len(order),
                             survival=np.concatenate([values[c] for c in order])))


def test_risk_series_matched_by_case_id():
    out = sp.metrics.Outcomes([1, 2], [1, 1], ['a', 'b'])
    risk = pd.Series({'a': 1., 'b': 0.})
    got = [value(sp.evaluate_survival(_frame(o), out, risk=risk, metrics=['c_index']), 'c_index')
           for o in (['a', 'b'], ['b', 'a'])]
    assert got == [1.0, 1.0]
    direct = sp.metrics.SurvivalPredictions(np.ones((2, 2)) * [1, .5], [0, 1], ['b', 'a'], risk=risk)
    assert direct.risk.tolist() == [0., 1.]


def test_risk_series_with_wrong_ids_is_an_error():
    out = sp.metrics.Outcomes([1, 2], [1, 1], ['a', 'b'])
    with pytest.raises(ValueError, match='no risk score'):
        sp.evaluate_survival(_frame(['a', 'b']), out, risk=pd.Series({'a': 1.}), metrics=['c_index'])
    with pytest.raises(ValueError, match='unknown objects'):
        sp.evaluate_survival(_frame(['a', 'b']), out, risk=pd.Series({'a': 1., 'b': 0., 'c': 2.}),
                             metrics=['c_index'])
    with pytest.raises(ValueError, match='duplicated'):
        sp.evaluate_survival(_frame(['a', 'b']), out, risk=pd.Series([1., 0., 2.], index=['a', 'b', 'a']),
                             metrics=['c_index'])
    with pytest.raises(ValueError, match='no case_ids'):
        sp.metrics.SurvivalPredictions(np.ones((2, 2)) * [1, .5], [0, 1], risk=pd.Series({'a': 1., 'b': 0.}))


def test_all_survival_metrics_invariant_to_row_order():
    rng = np.random.default_rng(4)
    n, grid = 60, np.linspace(0, 20, 21)
    ids = [f'c{i}' for i in range(n)]
    rate = rng.uniform(.05, .3, n)
    T = rng.exponential(1 / rate)
    E = rng.random(n) < .8
    train = (rng.exponential(8, 200), rng.random(200) < .8)
    S = np.exp(-np.outer(rate, grid))
    table = pd.DataFrame(dict(case_id=np.repeat(ids, len(grid)), horizon=np.tile(grid, n), survival=S.ravel()))
    risk = pd.Series(rate, index=ids)
    test = sp.metrics.Outcomes(T, E, ids)
    names = [m for m in sp.available_metrics('survival').metric if m != 'logrank_p' or True]
    base = quiet(sp.evaluate_survival, table, test, train=train, risk=risk, metrics='survival')
    perm = rng.permutation(n)
    shuffled = table.set_index('case_id').loc[np.array(ids)[perm]].reset_index()
    again = quiet(sp.evaluate_survival, shuffled, test, train=train, risk=risk.iloc[rng.permutation(n)],
                  metrics='survival')
    assert len(base) and set(base.metric) <= set(names)
    pd.testing.assert_frame_equal(base.reset_index(drop=True), again.reset_index(drop=True))


# --- 3.3: KM-метрики без матрицы объекты × времена ---------------------------------------------------

def test_km_metrics_memory_is_linear_and_value_unchanged():
    rng = np.random.default_rng(0)
    n, grid = 20000, np.linspace(0, 60, 50)
    T, E = rng.exponential(10, n), np.ones(n, int)
    S = np.exp(-np.outer(rng.uniform(.08, .12, n), grid))
    tracemalloc.start()
    out = sp.evaluate_survival(S, times=grid, durations=T, events=E, metrics=['km_sup', 'km_l1_days'])
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 200e6                     # было ~9.6 ГБ (20 000 × 20 000 float64)
    # то же значение, что прямое среднее интерполированных кривых на 200 объектах
    small = sp.metrics.SurvivalPredictions(S[:200], grid)
    from survpm.metrics.survival import kaplan_meier
    t = np.unique(np.r_[0., grid[grid < T[:200].max()], np.sort(T[:200]), min(T[:200].max(), 60.)])
    t = t[t <= min(T[:200].max(), 60.)]
    km = kaplan_meier(T[:200], E[:200].astype(bool), t)
    direct = max(np.abs(small.at(t).mean(0) - km).max(), np.abs(small.at(t).mean(0) - np.r_[1., km[:-1]]).max())
    got = value(sp.evaluate_survival(S[:200], times=grid, durations=T[:200], events=E[:200], metrics=['km_sup']),
                'km_sup')
    assert got == pytest.approx(direct, abs=1e-12)
    assert np.isfinite(value(out, 'km_sup'))


# --- 3.4: только risk — считаются метрики, которым хватает риска --------------------------------------

@pytest.mark.skipif(not HAS_SKSURV, reason='c_index_ipcw needs scikit-survival')
def test_risk_only_with_survival_group(log):
    train, test = log.split(seed=3)
    ids = test.observation.case_id.to_numpy()
    risk = np.random.default_rng(1).normal(size=len(ids))
    out = quiet(sp.evaluate, test=test, train=train, risk=risk, case_ids=ids, metrics='survival')
    assert {'c_index', 'c_index_ipcw'} <= set(out.metric)
    single = sp.evaluate(test=test, train=train, risk=risk, case_ids=ids, metrics=['c_index_ipcw'])
    assert value(single, 'c_index_ipcw') == value(out, 'c_index_ipcw')
    reasons = sp.skipped(out).set_index('metric').reason.to_dict()
    assert reasons.get('ibs') == 'input'


def test_risk_only_c_index_in_survival_group_without_sksurv(log):
    train, test = log.split(seed=3)
    ids = test.observation.case_id.to_numpy()
    risk = np.random.default_rng(1).normal(size=len(ids))
    out = quiet(sp.evaluate, test=test, train=train, risk=risk, case_ids=ids, metrics='survival')
    assert 'c_index' in set(out.metric)


# --- 3.5, 3.6, 3.8: CrossValidator ------------------------------------------------------------------

def test_cv_horizons_as_list(log):
    cv = sp.CrossValidator(k=3, models={'exp': sp.ProcessModel()}, inductive=False).add_metrics('ibs')
    out = quiet(cv.run, log, progress=None, horizons=[1, 2, 3])
    assert len(out) == 3 and out.value.notna().all()
    for c in sp.metrics.evaluation_config(out):
        assert c['groups']['survival']['horizons'] == [1., 2., 3.]
    with pytest.raises(ValueError, match='strictly increasing'):
        quiet(cv.run, log, progress=None, horizons=[1, 3, 2])


class Counter(sp.SurvivalMetric):
    name = 'counter'
    needs = 'any'

    def __init__(self):
        super().__init__()
        self.calls = 0

    def compute(self, *args, **kwargs):
        self.calls += 1
        return self.calls


def test_metric_state_is_fresh_per_model_and_fold(log):
    cv = sp.CrossValidator(k=3, models={'a': sp.ProcessModel(), 'b': sp.ProcessModel()},
                           inductive=False).add_metrics(Counter())
    out = quiet(cv.run, log, progress=None)
    assert out.value.tolist() == [1.] * 6
    metric = Counter()
    A = sp.metrics.SurvivalPredictions(risk=[0, 1])
    table = quiet(sp.metrics.compare_survival, {'x': A, 'y': A}, durations=[1, 2], events=[1, 1], metrics=[metric])
    assert table.value.tolist() == [1., 1.] and metric.calls == 0


def test_cv_seed_argument(log):
    cv = sp.CrossValidator(k=2, models={'exp': sp.ProcessModel()}, inductive=False).add_metrics('c_index')
    out = quiet(cv.run, log, progress=None, seed=5)
    assert [c['seed'] for c in sp.metrics.evaluation_config(out)] == [5, 1005]
    default = quiet(cv.run, log, progress=None)
    assert [c['seed'] for c in sp.metrics.evaluation_config(default)] == [2026, 3026]


# --- 3.7: td-AUC на первом допустимом горизонте ------------------------------------------------------

@pytest.mark.skipif(not HAS_SKSURV, reason='td_auc needs scikit-survival')
def test_td_auc_at_first_event_time_matches_sksurv():
    from sksurv.metrics import cumulative_dynamic_auc
    from sksurv.util import Surv
    d, e = [1, 2, 3, 4], [1, 1, 1, 1]
    S = np.array([[.1], [.4], [.6], [.9]])
    auc, mean = tm.td_auc(d, e, d, e, 1 - S, [1])
    s = Surv.from_arrays(np.array(e, bool), np.array(d, float))
    assert mean == pytest.approx(float(cumulative_dynamic_auc(s, s, 1 - S, [1])[1])) == 1.0
    # граница сверху: горизонт ≥ max T теста не определён (у sksurv — ошибка)
    auc, mean = tm.td_auc(d, e, d, e, 1 - np.c_[S, S], [1, 4])
    assert auc[0] == 1.0 and np.isnan(auc[1])
