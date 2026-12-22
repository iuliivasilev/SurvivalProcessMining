"""Подготовка входа survival одна для всех интерфейсов, поэтому
одинаковые входы дают одинаковый результат или одинаковую ошибку в evaluate_survival, evaluate,
SurvivalEvaluator и CrossValidator. Публичные и прежние внутренние имена api сохранены."""
import warnings

import numpy as np
import pandas as pd
import pytest

import survpm as sp


def quiet(func, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return func(*args, **kw)


@pytest.fixture(scope='module')
def data():
    log = sp.datasets.generate_ad_log(240, seed=11)
    train, test = log.split(seed=3)
    model = sp.ProcessModel().fit(train)
    oc = sp.metrics.Outcomes.from_log(test)
    grid = np.linspace(0, float(oc.durations.max()), 30)
    rate = np.random.default_rng(2).uniform(.05, .3, len(oc))
    S = np.exp(-np.outer(rate, grid))
    table = pd.DataFrame(dict(case_id=np.repeat(oc.case_ids, len(grid)), horizon=np.tile(grid, len(oc)),
                              survival=S.ravel()))
    risk = pd.Series(rate, index=oc.case_ids)
    return train, test, model, oc, grid, S, table, risk


@pytest.mark.parametrize('case', ['series', 'shuffled_series', 'array', 'horizons', 'rmst', 'km'])
def test_same_result_in_all_interfaces(data, case):
    train, test, model, oc, grid, S, table, risk = data
    order = np.random.default_rng(5).permutation(len(oc))
    kw = dict(series=dict(risk=risk), shuffled_series=dict(risk=risk.iloc[order]),
              array=dict(risk=risk.to_numpy()[order], case_ids=oc.case_ids[order]),
              horizons=dict(horizons=grid[3:20:4]), rmst=dict(rmst_horizon=float(grid[10])),
              km=dict(km_horizon=float(grid[15])))[case]
    metrics = ['c_index', 'ibs', 'km_sup', 'km_l1_days']
    preds = sp.metrics.SurvivalPredictions(S, grid, oc.case_ids)
    conditions = {k: v for k, v in kw.items() if k in ('horizons', 'rmst_horizon', 'km_horizon')}
    given = {k: v for k, v in kw.items() if k in ('risk', 'case_ids')}
    one = quiet(sp.evaluate_survival, preds, test, train=train, metrics=metrics, **kw)
    two = quiet(sp.evaluate, test=test, train=train, survival=preds, metrics=metrics, **kw)
    three = quiet(sp.metrics.SurvivalEvaluator(metrics, train=train, **conditions).evaluate, preds, test, **given)
    pd.testing.assert_frame_equal(one[['metric', 'value']], two[['metric', 'value']])
    pd.testing.assert_frame_equal(two[['metric', 'value']], three[['metric', 'value']])
    configs = [sp.metrics.evaluation_config(t)[0]['groups']['survival'] for t in (one, two, three)]
    for key in ('horizons', 'rmst_horizon', 'risk_horizon', 'km_horizon', 'n_objects', 'train_objects'):
        assert configs[0][key] == configs[1][key] == configs[2][key], key


@pytest.mark.parametrize('kw, match', [
    (dict(risk_horizon=5.), 'risk_horizon'),
    (dict(rmst_horizon=5.), 'rmst_horizon'),
])
def test_same_error_in_all_interfaces(data, kw, match):
    train, test, model, oc, grid, S, table, risk = data
    errors = []
    for call in (lambda: sp.evaluate_survival(table, test, train=train, risk=risk, metrics=['c_index'], **kw),
                 lambda: sp.evaluate(model, test, ['c_index'], train=train, risk=risk, **kw),
                 lambda: sp.evaluate(test=test, train=train, risk=risk, metrics=['c_index'], **kw),
                 lambda: sp.metrics.SurvivalEvaluator(['c_index'], **kw).evaluate(table, test, risk=risk)):
        with pytest.raises(ValueError, match=match) as info:
            quiet(call)
        errors.append(str(info.value))
    assert len(set(errors)) == 1, errors


def test_array_risk_without_ids_same_error(data):
    train, test, model, oc, grid, S, table, risk = data
    messages = []
    for call in (lambda: sp.evaluate_survival(risk=risk.to_numpy(), test=test, metrics=['c_index']),
                 lambda: sp.evaluate(test=test, risk=risk.to_numpy(), metrics=['c_index'])):
        with pytest.raises(ValueError, match='case_ids are required') as info:
            quiet(call)
        messages.append(str(info.value))
    assert messages[0] == messages[1]


def test_edge_and_task_use_the_same_survival_config(data):
    train, test, model, oc, grid, S, table, risk = data
    edge = sp.models.edges.ExponentialEdge().fit(oc.durations, oc.events)
    out = quiet(edge.evaluate, oc.durations, oc.events, metrics=['ibs', 'km_sup'], train=(oc.durations, oc.events))
    cfg = sp.metrics.evaluation_config(out)[0]['groups']['survival']
    ref = sp.metrics.evaluation_config(quiet(sp.evaluate_survival, table, test, train=train, metrics=['ibs']))[0]
    assert set(ref['groups']['survival']) <= set(cfg) | {'risk_scores'}


def test_evaluation_module_names_and_no_monkeypatching():
    import survpm.metrics.evaluation as api
    from survpm.metrics import core
    for name in ('COLUMNS', 'KEYS', 'SKIPPED', '_finish', '_concat', '_check_comparable', '_grid',
                 '_only_groups', 'edge_evaluate', 'ModelEvaluator', 'SurvivalEvaluator',
                 'Evaluator', 'evaluate', 'compare_survival', 'wide', 'best'):
        assert hasattr(api, name), name
    assert core.FunctionMetric.compute.__module__ == 'survpm.metrics.core'
    assert core.FunctionMetric.values.__module__ == 'survpm.metrics.core'


def test_km_horizon_in_evaluate_and_cv(data):
    train, test, model, oc, grid, S, table, risk = data
    h = float(grid[12])
    a = quiet(sp.evaluate, model, test, ['km_sup'], train=train, km_horizon=h)
    assert sp.metrics.evaluation_config(a)[0]['groups']['survival']['km_horizon'] == h
    cv = sp.CrossValidator(k=2, models={'exp': sp.ProcessModel()}, inductive=False).add_metrics('km_sup')
    out = quiet(cv.run, train, progress=None, km_horizon=1.)
    assert all(c['groups']['survival']['km_horizon'] == 1. for c in sp.metrics.evaluation_config(out))
