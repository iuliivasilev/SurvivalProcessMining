"""forbid_mode, feature_effects, time_varying, предупреждения, save(keep_data), check, summary,
единый реестр, метрики по готовым объектам."""
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import survpm
from survpm import Network, PerEdge, ProcessModel


@pytest.fixture(scope='module')
def ad():
    return survpm.datasets.generate_ad_log(300, seed=3)


@pytest.fixture(scope='module')
def model(ad):
    return ProcessModel().fit(ad)


def _now(log):
    case = log.case_ids[0]
    t = log.events.loc[log.events.case_id == case, 'timestamp'].iloc[0]
    return log.cut(t).select([case])


def test_forbid_remove_waits_longer_and_methods_agree(ad, model):
    now, times = _now(ad), [1., 5., 20.]
    ren = survpm.SampleSelector(forbid=['C'])
    rem = survpm.SampleSelector(forbid=['C'], forbid_mode='remove')
    s_ren = survpm.MarkovForecaster(model, selector=ren).survival(now, times).survival.to_numpy()
    s_rem = survpm.MarkovForecaster(model, selector=rem).survival(now, times).survival.to_numpy()
    assert (s_rem >= s_ren - 1e-12).all() and s_rem[1] > s_ren[1]
    sim = survpm.SimulationForecaster(model, n_paths=4000, seed=1, selector=rem).survival(now, times).survival
    assert np.abs(sim.to_numpy() - s_rem).max() < .04
    grid = survpm.GridForecaster(model, selector=rem).survival(now, times).survival.to_numpy()
    assert np.abs(grid - s_rem).max() < .01
    path = survpm.ModelGenerator(model, selector=rem, seed=0).generate(now, horizon=60.)
    assert 'C' not in set(path.events.activity.iloc[1:])
    with pytest.raises(ValueError):
        survpm.SampleSelector(forbid_mode='drop')


def test_restrict_keeps_rates_of_other_edges(model):
    step = model.predict({'state': 'B'}, check_features=False)[0]
    sel = survpm.SampleSelector(forbid=[('B', 'C')], forbid_mode='remove')
    new = sel.transform(pd.DataFrame({'state': ['B']}), [step])[0]
    assert 'C' not in new.dst
    assert dict(zip(new.dst, new.rates)) == {d: r for d, r in zip(step.dst, step.rates) if d != 'C'}


def test_feature_effects_signs_follow_family():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(size=n)
    t = rng.exponential(1 / (.3 * np.exp(.8 * x)))         # больше x — быстрее
    iv = pd.DataFrame(dict(case_id=np.arange(n), src='A', dst='B', duration=t, observed=True, reason=''))
    net = Network.from_edges([('A', 'B')], ['A'], ['B'])
    X = pd.DataFrame({'x': x})
    for family in ['exponential', 'weibull']:
        effects = PerEdge(family).fit(iv, net, X).feature_effects()
        row = effects.loc[effects.feature == 'x'].iloc[0]
        assert row.time_ratio < 1 and row.effect == 'faster'


def test_time_varying_requires_exponential_and_features(ad):
    with pytest.raises(ValueError):
        ProcessModel().fit(ad, time_varying=True)


def test_time_varying_splits_at_measurements():
    t0 = pd.Timestamp('2025-01-01', tz='UTC')
    rows, meas = [], []
    rng = np.random.default_rng(1)
    for i in range(400):
        x0, x1 = 0., rng.choice([0., 3.])
        stay = rng.exponential(1 / (.2 * np.exp(.5 * x0)))
        change = 1.
        if stay > change:                                   # после замера риск другой
            stay = change + rng.exponential(1 / (.2 * np.exp(.5 * x1)))
            meas.append((f'c{i}', t0 + pd.Timedelta(change, unit='D'), 'lab', x1))
        meas.append((f'c{i}', t0, 'lab', x0))
        rows += [(f'c{i}', 'A', t0), (f'c{i}', 'B', t0 + pd.Timedelta(stay, unit='D'))]
    events = pd.DataFrame(rows, columns=['case_id', 'activity', 'timestamp'])
    measurements = pd.DataFrame(meas, columns=['case_id', 'timestamp', 'feature', 'value'])
    log = survpm.EventLog(events, pd.DataFrame(index=pd.Index(events.case_id.unique(), name='case_id')),
                          measurements).prepare({'starts': ['A'], 'terminals': ['B']})
    entry = ProcessModel().fit(log, features=['lab'])
    tv = ProcessModel().fit(log, features=['lab'], time_varying=True)
    assert len(tv.transitions.training) > len(entry.transitions.training)
    assert tv.features_at == 'now'
    assert tv.nll(log)['nll_per_interval'] < entry.nll(log)['nll_per_interval']
    effect = tv.feature_effects()
    assert effect.loc[effect.feature == 'lab', 'effect'].iloc[0] == 'faster'
    # неэкспоненциальные рёбра обучаются на кусках с отсечением слева
    wb = ProcessModel(transitions='weibull').fit(log, features=['lab'], time_varying=True)
    edge = wb.transitions.edges['A', 'B']
    assert abs(edge.shape - 1) < .2 and edge.coef[0] < 0       # истина экспоненциальная; лаб. ускоряет
    assert abs(wb.nll(log)['nll_per_interval'] - tv.nll(log)['nll_per_interval']) < .05


def test_feature_warnings(ad, model):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.predict({'state': 'A', 'Age': 50})
        model.predict({'state': 'A', 'Age': 50}, check_features=False)
    assert len(caught) == 1 and 'without features' in str(caught[0].message)


def test_save_without_data(tmp_path, model, ad):
    full, small = tmp_path / 'full.pkl', tmp_path / 'small.pkl'
    model.save(full)
    model.save(small, keep_data=False)
    assert os.path.getsize(small) < os.path.getsize(full)
    loaded = ProcessModel.load(small)
    assert loaded.fitted and not hasattr(loaded, 'train_log')
    assert loaded.nll(ad) == model.nll(ad)
    assert (loaded.edges_table().n_completed == model.edges_table().n_completed).all()
    with pytest.raises(ValueError, match='train='):
        loaded.to_sdfa(censoring=True)


def test_summary_and_repr(ad):
    auto = ProcessModel(transitions='auto').fit(ad)
    table = auto.summary()
    assert {'family', 'model', 'p'} <= set(table.columns)
    assert 'auto' in repr(auto) and 'fitted' in repr(auto)


def test_check_finds_problems():
    t0 = pd.Timestamp('2025-01-01', tz='UTC')
    events = pd.DataFrame([('a', 'A', t0), ('a', 'A', t0), ('a', 'B', t0 + pd.Timedelta(1, unit='D')),
                           ('a', 'C', t0 + pd.Timedelta(2, unit='D')), ('b', 'X', t0), ('c', 'A', t0)],
                          columns=['case_id', 'activity', 'timestamp'])
    log = survpm.EventLog(events, pd.DataFrame(index=pd.Index(['a', 'b', 'c'], name='case_id')),
                          pd.DataFrame(columns=['case_id', 'timestamp', 'feature', 'value']))
    issues = set(log.check({'starts': ['A'], 'terminals': ['B']}).issue)
    assert {'duplicate_event', 'no_start', 'after_terminal', 'censoring_at_last_event'} <= issues
    assert log.check().issue.tolist() == ['duplicate_event']


def test_single_registry():
    class Constant(survpm.ExponentialEdge):
        pass
    survpm.register_edge_model('todo_constant', Constant)
    model = ProcessModel(transitions='todo_constant')
    assert isinstance(model.transitions, PerEdge) and model.transitions.edge == 'todo_constant'
    with pytest.raises(ValueError):
        survpm.register_edge_model('todo_constant', Constant)
    with pytest.raises(TypeError):
        ProcessModel(transitions=survpm.models.ParametricEdge)


def test_metrics_for_foreign_objects(ad, model):
    pytest.importorskip('sksurv')
    from survpm.metrics import km_curves, survival_curves
    train, test = ad.split(seed=1)
    fitted = ProcessModel().fit(train)
    oc = survpm.metrics.outcomes(test)
    grid = np.linspace(0, oc.duration.max(), 150)
    own = survpm.evaluate_survival(survival_curves(fitted, test, grid), test, train=train, label='own')
    inside = fitted.evaluate(test, ['km_sup', 'km_l1_days'], train=train).set_index('metric').value
    assert own.set_index('metric').value['km_sup'] == pytest.approx(inside['km_sup'], abs=.01)
    km = survpm.evaluate_survival(km_curves(train, test, grid), test, train=train, label='km')
    assert set(km.metric) >= {'km_sup', 'ibs'} and km.value.notna().all()
    synthetic = survpm.metrics.simulate_like(fitted, test, seed=0)
    pytest.importorskip('jellyfish')
    pytest.importorskip('ot')
    log_table = survpm.metrics.evaluate_log(synthetic, test, ['emd', 'edge_ks'])
    assert log_table.value.notna().all()


def test_forbid_remove_with_fitted_choice_model_equals_renormalize():
    log = survpm.datasets.generate_ad_log(300, seed=1, loss_mean_days=10)
    model = survpm.ProcessModel(transitions=survpm.ChoiceThenTimeTransitions()).fit(log)
    now = log.select(log.observation.query('event == 0').case_id.iloc[:5])       # elapsed > 0
    curves = [model.forecaster(selector=survpm.SampleSelector(forbid=[('B', 'A')], forbid_mode=mode))
              .survival(now, [1, 7, 30]).survival for mode in ('renormalize', 'remove')]
    np.testing.assert_allclose(*curves, atol=1e-9)
    generated = survpm.ModelGenerator(model, selector=survpm.SampleSelector(forbid=[('B', 'A')], forbid_mode='remove'),
                                      seed=1).generate(50)
    moves = generated.intervals()
    assert not ((moves.src == 'B') & (moves.dst == 'A')).any()


def test_edges_table_and_plot_with_selector():
    log = survpm.datasets.generate_ad_log(300, seed=1, loss_mean_days=10)
    model = survpm.ProcessModel().fit(log)
    plain = model.edges_table().set_index(['src', 'dst'])
    for mode in ('renormalize', 'remove'):
        rule = survpm.SampleSelector(forbid=['C'], forbid_mode=mode)
        table = model.edges_table(selector=rule).set_index(['src', 'dst'])
        assert table.p['A', 'C'] == 0 and table.p['A', 'B'] == pytest.approx(1)
        # remove: из A остаётся только интенсивность A→B; renormalize: время выхода прежнее
        expected = 1 / plain.rate['A', 'B'] if mode == 'remove' else plain.mean_days['A', 'B']
        assert table.mean_days['A', 'B'] == pytest.approx(expected)
    pytest.importorskip('graphviz')
    source = model.plot(selector=rule).source
    assert source.count('label=removed') == 2 and 'unreachable' in source
    assert 'removed' not in model.plot().source


@pytest.mark.parametrize("elapsed", [0., 3.])
@pytest.mark.parametrize("edge, params", [("exponential", (5., 0.02)), ("weibull", (5., 0.02))])
def test_choice_step_mean_time_matches_the_full_grid(edge, params, elapsed):
    """Ускоренное среднее время шага совпадает с базовым интегралом по всей сетке."""
    from survpm.models.choice import ChoiceEdgeStep
    from survpm.models.edges import edge_model
    from survpm.steps import StepDistribution

    rng = np.random.default_rng(0)
    models = [edge_model(edge).fit(rng.exponential(1 / rate, 300), np.ones(300), np.empty((300, 0))) for rate in params]
    step = ChoiceEdgeStep(["B", "C"], [0.4, 0.6], models, np.empty((1, 0)), elapsed)
    for j in range(2):
        assert step.mean_time(j) == pytest.approx(StepDistribution.mean_time(step, j), rel=1e-9)
