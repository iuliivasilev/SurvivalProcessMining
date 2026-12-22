"""Система оценки качества: общий контракт метрик, независимые входы, свои метрики."""
import importlib.util
import warnings

import numpy as np
import pandas as pd
import pytest

import survpm as sp
from survpm.metrics import (IncompatibleInput, MetricContractError, MissingDependency, MissingTrain,
                            MetricsSkippedWarning)


@pytest.fixture(scope='module')
def ad():
    log = sp.datasets.generate_ad_log(400, seed=11)
    train, test = log.split(seed=3)
    model = sp.ProcessModel().fit(train)
    return train, test, model


def quiet(func, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', MetricsSkippedWarning)
        return func(*args, **kw)


def values(table):
    return table.set_index('metric').value


def synthetic_survival(n=200, seed=0):
    rng = np.random.default_rng(seed)
    scale = rng.uniform(2, 8, n)
    T, C = rng.exponential(scale), rng.exponential(8, n)
    d, T = (T < C).astype(int), np.minimum(T, C)
    times = np.linspace(0, T.max(), 80)
    S = np.exp(-times[None, :] / scale[:, None])
    return T, d, times, S, scale


# --- 1, 2: модель и её готовые прогнозы ------------------------------------------------------------

def test_model_method_equals_function(ad):
    train, test, model = ad
    a = quiet(model.evaluate, test, ['survival', 'nll'])
    b = quiet(sp.evaluate, model, test, ['survival', 'nll'])
    pd.testing.assert_frame_equal(a, b)
    assert set(a.level) == {'survival', 'likelihood'}


def test_model_equals_its_precomputed_predictions(ad):
    train, test, model = ad
    oc = sp.metrics.outcomes(test)
    horizons = np.array([1., 2., 4., 6.])
    grid = np.unique(np.r_[np.linspace(0, oc.duration.max(), 400), horizons])
    curves = sp.metrics.survival_curves(model, test, grid)
    names = ['ibs', 'c_index', 'km_sup', 'km_l1_days', 'logrank_statistic']
    if importlib.util.find_spec('sksurv'):
        names.append('td_auc')
    own = values(sp.evaluate(model, test, names, horizons=horizons))
    ext = values(sp.evaluate_survival(curves, test, train=train, horizons=horizons, metrics=names))
    for name in names:
        assert own[name] == pytest.approx(ext[name], rel=1e-12), name
    # явный результат важнее модели (survival= вместо прогноза модели)
    mixed = values(sp.evaluate(model, test, names, horizons=horizons, survival=curves))
    assert mixed['ibs'] == pytest.approx(ext['ibs'])


# --- 3, 6, 7, 8: внешние прогнозы, форматы, порядок, ошибки ------------------------------------------

def test_external_survival_formats_and_order(ad):
    train, test, model = ad
    oc = sp.metrics.outcomes(test)
    times = np.linspace(0, oc.duration.max(), 50)
    rng = np.random.default_rng(1)
    S = np.exp(-times[None, :] * rng.uniform(.1, .5, (len(oc), 1)))
    ids = oc.case_id.to_numpy()
    by_array = values(sp.evaluate_survival(S, test, times=times, case_ids=ids, train=train))
    frame = pd.DataFrame(dict(case_id=np.repeat(ids, len(times)), horizon=np.tile(times, len(ids)),
                              survival=S.ravel()))
    by_frame = values(sp.evaluate_survival(frame.sample(frac=1, random_state=0), test, train=train))
    order = rng.permutation(len(ids))
    shuffled = values(sp.evaluate_survival(S[order], test, times=times, case_ids=ids[order], train=train))
    for name in by_array.index:
        assert by_array[name] == pytest.approx(by_frame[name]) == pytest.approx(shuffled[name]), name


def test_plain_survival_dataset_without_eventlog():
    T, d, times, S, scale = synthetic_survival()
    table = sp.evaluate_survival(S, durations=T, events=d, times=times, metrics=['c_index', 'km_sup'])
    # Истинная модель: C-index по кривым равен C-index по истинному риску 1/scale (−RMST монотонен по scale).
    truth = sp.evaluate_survival(risk=1 / scale, durations=T, events=d, metrics=['c_index'])
    assert values(table)['c_index'] == pytest.approx(values(truth)['c_index'])
    assert values(table)['c_index'] > .5
    risk = values(sp.evaluate_survival(risk=1 / scale, durations=T, events=d, metrics=['c_index']))
    assert risk['c_index'] == pytest.approx(values(table)['c_index'], abs=.05)
    with pytest.raises(IncompatibleInput, match='curves'):
        sp.evaluate_survival(risk=1 / scale, durations=T, events=d, metrics=['ibs'], train=(T, d))


def test_strict_validation(ad):
    train, test, model = ad
    oc = sp.metrics.outcomes(test)
    ids = oc.case_id.to_numpy()
    times = np.linspace(0, 5, 10)
    S = np.exp(-times[None, :] * np.ones((len(ids), 1)) * .2)
    with pytest.raises(ValueError, match='case_ids are required'):
        sp.evaluate_survival(S, test, times=times)
    with pytest.raises(ValueError, match='No predictions'):
        sp.evaluate_survival(S[1:], test, times=times, case_ids=ids[1:])
    with pytest.raises(ValueError, match='not in the test'):
        sp.evaluate_survival(S, test, times=times, case_ids=np.r_[ids[:-1], ['ghost']])
    with pytest.raises(ValueError, match='duplicated'):
        sp.evaluate_survival(S, test, times=times, case_ids=np.r_[ids[:-1], ids[:1]])
    with pytest.raises(ValueError, match='times'):
        sp.evaluate_survival(S, test, times=times[:-1], case_ids=ids)
    bad = S.copy()
    bad[0, 3] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        sp.evaluate_survival(bad, test, times=times, case_ids=ids)
    bad = S.copy()
    bad[0, 3] = 1.5
    with pytest.raises(ValueError, match=r'\[0, 1\]'):
        sp.evaluate_survival(bad, test, times=times, case_ids=ids)
    bad = S.copy()
    bad[0, 5] = bad[0, 4] + .1
    with pytest.raises(ValueError, match='non-increasing'):
        sp.evaluate_survival(bad, test, times=times, case_ids=ids)
    with pytest.raises(ValueError, match='increasing'):
        sp.evaluate_survival(S, test, times=times[::-1], case_ids=ids)
    frame = sp.metrics.SurvivalPredictions(S, times, ids).frame()
    with pytest.raises(ValueError, match='Missing predictions'):
        sp.evaluate_survival(frame.iloc[1:], test)
    with pytest.raises(ValueError, match='Duplicated'):
        sp.evaluate_survival(pd.concat([frame, frame.iloc[:1]]), test)
    with pytest.raises(ValueError, match='differ in length'):
        sp.evaluate_survival(S, durations=np.ones(3), events=[1, 0])
    # явный горизонт за сеткой прогноза — ошибка: прогноз не экстраполируется
    with pytest.raises(ValueError, match='not extrapolated'):
        sp.evaluate_survival(S, test, times=times, case_ids=ids, train=train, horizons=[2., 9.], metrics=['ibs'])
    # IPCW без train — ошибка при явном запросе, пропуск с причиной в группе
    with pytest.raises(MissingTrain, match='train'):
        sp.evaluate_survival(S, test, times=times, case_ids=ids, metrics=['ibs'])
    with pytest.warns(MetricsSkippedWarning, match='train'):
        table = sp.evaluate_survival(S, test, times=times, case_ids=ids)
    assert 'ibs' not in set(table.metric) and set(sp.skipped(table).reason) >= {'train'}


def test_censoring_and_no_events():
    T, d, times, S, _ = synthetic_survival()
    none = np.zeros_like(d)
    table = quiet(sp.evaluate_survival, S, durations=T, events=none, times=times, train=(T, d),
                  metrics=['c_index', 'ibs'])
    assert table.value.isna().all()
    assert set(sp.skipped(table).reason) == {'undefined'}


def test_harrell_and_ibs_match_sksurv_with_ties():
    sksurv = pytest.importorskip('sksurv.metrics')
    T, d, times, S, scale = synthetic_survival(300, seed=4)
    T = np.round(T, 1)                                     # одинаковые времена событий
    risk = np.round(1 / scale, 2)                          # и одинаковые риски
    ours = values(sp.evaluate_survival(risk=risk, durations=T, events=d, metrics=['c_index']))['c_index']
    ref = sksurv.concordance_index_censored(d.astype(bool), T, risk)[0]
    assert ours == pytest.approx(ref)
    from sksurv.util import Surv
    train = synthetic_survival(300, seed=5)
    horizons = np.linspace(1, 6, 12)
    ibs = values(sp.evaluate_survival(S, durations=T, events=d, times=times, horizons=horizons,
                                      train=(train[0], train[1]), metrics=['ibs']))['ibs']
    upper = train[0].max()                                 # объекты теста дольше train остаются (см. ниже)
    T2 = np.where(T >= upper, (horizons.max() + upper) / 2, T)
    est = np.array([np.interp(horizons, times, row) for row in S])
    ref = sksurv.integrated_brier_score(Surv.from_arrays(train[1].astype(bool), train[0]),
                                        Surv.from_arrays(d.astype(bool), T2), est, horizons)
    assert ibs == pytest.approx(ref)


# --- 4, 5: сети Петри и журналы ----------------------------------------------------------------------

def test_external_petri_net(ad):
    pm4py = pytest.importorskip('pm4py')
    train, test, model = ad
    net = pm4py.discover_petri_net_inductive(sp.adapters.to_pm4py_log(train.events))
    table = sp.metrics.evaluate_petri(net, test)
    assert set(table.metric) == {'fitness_token', 'precision_token', 'generalization', 'simplicity'}
    assert table.value.between(0, 1).all()
    # на завершённых трассах — то же, что fitness PM4Py
    complete = test.select(test.observation.loc[test.observation.event == 1, 'case_id'].tolist())
    ours = values(sp.metrics.evaluate_petri(net, complete, ['fitness_token']))['fitness_token']
    ref = pm4py.fitness_token_based_replay(sp.adapters.to_pm4py_log(complete.events), *net)['log_fitness']
    assert ours == pytest.approx(ref)
    with pytest.raises(IncompatibleInput, match='probabilities'):
        sp.metrics.evaluate_petri(net, test, ['uemsc'])
    with pytest.warns(MetricsSkippedWarning):
        assert set(sp.metrics.evaluate_petri(net, test, ['petri', 'stochastic']).level) == {'petri'}
    nets = sp.metrics.compare_petri({'inductive': net, 'model': model.to_pm4py(censoring=False)}, test, ['simplicity'])
    assert nets.model.tolist() == ['inductive', 'model']


def test_two_external_logs(ad):
    pytest.importorskip('ot')
    pytest.importorskip('jellyfish')
    train, test, model = ad
    a = sp.metrics.evaluate_log(train, test, ['emd', 'edge_ks'])
    b = train.compare(test, ['emd', 'edge_ks'])
    pd.testing.assert_frame_equal(a, b)
    frame = train.events[['case_id', 'activity', 'timestamp']]
    c = sp.metrics.evaluate_log(frame, test, ['emd'])
    assert values(c)['emd'] == pytest.approx(values(a)['emd'])
    same = values(sp.metrics.evaluate_log(test, test, ['emd', 'edge_ks']))
    assert same['emd'] == pytest.approx(0, abs=1e-9) and same['edge_ks'] == pytest.approx(0)
    assert set(sp.metrics.compare_logs({'train': train, 'test': test}, test, ['emd']).model) == {'train', 'test'}


def test_evaluate_with_results_of_different_algorithms(ad):
    pytest.importorskip('pm4py')
    pytest.importorskip('ot')
    train, test, model = ad
    import pm4py
    curves = sp.metrics.km_curves(train, test, np.linspace(0, 20, 40))
    net = pm4py.discover_petri_net_inductive(sp.adapters.to_pm4py_log(train.events))
    table = sp.evaluate(test=test, survival=curves, petri=net, log=train, train=train,
                        metrics=['c_index', 'fitness_token', 'emd'])
    assert table.metric.tolist() == ['c_index', 'fitness_token', 'emd']
    with pytest.raises(IncompatibleInput, match='requires a fitted probabilistic model'):
        sp.evaluate(test=test, survival=curves, metrics=['nll_per_interval'])
    with pytest.raises(IncompatibleInput, match='requires a fitted probabilistic model'):
        sp.evaluate_survival(curves, test, metrics=['nll_per_interval'])
    message = ("'nll' requires a fitted probabilistic model.\nSurvival predictions alone are insufficient.\n"
               'Use evaluate(model, test, metrics="nll").')
    with pytest.raises(ValueError) as error:
        sp.evaluate_survival(curves, test, metrics=['nll'])
    assert str(error.value) == message


# --- 12–17: свои метрики, Evaluator, реестр -------------------------------------------------------------

def test_function_and_class_metrics():
    T, d, times, S, _ = synthetic_survival()

    def events_share(predictions, test, **kwargs):
        return float(test.events.mean())

    def two(predictions, test):
        return {'a': 1, 'b': 2.5}

    class MeanS(sp.SurvivalMetric):
        name = 'mean_s'
        greater_is_better = None

        def compute(self, predictions, test, **context):
            return float(predictions.at([self.params.get('at', 1.)]).mean())

    table = sp.evaluate_survival(S, durations=T, events=d, times=times,
                                 metrics=['c_index', events_share, two, MeanS(at=2.)])
    v = values(table)
    assert v['events_share'] == pytest.approx(d.mean()) and v['two:a'] == 1 and v['two:b'] == 2.5
    assert v['mean_s'] == pytest.approx(np.exp(-2 / synthetic_survival()[4]).mean(), rel=1e-3)
    with pytest.raises(MetricContractError, match='number'):
        sp.evaluate_survival(S, durations=T, events=d, times=times,
                             metrics=[sp.metrics.metric(lambda p, t: 'text', name='returns_text')])
    with pytest.raises(ZeroDivisionError):                  # ошибка реализации не прячется в NaN
        sp.evaluate_survival(S, durations=T, events=d, times=times, metrics=[sp.metrics.metric(lambda p, t: 1 / 0,
                                                                                         name='bad')])


def test_registry_scope_conflicts_and_removal(ad):
    train, test, model = ad

    def share(predictions, test, **kw):
        return float(test.events.mean())

    with sp.metrics.metric_scope():
        sp.register_metric('event_share', share, group='survival', greater_is_better=None)
        assert sp.metric_info('event_share').group == 'survival'
        assert 'event_share' in set(sp.available_metrics('survival').metric)
        assert 'event_share' in set(model.evaluate(test, ['event_share']).metric)
        with pytest.raises(ValueError, match='already registered'):
            sp.register_metric('event_share', share, group='survival')
        sp.register_metric('event_share', share, group='survival', overwrite=True)
        with pytest.raises(ValueError, match='already registered'):
            sp.register_metric('ibs', share, group='survival', overwrite=True)
        with pytest.raises(ValueError, match='group name'):
            sp.register_metric('survival', share, group='survival')
        sp.metrics.unregister_metric('event_share')
        with pytest.raises(ValueError, match='Unknown metric'):
            model.evaluate(test, ['event_share'])
        with pytest.raises(ValueError, match='cannot be removed'):
            sp.metrics.unregister_metric('ibs')
        sp.register_metric('event_share_2', share, group='survival')
    assert 'event_share_2' not in set(sp.available_metrics().metric)      # scope вернул реестр


def test_missing_dependency_is_reported():
    T, d, times, S, _ = synthetic_survival()

    class NeedsGhost(sp.SurvivalMetric):
        name = 'ghost_metric'
        dependencies = ('no_such_package_xyz',)

        def compute(self, predictions, test, **context):
            return 0.

    with pytest.raises(MissingDependency, match='no_such_package_xyz'):
        sp.evaluate_survival(S, durations=T, events=d, times=times, metrics=[NeedsGhost()])
    with sp.metrics.metric_scope():
        sp.register_metric(NeedsGhost())
        with pytest.warns(MetricsSkippedWarning, match='dependency'):
            table = sp.evaluate_survival(S, durations=T, events=d, times=times, metrics='survival')
        assert 'ghost_metric' not in set(table.metric)


def test_custom_evaluator_and_metric_info():
    class CountEvaluator(sp.metrics.Evaluator):
        groups = ('custom',)

        def inputs(self, predictions, test=None, **kwargs):
            return {'custom': lambda: (predictions, test, {})}

    table = CountEvaluator([sp.metrics.metric(lambda model, log: len(log), name='n', group='custom')]).evaluate(
        'model', [1, 2, 3])
    assert values(table)['n'] == 3
    info = sp.metric_info('ibs')
    assert info.requires_train and info.greater_is_better is False and info.group == 'survival'
    assert sp.metric_info('logrank_p').greater_is_better is None
    assert set(sp.available_metrics().level) >= {'survival', 'likelihood', 'petri', 'stochastic', 'log',
                                                 'next_event', 'structure', 'recovery'}


# --- 11, 12: сравнение, лучшие, широкая таблица ------------------------------------------------------

def test_compare_survival_same_conditions_and_best():
    T, d, times, S, scale = synthetic_survival()
    good, bad = S, np.exp(-times[None, :] / 5. * np.ones((len(T), 1)))
    table = sp.metrics.compare_survival({'good': good, 'flat': bad}, durations=T, events=d, times=times,
                                train=(T, d), metrics=['c_index', 'ibs', 'km_sup'])
    assert table.model.unique().tolist() == ['good', 'flat']
    winners = sp.best(table).set_index('metric').best_model
    assert winners['c_index'] == 'good' and winners['ibs'] == 'good'
    w = sp.wide(table)
    assert w.shape == (3, 2)
    with pytest.raises(ValueError, match='Several values'):
        sp.wide(pd.concat([table, table]))
    # горизонты по умолчанию — одни на все модели
    ev = sp.metrics.SurvivalEvaluator(['ibs'], train=(T, d))
    fixed = ev.fixed(None, durations=T, events=d)
    assert fixed.horizons is not None and len(fixed.horizons) > 1


def test_compare_models_and_foreign_curves(ad):
    train, test, model = ad
    weibull = sp.ProcessModel(transitions='weibull').fit(train)
    table = quiet(sp.compare, {'exp': model, 'weibull': weibull}, test, ['nll', 'c_index'])
    assert set(table.model) == {'exp', 'weibull'} and set(table.level) == {'likelihood', 'survival'}
    grid = np.linspace(0, sp.metrics.outcomes(test).duration.max(), 30)    # сетка покрывает тест
    assert quiet(sp.evaluate_survival, sp.metrics.km_curves(train, test, grid), test,
                 train=train).value.notna().all()
    short = quiet(sp.evaluate_survival, sp.metrics.km_curves(train, test, np.linspace(0, 1, 5)),
                  test, train=train, metrics=['logrank_p'])
    assert short.value.isna().all() and 'extrapolation' in sp.skipped(short).message.iloc[0]
    def n_cases(m, log):
        return len(log.case_ids)
    assert values(sp.evaluate(model, test, [n_cases]))['n_cases'] == len(test.case_ids)
    assert values(sp.evaluate(model, test, 'nll')).index.tolist() == ['unseen_share', 'nll_per_interval',
                                                                     'nll_per_trace']


# --- 13, 18: задачи и кросс-валидация ---------------------------------------------------------------

def test_tasks_use_same_metrics(ad):
    train, test, model = ad
    task = sp.tasks.NextEventTask(times=[1., 3.], max_points=200, seed=0)
    with_train = task.evaluate(model, test, train=train)
    assert {'accuracy', 'c_index', 'ibs'} <= set(with_train.metric)
    with pytest.warns(MetricsSkippedWarning, match='train'):
        without = task.evaluate(model, test)
    assert 'ibs' not in set(without.metric)                # цензура из теста не используется

    def share(predictions, test, **kw):
        return float(test.events.mean())
    own = sp.tasks.NextEventTask(times=[1., 3.], max_points=200, metrics=['accuracy', share]).evaluate(model, test)
    assert set(own.metric) == {'accuracy', 'share', 'n_points'}


def test_cross_validator_with_own_metric_and_fold_train(ad):
    train, test, model = ad
    seen = []

    class TrainSize(sp.SurvivalMetric):
        name = 'train_size'
        needs = 'any'

        def compute(self, predictions, test, train=None, **context):
            seen.append(len(train))
            return float(len(train))

    log = sp.datasets.generate_ad_log(150, seed=2)
    cv = sp.CrossValidator(k=3, models={'exp': sp.ProcessModel()}, inductive=False)
    result = quiet(cv.add_metrics, 'nll', TrainSize()).run(log, progress=None)
    sizes = result.loc[result.metric == 'train_size'].value.tolist()
    assert len(sizes) == 3 and all(90 <= s <= 110 for s in sizes)       # train своего фолда (2/3 от 150)
    assert set(result.level) == {'likelihood', 'survival'}


# --- 10: методы классов ------------------------------------------------------------------------------

def test_class_methods(ad):
    train, test, model = ad
    forecaster = model.forecaster()
    a = forecaster.evaluate(test, ['c_index', 'km_sup'])
    b = sp.evaluate(model, test, ['c_index', 'km_sup'], forecaster=forecaster)
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(IncompatibleInput, match='Forecaster'):
        forecaster.evaluate(test, ['emd'])
    ref = sp.metrics.compare_networks(model, model)
    assert values(model.network.compare(model))['f1'] == ref['f1'] == 1.
    edge = sp.ExponentialEdge().fit(np.array([1., 2., 3., 4.]), np.array([1, 1, 0, 1]))
    t = edge.evaluate(np.array([1., 2.5, 5.]), np.array([1, 0, 1]), metrics=['nll_per_interval', 'c_index'])
    assert values(t)['nll_per_interval'] == pytest.approx(
        -edge.log_likelihood(np.array([1., 2.5, 5.]), np.array([1, 0, 1])) / 3)
    gen = sp.ModelGenerator(model, seed=0)
    pytest.importorskip('ot')
    assert values(gen.evaluate(test, ['emd']))['emd'] >= 0


# --- 20: дорогие расчёты не повторяются ----------------------------------------------------------------

def test_expensive_inputs_computed_once(ad, monkeypatch):
    train, test, model = ad
    calls = dict(survival=0, nll=0, generate=0)

    class Counting(sp.MarkovForecaster):
        uses_only_X = False

        def survival(self, *args, **kw):
            calls['survival'] += 1
            return super().survival(*args, **kw)

    original_nll = type(model).nll

    def nll(self, log):
        calls['nll'] += 1
        return original_nll(self, log)
    monkeypatch.setattr(type(model), 'nll', nll)
    import survpm.metrics.logs as logs
    original_sim = logs.simulate_like

    def sim(*args, **kw):
        calls['generate'] += 1
        return original_sim(*args, **kw)
    monkeypatch.setattr(logs, 'simulate_like', sim)
    metrics = ['c_index', 'ibs', 'km_sup', 'km_l1_days', 'logrank_statistic', 'logrank_p', 'nll', 'edge_ks']
    quiet(sp.evaluate, model, test, metrics, forecaster=Counting(model))
    assert calls == dict(survival=1, nll=1, generate=1)


# --- expm на SciPy 1.10 -------------------------------------------------------------------------------

def test_expm_large_rates_two_states():
    from survpm.forecasting import expm
    for a, b, t in [(1440., 0., 1.), (1440., 3., 5.), (2e4, 1e3, .5), (.2, .1, 3.)]:
        Q = np.array([[-a, a], [b, -b]])
        e = np.exp(-(a + b) * t)
        exact = np.array([[b + a * e, a - a * e], [b - b * e, a + b * e]]) / (a + b)
        np.testing.assert_allclose(expm(Q * t), exact, atol=1e-12)
    log = sp.EventLog.from_frame(pd.DataFrame(dict(case_id=['a', 'a'], activity=['A', 'D'], timestamp=[0, 0])),
                                 {k: k for k in ['case_id', 'activity', 'timestamp']}, time_unit='D').prepare(
        dict(starts=['A'], terminals=['D']))
    model = sp.ProcessModel().fit(log)
    S = sp.metrics.predicted_survival(model, log, np.array([0., 1e-3, 1.]))
    np.testing.assert_allclose(S, [[1., np.exp(-1440 * 1e-3), 0.]], atol=1e-12)


def test_named_metric_group():
    T, d, times, S, scale = synthetic_survival()
    one = sp.metrics.metric(lambda p, t: 1., name='one', group='survival')
    with sp.metrics.metric_scope():
        sp.metrics.register_metric_group('calibration', ['ibs', 'km_sup', one, 'nll'])
        table = quiet(sp.evaluate_survival, S, durations=T, events=d, times=times, train=(T, d),
                      metrics='calibration')
        assert table.metric.tolist() == ['ibs', 'km_sup', 'one']      # nll не применим к кривым — отброшен
        with pytest.raises(ValueError, match='already'):
            sp.metrics.register_metric_group('ibs', ['c_index'])
        with pytest.raises(ValueError, match='Unknown metric'):
            sp.metrics.register_metric_group('broken', ['no_such_metric'])
        sp.metrics.unregister_metric_group('calibration')
        with pytest.raises(ValueError, match='Unknown metric'):
            sp.evaluate_survival(S, durations=T, events=d, times=times, metrics='calibration')
    assert sp.metrics.core.REGISTRY.get_set('calibration') is None


def test_wide_keeps_only_existing_cells_and_best_reports_ties():
    table = pd.DataFrame(dict(level=['survival', 'survival', 'likelihood', 'survival', 'survival', 'likelihood'],
                              model=['a', 'a', 'a', 'b', 'b', 'b'],
                              metric=['ibs', 'c_index', 'nll_per_interval'] * 2,
                              value=[.2, .7, 3., .1, .7, np.nan]))
    w = sp.wide(table)
    assert w.shape == (3, 2)                                 # нет строк likelihood/ibs и survival/nll
    assert w.columns.tolist() == ['a', 'b'] and np.isnan(w.loc[('likelihood', 'nll_per_interval'), 'b'])
    b = sp.best(table).set_index('metric').best_model
    assert b['ibs'] == 'b' and b['c_index'] == 'a, b' and b['nll_per_interval'] == 'a'


def test_ipcw_metrics_keep_long_test_objects():
    # Объекты теста дольше всех в train не выбрасываются: на горизонтах до max T train они «ещё без события».
    sksurv = pytest.importorskip('sksurv.metrics')
    from sksurv.util import Surv
    T, d, times, S, scale = synthetic_survival(400, seed=7)
    tr, te = slice(0, 200), slice(200, None)
    T_tr, d_tr = np.minimum(T[tr], 6.), d[tr] * (T[tr] < 6.)      # train наблюдался короче: до 6 дней
    T, d = np.r_[T_tr, T[te]], np.r_[d_tr, d[te]]
    upper = T[tr].max()
    horizons = np.quantile(T[te][d[te] == 1], [.2, .4, .6])
    assert (T[te] >= upper).any() and horizons.max() < upper
    table = values(sp.evaluate_survival(S[te], durations=T[te], events=d[te], times=times, train=(T[tr], d[tr]),
                                        horizons=horizons, metrics=['ibs', 'td_auc', 'c_index_ipcw']))
    # эталон: те же объекты, у кого T ≥ max T train — время заменено точкой за последним горизонтом
    T2 = np.where(T[te] >= upper, (horizons.max() + upper) / 2, T[te])
    y_tr, y_te = Surv.from_arrays(d[tr].astype(bool), T[tr]), Surv.from_arrays(d[te].astype(bool), T2)
    S_h = np.stack([np.interp(horizons, times, row) for row in S[te]])
    assert table['ibs'] == pytest.approx(sksurv.integrated_brier_score(y_tr, y_te, S_h, horizons))
    assert table['td_auc'] == pytest.approx(sksurv.cumulative_dynamic_auc(y_tr, y_te, 1 - S_h, horizons)[1])
    # горизонт за пределами train — исключается с предупреждением
    with pytest.warns(UserWarning, match='beyond the train follow-up'):
        sp.evaluate_survival(S[te], durations=T[te], events=d[te], times=times, train=(T[tr], d[tr]),
                             horizons=np.r_[horizons, upper * 1.01], metrics=['ibs'])
