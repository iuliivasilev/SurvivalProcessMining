"""Регрессионные тесты системы оценки."""
import importlib.util
import json
import warnings

import numpy as np
import pandas as pd
import pytest

import survpm as sp
from survpm.metrics import time as tm
from survpm.metrics.core import IncompatibleInput, MetricsSkippedWarning, MissingDependency, MissingTrain

HAS_SKSURV = importlib.util.find_spec('sksurv') is not None


@pytest.fixture(scope='module')
def ad():
    log = sp.datasets.generate_ad_log(400, seed=11)
    train, test = log.split(seed=3)
    model = sp.ProcessModel().fit(train)
    return train, test, model


def quiet(func, *args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return func(*args, **kw)


def value(table, metric):
    return float(table.loc[table.metric == metric, 'value'].iloc[0])


def brute_c(t, e, r):
    c = p = 0.
    for i in range(len(t)):
        if not e[i]:
            continue
        for j in range(len(t)):
            if t[i] < t[j] or (t[i] == t[j] and not e[j]):
                p += 1
                c += 1. if r[i] > r[j] else .5 if r[i] == r[j] else 0.
    return c / p if p else np.nan


# --- 1.1: CrossValidator — train и всё зависящее от данных только из своего фолда ---------------------

class _Seen(sp.SurvivalMetric):
    name = 'seen_ids'
    needs = 'any'

    def __init__(self, store):
        super().__init__()
        self.store = store

    def clone(self):           # сборщик намеренно общий для всех фолдов (контракт Metric.clone)
        return self

    def compute(self, predictions, test, train=None, **context):
        self.store.append((frozenset(map(str, train.case_ids)), frozenset(map(str, test.case_ids))))
        return 0.


def test_cv_rejects_external_train_and_fixed_results():
    log = sp.datasets.generate_ad_log(150, seed=2)
    cv = quiet(sp.CrossValidator(k=3, models={'exp': sp.ProcessModel()}, inductive=False).add_metrics, 'c_index')
    for key, val in [('train', log), ('risk', np.zeros(150)), ('survival', pd.DataFrame()), ('synthetic', log)]:
        with pytest.raises(ValueError, match=f'does not take {key}='):
            cv.run(log, progress=None, **{key: val})
    model = sp.ProcessModel().fit(log)
    with pytest.raises(ValueError, match='function model -> forecaster'):
        cv.run(log, progress=None, forecaster=sp.SimulationForecaster(model, n_paths=20, seed=0))


def test_cv_folds_see_exactly_their_train_and_test_ids():
    log = sp.datasets.generate_ad_log(150, seed=2)
    store = []
    cv = sp.CrossValidator(k=3, models={'exp': sp.ProcessModel()}, inductive=False)
    result = quiet(cv.add_metrics(_Seen(store)).run, log, progress=None)
    folds = cv.folds_
    assert len(store) == 3
    for index, (train_ids, test_ids) in enumerate(store):
        part = folds.loc[folds.fold == index]
        assert train_ids == set(map(str, part.loc[part.role == 'train', 'case_id']))
        assert test_ids == set(map(str, part.loc[part.role == 'test', 'case_id']))
        assert not train_ids & test_ids
    config = sp.metrics.evaluation_config(result)
    assert [c['fold'] for c in config] == [0, 1, 2]
    assert [c['train_ids']['n'] for c in config] == [len(s[0]) for s in store]


def test_cv_forecaster_factory_gets_the_fold_model():
    log = sp.datasets.generate_ad_log(120, seed=4)
    models = []

    def factory(model):
        models.append(model)
        return sp.SimulationForecaster(model, n_paths=30, seed=0)
    cv = quiet(sp.CrossValidator(k=2, models={'exp': sp.ProcessModel()}, inductive=False).add_metrics, 'km_sup')
    quiet(cv.run, log, progress=None, forecaster=factory)
    assert len(models) == 2 and models[0] is not models[1]
    sizes = sorted(len(m.train_log.observation) for m in models)
    assert sizes == sorted(cv.folds_.loc[cv.folds_.role == 'train'].groupby('fold').size())


# --- 1.2: evaluate учитывает переданный risk ---------------------------------------------------------

def test_evaluate_uses_given_risk(ad, monkeypatch):
    train, test, model = ad
    oc = sp.metrics.Outcomes.from_log(test)
    perfect = pd.Series(-oc.durations + 1e-6 * np.arange(len(oc)), index=oc.case_ids)
    for risk, expected in [(perfect, 'perfect'), (-perfect, 'reverse'), (perfect * 0, 'constant')]:
        own = value(sp.evaluate(model, test, 'c_index', risk=risk), 'c_index')
        ref = value(sp.evaluate_survival(risk=risk.to_numpy(), case_ids=risk.index, test=test,
                                         metrics=['c_index']), 'c_index')
        assert own == pytest.approx(ref)
        assert {'perfect': own > .99, 'reverse': own < .01, 'constant': own == .5}[expected]
    # массив с case_ids в другом порядке — сопоставление по идентификаторам
    order = np.random.default_rng(0).permutation(len(oc))
    shuffled = sp.evaluate(model, test, 'c_index', risk=perfect.to_numpy()[order], case_ids=oc.case_ids[order])
    assert value(shuffled, 'c_index') > .99
    # только C-index и дан risk — модель не прогнозирует
    import survpm.metrics.inputs as api        # прогноз модели живёт в inputs
    monkeypatch.setattr(api, '_model_survival', lambda *a, **k: (_ for _ in ()).throw(AssertionError('forecast')))
    assert value(sp.evaluate(model, test, 'c_index', risk=perfect), 'c_index') > .99


def test_evaluate_risk_with_curves_and_bad_combinations(ad):
    train, test, model = ad
    oc = sp.metrics.Outcomes.from_log(test)
    perfect = pd.Series(-oc.durations, index=oc.case_ids)
    both = quiet(sp.evaluate, model, test, ['c_index', 'km_sup'], risk=perfect)
    alone = quiet(sp.evaluate, model, test, ['km_sup'])
    assert value(both, 'c_index') > .99 and value(both, 'km_sup') == pytest.approx(value(alone, 'km_sup'))
    with pytest.raises(ValueError, match='case_ids'):
        sp.evaluate(model, test, 'c_index', risk=perfect.to_numpy())
    with pytest.raises(ValueError, match='refer to risk'):
        sp.evaluate(model, test, 'c_index', case_ids=oc.case_ids)
    curves = sp.metrics.SurvivalPredictions(np.ones((len(oc), 2)) * [1, .5], [0, 5], oc.case_ids)
    with pytest.raises(ValueError, match='forecaster= would not be used'):
        sp.evaluate(model, test, 'c_index', survival=curves, forecaster=model.forecaster())
    with pytest.raises(ValueError, match='risk_horizon'):
        sp.evaluate(model, test, 'c_index', risk=perfect, risk_horizon=2.)
    with pytest.raises(ValueError, match='state_mapping'):
        sp.evaluate(model, test, 'c_index', state_mapping={'a': 'b'})


# --- 1.3: одна проверка сеток для всех ---------------------------------------------------------------

S3 = np.array([[1, .9, .6, .1]] * 3)
KW3 = dict(predictions=S3, times=[0, 1, 2, 3], durations=[1, 2, 4], events=[1, 1, 1], train=([1, 2, 5], [1, 1, 1]))


@pytest.mark.parametrize('horizons, match', [([1, 3, 2], 'strictly increasing'), ([1, 1], 'duplicates'),
                                             ([1, 3, 1], 'strictly increasing'), ([1, np.nan], 'NaN'),
                                             ([-1, 2], 'non-negative'), ([[1, 2]], 'one-dimensional'),
                                             ([1, np.inf], 'infinite')])
def test_bad_horizons_are_rejected_everywhere(ad, horizons, match):
    train, test, model = ad
    with pytest.raises(ValueError, match=match):
        sp.evaluate_survival(**KW3, metrics=['ibs'], horizons=horizons)
    with pytest.raises(ValueError, match=match):
        sp.metrics.SurvivalEvaluator(horizons=horizons)
    with pytest.raises(ValueError, match=match):
        sp.evaluate(model, test, 'ibs', horizons=horizons)
    with pytest.raises(ValueError, match=match):
        sp.tasks.LandmarkTask([0.]).evaluate(model, test, times=horizons)
    with pytest.raises(ValueError, match=match):
        tm.integrated_brier([1, 2], [1, 1], np.zeros((2, len(np.ravel(horizons)))), horizons, lambda x, left=False: 1.)


def test_sorted_horizons_and_single_horizon():
    assert value(sp.evaluate_survival(**KW3, metrics=['ibs'], horizons=[1, 2, 3]), 'ibs') == pytest.approx(.285)
    one = sp.evaluate_survival(**KW3, metrics=['ibs'], horizons=[2])
    G = tm.censoring_survival([1, 2, 5], [1, 1, 1])
    brier = tm.brier([1, 2, 4], [1, 1, 1], 1 - S3[:, 2], 2., G)
    assert value(one, 'ibs') == pytest.approx(brier)
    assert sp.metrics.evaluation_config(one)[0]['groups']['survival']['ibs_mode'] == 'brier at a single horizon'


# --- 1.4: IBS и распределение цензуры при совпадающих временах ---------------------------------------

def test_ibs_review_example():
    table = sp.evaluate_survival(predictions=np.full((3, 2), .5), times=[1, 2], durations=[.5, 1.5, 3],
                                 events=[1, 1, 1], train=([1, 1, 2, 4], [1, 0, 1, 1]), metrics=['ibs'],
                                 horizons=[1, 2])
    assert value(table, 'ibs') == pytest.approx(1 / 3)
    G = tm.censoring_survival([1, 1, 2, 4], [1, 0, 1, 1])
    assert G([.5, 1, 3]).tolist() == pytest.approx([1, 2 / 3, 2 / 3])     # событие в 1 выбыло раньше цензуры


@pytest.mark.skipif(not HAS_SKSURV, reason='scikit-survival is not installed')
def test_censoring_and_brier_match_sksurv_on_discrete_time():
    from sksurv.metrics import brier_score, integrated_brier_score
    from sksurv.nonparametric import CensoringDistributionEstimator
    from sksurv.util import Surv
    rng = np.random.default_rng(7)
    for _ in range(40):
        n = 80
        T = rng.integers(1, 9, n).astype(float)                        # много совпадений
        E = rng.random(n) < rng.choice([.4, .7, 1.])                    # в т. ч. без цензуры
        if E.all():
            T[-1], E[-1] = T.max() + 1, True
        if not E.any():
            E[0] = True
        G = tm.censoring_survival(T, E)
        ref = CensoringDistributionEstimator().fit(Surv.from_arrays(E, T))
        x = np.linspace(0, T.max() - 1e-9, 50)
        assert G(x) == pytest.approx(ref.predict_proba(x))
        # тест: события в полуцелые моменты (не совпадают с цензурами train) и цензуры в целые
        Tt = rng.integers(1, 8, 60) + np.where(rng.random(60) < .7, .5, 0.)
        Et = Tt % 1 > 0
        if not Et.any():
            continue
        horizons = np.array([2., 3., 4.5, 6.])
        horizons = horizons[horizons < min(T.max(), Tt.max())]
        if len(horizons) < 2:
            continue
        S = np.clip(1 - np.outer(rng.random(60), horizons) / 10, 0, 1)
        S = np.minimum.accumulate(S, axis=1)
        train_s, test_s = Surv.from_arrays(E, T), Surv.from_arrays(Et, np.minimum(Tt, T.max() - .25))
        Ttest = np.minimum(Tt, T.max() - .25)
        ours = [tm.brier(Ttest, Et, 1 - S[:, j], h, G) for j, h in enumerate(horizons)]
        assert ours == pytest.approx(brier_score(train_s, test_s, S, horizons)[1])
        ibs = value(sp.evaluate_survival(S, times=horizons, durations=Ttest, events=Et, train=(T, E.astype(int)),
                                         horizons=horizons, metrics=['ibs']), 'ibs')
        assert ibs == pytest.approx(integrated_brier_score(train_s, test_s, S, horizons))


def test_event_weight_uses_left_limit_documented_difference():
    """Событие теста точно в момент цензуры train: вес 1/G(T−) (событие наблюдается при C ≥ T)."""
    T_train, E_train = [1, 2, 2, 3, 4], [1, 0, 1, 1, 1]
    G = tm.censoring_survival(T_train, E_train)
    assert float(G(2., left=True)) == 1. and float(G(2.)) == pytest.approx(2 / 3)
    b = tm.brier([2., 3.5], [1, 1], [.4, .2], 2.5, G)
    assert b == pytest.approx(((1 - .4) ** 2 / 1. + .2 ** 2 / float(G(2.5))) / 2)


# --- 1.5: KM-метрики на общей области, точно ------------------------------------------------------------

def test_km_metrics_no_false_perfect_score():
    table = sp.evaluate_survival(predictions=np.ones((2, 1)), times=[10], durations=[1, 2], events=[1, 1],
                                 metrics=['km_sup', 'km_l1_days'])
    assert value(table, 'km_sup') == pytest.approx(1.) and value(table, 'km_l1_days') == pytest.approx(.5)


def test_km_metrics_sparse_grid_exact():
    T, E = np.array([1., 2., 3., 4.]), np.ones(4, int)
    S = np.array([[1., 0.]] * 4)                                      # S̄ = 1 − t/4 совпадает с KM в узлах 0 и 4
    table = sp.evaluate_survival(S, times=[0, 4], durations=T, events=E, metrics=['km_sup', 'km_l1_days'])
    assert value(table, 'km_sup') == pytest.approx(.25)
    fine = np.linspace(0, 4, 400001)
    from survpm.metrics.survival import kaplan_meier
    numeric = np.trapezoid(np.abs((1 - fine / 4) - kaplan_meier(T, E, fine)), fine) if hasattr(np, 'trapezoid') \
        else np.trapz(np.abs((1 - fine / 4) - kaplan_meier(T, E, fine)), fine)
    assert value(table, 'km_l1_days') == pytest.approx(numeric, abs=1e-4) and numeric == pytest.approx(.5, abs=1e-4)
    # сетка прогноза короче наблюдения: окно до конца сетки, записано в конфигурацию
    short = sp.evaluate_survival(np.array([[1., .5]] * 4), times=[0, 2], durations=T, events=E, metrics=['km_sup'])
    assert sp.metrics.evaluation_config(short)[0]['groups']['survival']['km_window'] == [0., 2.]
    zero = quiet(sp.evaluate_survival, np.ones((2, 2)), times=[0, 1], durations=[0, 0], events=[1, 1],
                 metrics='survival')
    assert np.isnan(value(zero, 'km_sup'))


# --- 1.6: точный C-index -------------------------------------------------------------------------------

def test_c_index_exact_on_large_data_and_order_invariant():
    n = 25000
    results = []
    for pos in (8, 0):
        d = np.ones(n)
        d[pos] = 0
        results.append(value(sp.evaluate_survival(risk=-d, durations=d, events=1 - d, metrics=['c_index']),
                             'c_index'))
    assert results == [1., 1.]
    rng = np.random.default_rng(3)
    t, e, r = rng.integers(0, 50, 30000).astype(float), rng.random(30000) < .5, rng.integers(0, 40, 30000)
    p = rng.permutation(len(t))
    assert tm.harrell_c(t, e, r) == tm.harrell_c(t[p], e[p], r[p])


def test_c_index_equals_brute_force_with_ties():
    rng = np.random.default_rng(1)
    for _ in range(300):
        n = int(rng.integers(1, 30))
        t, e, r = rng.integers(0, 5, n).astype(float), rng.random(n) < .6, rng.integers(0, 4, n).astype(float)
        a, b = tm.harrell_c(t, e, r), brute_c(t, e, r)
        assert (np.isnan(a) and np.isnan(b)) or a == pytest.approx(b, abs=1e-12)


@pytest.mark.skipif(not HAS_SKSURV, reason='scikit-survival is not installed')
def test_c_index_equals_sksurv():
    from sksurv.metrics import concordance_index_censored
    rng = np.random.default_rng(2)
    for _ in range(20):
        t, e = rng.integers(0, 40, 500).astype(float), rng.random(500) < .5
        r = np.round(rng.normal(size=500), 1)
        assert tm.harrell_c(t, e, r) == pytest.approx(concordance_index_censored(e, t, r, tied_tol=0)[0], abs=1e-12)


# --- 2.1: общий горизонт риска при сравнении ----------------------------------------------------------

def test_compare_survival_common_rmst_horizon():
    A = sp.metrics.SurvivalPredictions([[1, .4], [1, .6]], [0, 1])
    B = sp.metrics.SurvivalPredictions([[1, .4, .4], [1, .6, 0]], [0, 1, 10])
    with pytest.warns(sp.metrics.ComparabilityWarning, match='tau = 1'):
        table = sp.metrics.compare_survival({'A': A, 'B': B}, durations=[1, 2], events=[1, 1], metrics=['c_index'],
                                    horizons=[1])
    assert table.value.tolist() == [1., 1.]
    assert [c['groups']['survival']['rmst_horizon'] for c in sp.metrics.evaluation_config(table)] == [1., 1.]
    with pytest.warns(sp.metrics.ComparabilityWarning, match='Kaplan-Meier window ends at 1'):
        explicit = sp.metrics.compare_survival({'A': A, 'B': B}, durations=[1, 2], events=[1, 1], metrics=['c_index'],
                                       horizons=[1], risk_horizon=1.)
    assert explicit.value.tolist() == [1., 1.]
    with pytest.raises(ValueError, match='either risk_horizon'):
        sp.evaluate_survival(A, durations=[1, 2], events=[1, 1], risk_horizon=1., rmst_horizon=1.)
    with pytest.raises(ValueError, match='rmst_horizon=5 must lie'):
        sp.evaluate_survival(A, durations=[1, 2], events=[1, 1], metrics=['c_index'], rmst_horizon=5.)


# --- 2.2: horizons ----------------------------------------------------------------------------

def test_horizons_parameter(ad):
    train, test, model = ad
    with pytest.raises(TypeError):
        sp.evaluate(model, test, ['ibs'], times=[2.])
    assert sp.metrics.SurvivalEvaluator(horizons=[1., 2.]).horizons.tolist() == [1., 2.]


# --- 2.3: Outcomes и другие форматы train --------------------------------------------------------------

def test_train_formats_give_same_result(ad):
    train, test, model = ad
    oc = sp.metrics.Outcomes.from_log(train)
    formats = [train, oc, (oc.durations, oc.events.astype(int)), oc.frame()]
    got = [value(sp.evaluate(model, test, ['ibs'], train=x, horizons=[2., 4., 6.]), 'ibs') for x in formats]
    assert got == pytest.approx([got[0]] * len(formats))
    surv = [value(sp.evaluate_survival(sp.metrics.SurvivalPredictions(np.full((len(sp.metrics.Outcomes.from_log(test)), 2), .5),
                                                              [0, 9], sp.metrics.Outcomes.from_log(test).case_ids),
                                       test, train=x, metrics=['ibs'], horizons=[2., 4.]), 'ibs') for x in formats]
    assert surv == pytest.approx([surv[0]] * len(formats))


# --- 2.4: порядок проверок ------------------------------------------------------------------------------

def _missing(monkeypatch, *names):
    from survpm.metrics import core
    original = core.Metric.check_dependencies

    def fake(self):
        if self.name in names:
            raise MissingDependency(f'{self.name!r} requires a missing package')
        return original(self)
    monkeypatch.setattr(core.Metric, 'check_dependencies', fake)


def test_incompatible_input_reported_before_missing_dependency(ad, monkeypatch):
    pm4py = pytest.importorskip('pm4py')
    train, test, model = ad
    _missing(monkeypatch, 'uemsc', 'entropic_relevance')
    net = pm4py.discover_petri_net_inductive(sp.adapters.to_pm4py_log(train.events))
    with pytest.raises(IncompatibleInput, match='probabilities'):
        sp.metrics.evaluate_petri(net, test, ['uemsc'])
    with pytest.warns(MetricsSkippedWarning):
        table = sp.metrics.evaluate_petri(net, test, ['petri', 'stochastic'])
    reasons = sp.skipped(table).set_index('metric').reason
    assert reasons['uemsc'] == 'input' and reasons['entropic_relevance'] == 'input'


def test_train_checked_before_dependency_and_before_forecast(ad, monkeypatch):
    train, test, model = ad
    _missing(monkeypatch, 'td_auc')
    import survpm.metrics.inputs as api        # прогноз модели живёт в inputs
    calls = []
    original = api._model_survival
    monkeypatch.setattr(api, '_model_survival', lambda *a, **k: calls.append(1) or original(*a, **k))
    bare = sp.ProcessModel().fit(train)
    bare.train_log = None
    with pytest.raises(MissingTrain):
        sp.evaluate(bare, test, ['td_auc'])
    with pytest.raises(MissingDependency):
        sp.evaluate(model, test, ['td_auc'], train=train)
    assert calls == []                                                # прогноз не строился


# --- 3.1, 3.2: конфигурация расчёта и сопоставимость ---------------------------------------------------

def test_evaluation_config_is_complete_and_json(ad):
    train, test, model = ad
    table = quiet(sp.compare, {'a': model, 'b': model}, test, ['survival', 'nll'], horizons=[2., 4.])
    config = sp.metrics.evaluation_config(table)
    assert [c['model'] for c in config] == ['a', 'b']
    s = config[0]['groups']['survival']
    assert s['horizons'] == [2., 4.] and s['n_objects'] == len(sp.metrics.Outcomes.from_log(test))
    assert s['n_events'] + s['n_censored'] == s['n_objects'] and s['train_objects'] == len(train.observation)
    assert 'reverse Kaplan-Meier' in s['censoring'] and s['c_index_risk'].startswith('-RMST')
    assert 'exact' in s['c_index_algorithm'] and s['prediction_grid']['points'] > 2
    assert {'survpm', 'numpy', 'pandas'} <= set(config[0]['versions'])
    assert set(config[0]['metrics']) >= {'ibs', 'c_index', 'nll_per_trace'}
    assert json.loads(sp.metrics.evaluation_config(table, as_json=True)) == config


def test_compare_warns_when_conditions_differ(ad):
    train, test, model = ad
    with warnings.catch_warnings():
        warnings.simplefilter('error', sp.metrics.ComparabilityWarning)
        warnings.simplefilter('ignore', MetricsSkippedWarning)
        sp.compare({'a': model, 'b': model}, test, ['c_index', 'ibs'])           # одинаковые условия
    other = test.select(test.observation.case_id.tolist()[:-5])
    with pytest.warns(sp.metrics.ComparabilityWarning, match='n_objects'):
        sp.metrics.evaluation._check_comparable(sp.metrics.evaluation._concat(
            [quiet(sp.evaluate, model, test, ['c_index']), quiet(sp.evaluate, model, other, ['c_index'])],
            ['full', 'part']))


def test_log_metrics_for_model_with_measurement_features():
    """В синтетике замеров нет: метрики журнала не должны требовать признаки модели."""
    log = sp.datasets.generate_ad_log(200, seed=1, loss_mean_days=20)
    first = log.events.groupby('case_id', as_index=False).timestamp.min()
    log = log.add_measurements(first.assign(feature='marker', value=np.arange(len(first)) % 7.))
    train, test = log.split(seed=1)
    model = sp.ProcessModel().fit(train, features=['marker'])
    table = sp.evaluate(model, test, ['edge_ks'], train=train)
    assert np.isfinite(table.value).all()
