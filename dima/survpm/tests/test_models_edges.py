"""Модели рёбер (EdgeModel, PerEdge, CompetingStep), запреты Selector и группы метрик."""
import numpy as np
import pandas as pd
import pytest

import survpm
from survpm import EventLog, Network, PerEdge, ProcessModel

T0 = pd.Timestamp('2025-01-01', tz='UTC')


@pytest.fixture(scope='module')
def ad():
    return survpm.datasets.generate_ad_log(400, seed=11)


@pytest.fixture(scope='module')
def weibull(ad):
    return ProcessModel(transitions='weibull').fit(ad)


def intervals(n=3000, seed=0):
    """Из A конкурируют Weibull(k=2, масштаб 4) в B и экспонента(0.1) в D; цензура Exp(среднее 10)."""
    rng = np.random.default_rng(seed)
    tb, td, tc = 4 * rng.weibull(2., n), rng.exponential(10., n), rng.exponential(10., n)
    t = np.minimum.reduce([tb, td, tc])
    dst = np.where(t == tb, 'B', np.where(t == td, 'D', None))
    return pd.DataFrame(dict(case_id=np.arange(n), src='A', dst=dst, duration=t, observed=t < tc, reason=''))


def network():
    return Network.from_edges([('A', 'B'), ('A', 'D')], ['A'], ['B', 'D'])


# --- модели рёбер ---------------------------------------------------------------------------

def test_weibull_edge_recovers_cause_specific_law_under_censoring():
    model = PerEdge('weibull').fit(intervals(), network())
    edge = model.edges['A', 'B']
    assert edge.shape == pytest.approx(2., rel=.1)
    assert np.exp(edge.intercept) == pytest.approx(4., rel=.05)
    assert 'Weibull k=' in model.describe('A', 'B')
    assert model.edges['A', 'D'].shape == pytest.approx(1., rel=.15)   # мало ранних событий: форма шумнее


def test_exponential_per_edge_reproduces_exponential_model():
    iv = intervals(500)
    a = PerEdge('exponential').fit(iv, network())
    b = survpm.ExponentialTransitionModel().fit(iv, network())
    assert a.rates == pytest.approx(b.rates)
    assert a.log_likelihood(iv) == pytest.approx(b.log_likelihood(iv))
    expected = (iv.observed & (iv.dst == 'B')).sum() / iv.duration.sum()
    assert b.rates['A', 'B'] == pytest.approx(expected)
    step = b.predict(pd.DataFrame(dict(state=['A'])), network())[0]
    assert isinstance(step, survpm.steps.ExponentialStep)


def test_overrides_and_custom_edge_model():
    class Constant(survpm.EdgeModel):
        def fit(self, durations, events, Z=None, **kw):
            self.rate = events.sum() / durations.sum()
            return self

        def survival(self, t, Z=None, **kw):
            return np.exp(-self.rate * np.outer(np.ones(survpm.models.edges.n_rows(Z)), t))

        def describe(self):
            return f'const {self.rate:.3f}'
    iv = intervals(800)
    model = PerEdge(Constant, overrides={('A', 'D'): 'lognormal'}).fit(iv, network())
    assert model.describe('A', 'B').startswith('const') and model.describe('A', 'D').startswith('Lognormal')
    step = model.predict(pd.DataFrame(dict(state=['A'])), network())[0]
    assert isinstance(step, survpm.steps.CompetingStep)
    rng = np.random.default_rng(1)
    draws = [step.sample(rng) for _ in range(3000)]
    share = np.mean([d == 'B' for d, _ in draws])
    assert share == pytest.approx(step.p[step.dst.index('B')], abs=.03)
    assert model.log_likelihood(iv) < 0
    survpm.register_edge_model('test_constant', Constant)
    assert PerEdge('test_constant').fit(iv, network()).describe('A', 'B').startswith('const')


def test_competing_step_is_consistent():
    model = PerEdge('weibull').fit(intervals(), network())
    step = model.predict(pd.DataFrame(dict(state=['A'], elapsed=[0.])), network())[0]
    assert step.p.sum() == pytest.approx(1., abs=1e-6)
    rng = np.random.default_rng(3)
    draws = [step.sample(rng) for _ in range(20000)]
    t = np.array([1., 3., 6.])
    empirical = np.array([[np.mean([(d == dst) & (x <= s) for d, x in draws]) for s in t] for dst in step.dst])
    assert step.exit_cdf(t) == pytest.approx(empirical, abs=.015)
    mean_b = np.mean([x for d, x in draws if d == 'B'])
    assert step.mean_time(step.dst.index('B')) == pytest.approx(mean_b, rel=.03)
    later = model.predict(pd.DataFrame(dict(state=['A'], elapsed=[5.])), network())[0]
    assert later.p[later.dst.index('B')] > step.p[step.dst.index('B')]   # риск B растёт со временем (k = 2)
    times = [step.sample_time(0, rng) for _ in range(5000)]
    assert np.mean(np.array(times) <= 3.) == pytest.approx(step.time_cdf([3.])[0, 0], abs=.02)


def test_process_model_with_weibull_edges(ad, weibull):
    table = weibull.edges_table()
    assert table.model.str.startswith('Weibull').all() and table.rate.isna().all()
    assert table.groupby('src').p.sum().to_numpy() == pytest.approx(1., abs=1e-6)
    assert not weibull.exponential and isinstance(weibull.forecaster(), survpm.GridForecaster)
    with pytest.raises(ValueError, match='exponential'):
        survpm.MarkovForecaster(weibull).survival(EventLog.start(1, 'A', T0), [5.])
    start = EventLog.start(1, 'A', T0)
    grid = survpm.GridForecaster(weibull).survival(start, [5., 15., 40.]).survival.to_numpy()
    sim = survpm.SimulationForecaster(weibull, n_paths=1500, seed=4).survival(start, [5., 15., 40.]).survival.to_numpy()
    assert grid == pytest.approx(sim, abs=.04)
    generated = survpm.ModelGenerator(weibull, seed=2).generate(EventLog.start(50, 'A', T0))
    assert generated.observation.event.all()
    nll = weibull.nll(ad)
    assert nll['unseen_share'] == 0 and np.isfinite(nll['nll_per_interval'])
    assert nll['nll_per_interval'] < ProcessModel().fit(ad).nll(ad)['nll_per_interval']
    assert weibull.repeat_table().p_return.between(0, 1).all()


def test_network_picture_shows_edge_models(weibull):
    pytest.importorskip('graphviz')
    source = weibull.plot().source
    assert 'Weibull' in source and 'p=' in source


# --- запреты в Selector -----------------------------------------------------------------------

def test_forbid_states_and_edges():
    net = Network.from_edges([('A', 'B'), ('A', 'C'), ('B', 'D'), ('C', 'D')], ['A'], ['D'])
    model = ProcessModel(net, survpm.ExponentialTransitionModel(
        {('A', 'B'): 1., ('A', 'C'): 1., ('B', 'D'): 1., ('C', 'D'): 1.}))
    start = EventLog.start(100, 'A', T0)
    for selector in (survpm.SampleSelector(forbid=['B']), survpm.SampleSelector(forbid=[('A', 'B')]),
                     survpm.MostLikelySelector(forbid='B')):
        log = survpm.ModelGenerator(model, selector=selector, seed=1).generate(start)
        assert 'B' not in set(log.events.activity) and log.observation.event.all()
    free = survpm.ModelGenerator(model, seed=1).generate(start)
    assert 'B' in set(free.events.activity)
    with pytest.raises(ValueError, match='forbid'):
        survpm.SampleSelector(forbid=[1])
    F = survpm.MarkovForecaster(model, selector=survpm.SampleSelector(forbid=['C', 'B']))
    assert F.survival(EventLog.start(1, 'A', T0), [50.]).survival.iloc[0] == pytest.approx(1.)


# --- цензура по общей дате ----------------------------------------------------------------------

def test_study_end_by_date():
    log = survpm.ModelGenerator(ProcessModel(Network.from_edges([('A', 'D')], ['A'], ['D']),
                                             survpm.ExponentialTransitionModel({('A', 'D'): .01})),
                                seed=1).generate(EventLog.start(20, 'A', T0))
    cut = log.censor(survpm.StudyEnd(date='2025-01-11'))
    assert (cut.observation.end <= T0 + pd.Timedelta(10, unit='D')).all()
    assert set(cut.observation.loc[cut.observation.event == 0, 'reason']) == {'study_end'}
    with pytest.raises(ValueError):
        survpm.StudyEnd()


# --- метрики ------------------------------------------------------------------------------------

def test_survival_metrics_prefer_right_model(ad):
    train, test = ad.split(seed=1)
    weibull = ProcessModel(transitions='weibull').fit(train)
    table = survpm.evaluate(weibull, test, 'survival')
    assert table.level.unique().tolist() == ['survival']
    values = table.set_index('metric').value
    assert 0 <= values['km_sup'] < .25 and values['logrank_p'] > .001
    # NLL — группа likelihood; без scikit-survival td_auc и c_index_ipcw пропускаются с причиной
    computed = set(values.dropna().index) | set(survpm.skipped(table).metric)
    assert set(survpm.available_metrics('survival').metric) == computed
    S = survpm.metrics.kaplan_meier([1., 2., 2., 3.], [1, 1, 0, 1], [0., 1., 2.5, 3.])
    assert S.tolist() == pytest.approx([1., .75, .5, 0.])


def test_net_and_log_metrics(ad):
    pytest.importorskip('pm4py')
    pytest.importorskip('ot')
    train, test = ad.split(seed=2)
    model = ProcessModel().fit(train)
    net = model.evaluate(test, ['fitness_token', 'precision_token', 'simplicity'], train=train)
    assert net.value.between(0, 1).all()
    inductive = survpm.metrics.net.inductive_net(train)
    fitness = survpm.metrics.evaluate_petri(inductive, test, ['fitness_token']).value.iloc[0]
    assert 0 <= fitness <= 1
    logs = model.evaluate(test, ['emd', 'edge_ks'], seed=1).set_index('metric').value
    assert 0 <= logs['emd'] <= 1 and 0 <= logs['edge_ks'] <= 1
    synthetic = survpm.metrics.simulate_like(model, test, seed=1)
    assert len(synthetic.case_ids) == len(test.case_ids)
    assert (synthetic.observation.event == 0).sum() >= (test.observation.event == 0).sum() * .5
    baseline = survpm.evaluate(model, test, ['emd'], synthetic=train)
    assert baseline.metric.tolist() == ['emd']


def test_cross_validator_custom_models_and_metrics(ad):
    small = ad.select(ad.case_ids[:150])
    cv = survpm.CrossValidator(k=3, models={'exp': ProcessModel(), 'weibull': ProcessModel(transitions='weibull')},
                               inductive=False)
    def n_cases(model, test):
        return len(test.case_ids)
    result = cv.add_metrics('nll', n_cases).run(small, progress=None)
    assert set(result.model) == {'exp', 'weibull'} and set(result.level) == {'likelihood', 'custom'}
    assert result.loc[result.metric == 'n_cases'].groupby('model').value.sum().tolist() == [150, 150]
    diff = survpm.metrics.paired_differences(result, 'nll_per_interval', 'exp', 'weibull')
    assert len(diff) == 3
    with pytest.raises(ValueError, match='Unknown'):
        survpm.CrossValidator().add_metrics('level4')
