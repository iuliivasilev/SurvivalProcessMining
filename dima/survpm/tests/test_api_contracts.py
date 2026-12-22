"""Контракты базовых классов: наследники, свои шаги и Selector, разбиения."""
import warnings

import numpy as np
import pandas as pd
import pytest

import survpm
from survpm import DefaultHistoryFeatures, EventLog, ModelGenerator, ProcessModel, SampleSelector, Selector
from survpm.streamdata import DefaultStreamData
from survpm.steps import EmptyStep
from survpm.models.edges import EdgeModel
from survpm.network import Network
from survpm.steps import SampledStep

T0 = pd.Timestamp('2025-01-01', tz='UTC')
T = pd.Timestamp


@pytest.fixture(scope='module')
def syn():
    truth = survpm.datasets.ad_model()
    log = ModelGenerator(truth, seed=1).generate(EventLog.start(300, truth.network.starts[0], T0))
    log = log.censor(survpm.StudyEnd(days=60))
    return log.prepare(dict(starts=truth.network.starts, terminals=truth.network.terminals))


# 1. Наследник DefaultHistoryFeatures и at="now" -------------------------------------------------

def test_history_subclass_reads_measurements_now():
    class MyHistory(DefaultHistoryFeatures):
        pass
    e = pd.DataFrame(dict(case_id=['a', 'a'], activity=['S', 'S2'],
                          timestamp=[T('2025-01-01', tz='UTC'), T('2025-01-02', tz='UTC')]))
    ms = pd.DataFrame(dict(case_id=['a', 'a'], timestamp=[T('2025-01-02', tz='UTC'), T('2025-01-03', tz='UTC')],
                           feature=['crp', 'crp'], value=[10., 20.]))
    obs = pd.DataFrame(dict(case_id=['a'], end=[T('2025-01-04', tz='UTC')], event=[0], reason=['lost']))
    log = EventLog(e, pd.DataFrame(index=pd.Index(['a'], name='case_id')), ms, None, obs)
    assert DefaultStreamData(at='now').at(log).crp.tolist() == [20.]
    assert DefaultStreamData(MyHistory(), at='now').at(log).crp.tolist() == [20.]


# 2. edges_table / summary без model.base ---------------------------------------------------------

class MyExp(EdgeModel):
    exponential = True

    def fit(self, d, e, Z=None, **kw):
        self.lam = max(np.sum(e), 1e-9) / np.sum(d)
        return self

    def survival(self, t, Z=None, **kw):
        n = 1 if Z is None else len(Z)
        return np.exp(-np.outer(np.full(n, self.lam), np.asarray(t, float)))


def test_summary_with_custom_exponential_edge(syn):
    model = ProcessModel(transitions=MyExp).fit(syn)
    table = model.edges_table()
    assert table.rate.notna().all() and (table.rate > 0).all()
    assert len(model.summary()) > 0


# 3. SampledStep без списка выходов ---------------------------------------------------------------

def test_sampled_step_without_dst_generates():
    class M:
        network = Network.from_edges([('A', 'B')], ['A'], ['B'])
        history_features = None

        def predict(self, X, **kw):
            return [SampledStep(lambda r: ('B', r.exponential(1.))) if s == 'A' else EmptyStep() for s in X.state]
    out = ModelGenerator(M(), seed=1).generate(EventLog.start(3, 'A', T0))
    assert (out.observation.event == 1).all()
    assert set(out.events.activity) == {'A', 'B'}


# 4. Selector без super().__init__ ---------------------------------------------------------------

def test_selector_without_super_init(syn):
    class Fastest(Selector):
        def __init__(self, k):
            self.k = k

        def weights(self, X, steps, **kw):
            return SampleSelector().weights(X, steps)
    model = ProcessModel().fit(syn)
    out = ModelGenerator(model, selector=Fastest(1), seed=1).generate(EventLog.start(3, model.network.starts[0], T0))
    assert len(out.case_ids) == 3


# 5. Ступенчатые EdgeModel ------------------------------------------------------------------------

class KMEdge(EdgeModel):
    def fit(self, d, e, Z=None, **kw):
        o = np.argsort(d)
        d, e = np.asarray(d, float)[o], np.asarray(e, float)[o]
        self.t, self.S = d, np.cumprod(1 - e / (len(d) - np.arange(len(d))))
        return self

    def survival(self, t, Z=None, **kw):
        idx = np.searchsorted(self.t, np.asarray(t, float), 'right') - 1
        s = np.where(idx < 0, 1., self.S[np.clip(idx, 0, None)])
        return np.tile(s, (1 if Z is None else len(Z), 1))


class DiscreteKM(KMEdge):
    discrete = True


def test_step_edge_likelihood(syn):
    train, test = syn.split(seed=1)
    with pytest.warns(UserWarning, match='discrete = True'):
        assert ProcessModel(transitions=KMEdge).fit(train).nll(test)['nll_per_interval'] == np.inf
    discrete = ProcessModel(transitions=DiscreteKM).fit(train)
    nll = discrete.nll(train)['nll_per_interval']
    assert np.isfinite(nll) and nll > 0          # вероятности ≤ 1 → NLL > 0
    with pytest.warns(UserWarning, match='no jump'):
        assert discrete.nll(test)['nll_per_interval'] == np.inf


# 6. Даты и малые выборки в split / folds ------------------------------------------------------

def test_temporal_split_accepts_naive_and_aware_cutoff(syn):
    mid = syn.events.timestamp.min() + pd.Timedelta(20, unit='D')
    naive = [len(x.case_ids) for x in syn.split('temporal', cutoff=str(mid.tz_localize(None).date()))]
    aware = [len(x.case_ids) for x in syn.split('temporal', cutoff=mid.normalize())]
    assert naive == aware and naive[0] > 0


def test_split_two_cases_and_folds_too_many(syn):
    two = syn.select(syn.case_ids[:2])
    assert [len(x.case_ids) for x in two.split(seed=1)] == [1, 1]
    with pytest.raises(ValueError, match='folds'):
        list(two.folds(k=5))


def test_split_exact_size(syn):
    train, test = syn.split(seed=3)
    n = len(syn.case_ids)
    assert len(train.case_ids) + len(test.case_ids) == n
    assert abs(len(test.case_ids) - round(.2 * n)) <= 1


# 7. Найдено при прогоне примеров README ----------------------------------------------------------

def test_synthetic_from_start_gets_model_rules(syn):
    model = ProcessModel().fit(syn)
    synthetic = ModelGenerator(model, seed=1).generate(EventLog.start(50, model.network.starts[0], T0), horizon=60)
    assert synthetic.rules == syn.rules
    assert len(survpm.discover(synthetic).edges) > 0


def test_forecast_on_empty_log_explains(syn):
    model = ProcessModel().fit(syn)
    with pytest.raises(ValueError, match='No objects to forecast'):
        survpm.MarkovForecaster(model).survival(syn.select(['nope']), [1.])


def test_ebi_number_formats():
    from survpm.metrics.net import ebi_number
    assert ebi_number('x Approximately 0.25') == .25
    assert ebi_number('1/4') == .25
    assert ebi_number(['3/4']) == .75
