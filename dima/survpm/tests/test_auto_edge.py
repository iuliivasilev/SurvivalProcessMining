"""transitions="auto": своё семейство на каждом ребре по AIC/BIC (AutoEdge)."""
import pickle

import numpy as np
import pandas as pd
import pytest

import survpm
from survpm import AutoEdge, Network, PerEdge, ProcessModel


def intervals(n=3000, seed=0):
    """Из A: Weibull(k=2, масштаб 4) в B и экспонента(0.1) в D; цензура Exp(среднее 10)."""
    rng = np.random.default_rng(seed)
    tb, td, tc = 4 * rng.weibull(2., n), rng.exponential(10., n), rng.exponential(10., n)
    t = np.minimum.reduce([tb, td, tc])
    dst = np.where(t == tb, 'B', np.where(t == td, 'D', None))
    return pd.DataFrame(dict(case_id=np.arange(n), src='A', dst=dst, duration=t, observed=t < tc, reason=''))


def network():
    return Network.from_edges([('A', 'B'), ('A', 'D')], ['A'], ['B', 'D'])


def test_auto_picks_true_family_per_edge_under_censoring():
    model = PerEdge('auto').fit(intervals(), network())
    assert isinstance(model.edges['A', 'B'], survpm.WeibullEdge)
    assert model.edges['A', 'B'].shape == pytest.approx(2., rel=.1)
    other = model.edges['A', 'D']          # истина — экспонента: выбрана она или почти постоянный риск
    assert other.exponential or getattr(other, 'shape', 0) == pytest.approx(1., abs=.2)
    assert len(model.selection) == 10
    best = model.selection.groupby(['src', 'dst']).aic.min()
    assert (model.selection.loc[model.selection.chosen].set_index(['src', 'dst']).aic == best).all()


def test_auto_edge_alone_delegates_to_best():
    rng = np.random.default_rng(1)
    t = rng.exponential(2., 2000)
    edge = AutoEdge().fit(t, np.ones_like(t))
    assert edge.exponential and edge.rate()[0] == pytest.approx(.5, rel=.1)
    assert edge.describe() == edge.best.describe()
    assert edge.log_likelihood(t, np.ones_like(t)) == pytest.approx(edge.best.log_likelihood(t, np.ones_like(t)))
    assert edge.survival(np.array([1., 2.])).shape == (1, 2)


def test_edge_without_transitions_prefers_first_candidate():
    t = np.linspace(.1, 5, 50)
    edge = AutoEdge().fit(t, np.zeros_like(t))
    assert edge.table.loc[edge.table.chosen, 'family'].item() == 'exponential'


def test_candidates_criterion_and_validation():
    edge = AutoEdge(candidates=['lognormal', 'weibull'], criterion='bic').fit(4 * np.random.default_rng(2).weibull(2., 500), np.ones(500))
    assert list(edge.table.family) == ['lognormal', 'weibull'] and edge.best.family == 'weibull'
    with pytest.raises(ValueError):
        AutoEdge(criterion='cv')
    with pytest.raises(ValueError):
        AutoEdge(candidates=[])


def test_process_model_auto_end_to_end():
    log = survpm.datasets.generate_ad_log(300, seed=5)
    model = ProcessModel(transitions='auto').fit(log)
    assert set(model.transitions.selection.columns) >= {'src', 'dst', 'family', 'aic', 'chosen'}
    assert all(not isinstance(m, AutoEdge) for m in model.transitions.edges.values())
    table = model.edges_table()
    assert (table.model != '').all()
    assert np.isfinite(model.nll(log)['nll_per_interval'])
    assert type(model.default_forecaster()).__name__ in ('MarkovForecaster', 'GridForecaster')
    loaded = pickle.loads(pickle.dumps(model))
    assert loaded.nll(log) == model.nll(log)
    synthetic = survpm.ModelGenerator(model, seed=0).generate(log.starts('s-'), horizon=30.)
    assert len(synthetic.events)
