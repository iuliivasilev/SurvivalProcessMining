"""Несколько одновременно работающих компонентов — CompositeProcess
(взаимное влияние, общие ресурсы, правила остановки, шум, источник событий, журналы компонентов)."""
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import survpm
from survpm import ChoiceThenTimeModel, ProcessModel, StudyEnd
from survpm.composite import CompositeProcess

warnings.filterwarnings('ignore', category=RuntimeWarning)
T0 = pd.Timestamp('2025-01-01', tz='UTC')


def fail(mean=None, dist=None):
    return ChoiceThenTimeModel([dict(src='ok', dst='failed', p=1., dist=dist or ('exponential', {'mean': mean}))])


def durations(res):
    return ((res.complete.observation.end - T0) / pd.Timedelta(1, unit='D')).to_numpy(float)


def test_first_failure_of_independent_components():
    system = CompositeProcess({'disk': fail(10.), 'cpu': fail(20.)}, seed=1)
    res = system.simulate(6000)
    share = res.truth.loc[res.truth.name == 'outcome'].value.value_counts(normalize=True)
    assert share['disk:failed'] == pytest.approx(2 / 3, abs=.02)
    assert durations(res).mean() == pytest.approx(1 / .15, rel=.04)
    f = system.forecast([5, 10], n_paths=4000).set_index(['outcome', 'horizon']).cdf
    assert f['survival', 5.] == pytest.approx(np.exp(-.75), abs=.02)
    assert f['disk:failed', 10.] == pytest.approx(2 / 3 * (1 - np.exp(-1.5)), abs=.02)


def test_stop_all_with_non_exponential_component():
    # после первого отказа второй компонент продолжает условно на прожитое время
    wb = ('weibull', {'shape': 2., 'scale': 10.})
    res = CompositeProcess({'a': fail(dist=wb), 'b': fail(5.)}, stop='all', seed=2).simulate(6000)
    t = durations(res)
    for h in (5., 10., 15.):
        expect = 1 - (1 - stats.weibull_min(2., scale=10.).sf(h)) * (1 - np.exp(-h / 5.))
        assert (t > h).mean() == pytest.approx(expect, abs=.02)


def test_coupling_noise_hidden_source_and_component_logs():
    disk = ChoiceThenTimeModel([dict(src='ok', dst='worn', p=1., dist=('exponential', {'mean': 30.})),
                                dict(src='worn', dst='failed', p=1., dist=('exponential', {'mean': 10.}))])
    cpu = ChoiceThenTimeModel([
        dict(src='ok', dst='hot', p=1., dist=('exponential', {'mean': lambda x: 20. if x['state_disk'] == 'ok' else 4.})),
        dict(src='hot', dst='ok', p=.8, dist=('exponential', {'mean': 1.})),
        dict(src='hot', dst='failed', p=.2, dist=('exponential', {'mean': 1.}))])
    system = CompositeProcess({'disk': disk, 'cpu': cpu}, noise_rate=.5, noise_activities={'login': 1.}, seed=2)
    res = system.simulate(600, censoring=StudyEnd(days=60))
    acts = set(res.observed.events.activity)
    assert {'disk:worn', 'cpu:hot', 'login'} <= acts
    src = survpm.composite.event_sources(res)
    assert len(src) == len(res.observed.events) and src.source.notna().all()
    named = src.loc[src.source != 'noise']
    assert (named.activity.str.split(':').str[0] == named.source).all()
    assert (src.loc[src.activity == 'login', 'source'] == 'noise').all()
    log = system.component_log(res, 'cpu')
    assert set(log.events.activity) <= {'ok', 'hot', 'failed'} and set(log.dynamic) == {'state_disk'}
    model = ProcessModel().fit(log, features=['state_disk'], time_varying=True)
    eff = model.feature_effects().set_index(['src', 'dst', 'feature']).coef
    # с двумя уровнями (ok, worn) кодировщик оставляет один столбец: ok — опорный уровень (коэффициент 0)
    ok = eff.get(('ok', 'hot', 'state_disk=ok'), 0.)
    log_ratio = 2 * (eff['ok', 'hot', 'state_disk=worn'] - ok)
    assert log_ratio == pytest.approx(np.log(5.), abs=.5)        # истина: изношенный диск — ×5
    plugged = CompositeProcess({'disk': disk, 'cpu': model}, seed=3)   # обученную модель — обратно в систему
    assert len(plugged.simulate(20).complete.events) > 40
    hidden = CompositeProcess({'disk': disk, 'cpu': cpu}, noise_rate=.5, label='state', seed=2).simulate(200)
    assert not any(':' in a for a in hidden.observed.events.activity)
    truth = survpm.composite.event_sources(hidden)
    guess = truth.assign(source=np.where(truth.activity == 'worn', 'disk',
                                         np.where(truth.activity == 'hot', 'cpu', 'noise')))
    table = survpm.metrics.source_recovery(guess, truth).set_index('metric').value
    assert table['coverage'] == 1 and .5 < table['accuracy'] < 1


def test_capacity_and_shared_features():
    w = ChoiceThenTimeModel([dict(src='idle', dst='busy', p=.99, dist=('exponential', {'mean': 1.})),
                             dict(src='idle', dst='off', p=.01, dist=('exponential', {'mean': 1.})),
                             dict(src='busy', dst='idle', p=1., dist=('exponential', {'mean': 1.}))])
    seen = []

    def load(states, x):
        n = sum(v == 'busy' for v in states.values())
        seen.append(n)
        return {'n_busy': n}
    res = CompositeProcess({f'w{i}': w for i in range(3)}, capacity={'busy': 1}, shared=load, seed=3).simulate(40, horizon=20)
    src = survpm.composite.event_sources(res, observed=False).assign(state=lambda d: d.activity.str.split(':').str[1])
    worst = 0
    for _, g in src.groupby('case_id'):
        cur = {}
        for row in g.itertuples():
            cur[row.source] = row.state
            worst = max(worst, sum(v == 'busy' for v in cur.values()))
    assert worst == 1 and max(seen) == 1


def test_system_latent_degradation_and_reproducibility():
    class Wear(survpm.dynamics.LatentModel):
        names = ('wear',)

        def init(self, x, rng, log=None):
            return {'wear': 0.}

        def evolve(self, z, x, dt, rng):
            return {'wear': z['wear'] + dt}

    comp = ChoiceThenTimeModel([
        dict(src='ok', dst='ok2', p=.9, dist=('exponential', {'mean': lambda x: 5. / (1 + x['wear'] / 10)})),
        dict(src='ok', dst='failed', p=.1, dist=('exponential', {'mean': 5.})),
        dict(src='ok2', dst='ok', p=1., dist=('exponential', {'mean': 1.}))])
    a = CompositeProcess({'x': comp, 'y': comp}, latent=Wear(), seed=4).simulate(50)
    b = CompositeProcess({'x': comp, 'y': comp}, latent=Wear(), seed=4).simulate(50)
    pd.testing.assert_frame_equal(a.complete.events, b.complete.events)
    wear = a.truth.loc[a.truth.name == 'wear']
    assert len(wear) > 50 and (wear.groupby('case_id').value.apply(lambda v: np.all(np.diff(v.astype(float)) >= 0))).all()
    assert 'wear' not in a.observed.cases and a.observed.measurements.empty
    with pytest.raises(ValueError):
        CompositeProcess({'x': comp}, stop='first')
