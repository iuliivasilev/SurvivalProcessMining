"""Скрытое состояние (LatentModel) в генерации, истине и прогнозе,
замеры между событиями (MeasurementProcess), time_varying для неэкспоненциальных рёбер."""
import warnings

import numpy as np
import pandas as pd
import pytest

import survpm
from survpm import ChoiceThenTimeModel, EventLog, ModelGenerator, ProcessModel, SimulationForecaster, StudyEnd
from survpm.dynamics import MarkovLatent, PeriodicMeasurements

warnings.filterwarnings('ignore', category=RuntimeWarning)
T0 = pd.Timestamp('2025-01-01', tz='UTC')


class DailyLatent(MarkovLatent):
    """Тяжесть: ухудшается со временем с интенсивностью 0.3 в день."""

    def evolve(self, z, x, dt, rng):
        if z['severity'] == 'mild' and rng.random() < 1 - np.exp(-.3 * dt):
            return {'severity': 'severe'}
        return dict(z)

    def infer(self, log):
        m = log.measurements.loc[log.measurements.feature == 'CRP']
        return pd.DataFrame(dict(case_id=m.case_id, timestamp=m.timestamp, name='severity',
                                 value=np.where(pd.to_numeric(m.value) > 100, 'S', 'M')))


LAT = DailyLatent(['mild', 'severe'], init={'mild': 1.}, name='severity')
LABS = PeriodicMeasurements({'CRP': lambda x, r: max(0., r.normal(150 if x.get('severity') == 'severe' else 50, 10))},
                            every_days=1.)
TV_TRUTH = ChoiceThenTimeModel([
    dict(src='A', dst='B', p=1., dist=('exponential', {'mean': lambda x: 4. if x.get('CRP', 50) < 100 else 1.})),
    dict(src='B', dst='D', p=1., dist=('exponential', {'mean': 2.}))], features_at='now')


def test_latent_goes_to_truth_not_to_log():
    sev = MarkovLatent(['mild', 'severe'], P={'mild': {'mild': .7, 'severe': .3}}, init={'mild': .8, 'severe': .2},
                       name='severity')
    truth = ChoiceThenTimeModel([
        dict(src='A', dst='B', p=1., dist=('exponential', {'mean': 1.})),
        dict(src='B', dst='A', p=lambda x: .2 if x['severity'] == 'severe' else .8, dist=('exponential', {'mean': 2.})),
        dict(src='B', dst='D', p=lambda x: .8 if x['severity'] == 'severe' else .2, dist=('exponential', {'mean': 3.}))])
    res = ModelGenerator(truth, latent=sev, seed=1).simulate(EventLog.start(300, 'A', T0))
    assert set(res.truth.name) == {'severity'}
    assert res.observed.measurements.empty and 'severity' not in res.observed.cases
    again = ModelGenerator(truth, latent=sev, seed=1).simulate(EventLog.start(300, 'A', T0))
    pd.testing.assert_frame_equal(res.truth, again.truth)
    # severe — только ухудшение: после severe не бывает mild
    seq = res.truth.groupby('case_id').value.apply(list)
    assert all('mild' not in s[s.index('severe'):] for s in seq if 'severe' in s)
    # severe чаще уходят в D: влияние скрытого состояния видно в журнале
    last = res.complete.events.groupby('case_id').activity.last()
    first = res.case_truth('severity', at='first').severity
    loops = res.complete.events.groupby('case_id').size()
    assert loops[first[first == 'severe'].index].mean() < loops[first[first == 'mild'].index].mean()
    assert (last == 'D').all()


def test_latent_does_not_change_streams_of_a_model_that_ignores_it():
    plain = ChoiceThenTimeModel([dict(src='A', dst='B', p=1., dist=('exponential', {'mean': 1.})),
                                 dict(src='B', dst='D', p=1., dist=('exponential', {'mean': 1.}))])
    a = ModelGenerator(plain, seed=3).generate(EventLog.start(40, 'A', T0))
    b = ModelGenerator(plain, seed=3, latent=LAT).generate(EventLog.start(40, 'A', T0))
    pd.testing.assert_frame_equal(a.events, b.events)


def test_measurements_between_events_and_time_varying_fit():
    res = ModelGenerator(TV_TRUTH, latent=LAT, measurements=LABS, seed=2).simulate(
        EventLog.start(500, 'A', T0), censoring=StudyEnd(days=40))
    m = res.observed.measurements
    assert set(m.feature) == {'CRP'} and m.groupby('case_id').size().max() > 3
    events = res.observed.events.groupby('case_id').timestamp.agg(['min', 'max'])
    span = m.groupby('case_id').timestamp.agg(['min', 'max']).join(events, rsuffix='_ev')
    assert (span['max'] <= res.observed.observation.set_index('case_id').end.reindex(span.index)).all()
    obs = res.observed.prepare({'starts': ['A'], 'terminals': ['D']})
    entry = ProcessModel().fit(obs, features=['CRP'])
    tv = ProcessModel().fit(obs, features=['CRP'], time_varying=True)
    wb = ProcessModel(transitions='weibull').fit(obs, features=['CRP'], time_varying=True)
    assert tv.nll(obs)['nll_per_interval'] < entry.nll(obs)['nll_per_interval']
    eff = tv.feature_effects().set_index(['src', 'feature'])
    # истина: CRP > 100 — интенсивность ×4, на SD ≈ 45 это log(4)·0.45 ≈ 0.62
    assert eff.loc[('A', 'CRP'), 'coef'] == pytest.approx(.62, abs=.2)
    assert abs(wb.transitions.edges['A', 'B'].shape - 1) < .2


def test_long_horizon_forecast_needs_feature_dynamics():
    big = ModelGenerator(TV_TRUTH, latent=LAT, measurements=LABS, seed=5).simulate(EventLog.start(2000, 'A', T0))
    dur = big.complete.events.groupby('case_id').timestamp.agg(lambda s: (s.max() - s.min()) / pd.Timedelta(1, unit='D'))
    empirical = float((dur > 10).mean())
    start = EventLog.start(1, 'A', T0)
    with_dyn = SimulationForecaster(TV_TRUTH, n_paths=2000, seed=1, latent=LAT, measurements=LABS)
    frozen = SimulationForecaster(TV_TRUTH, n_paths=2000, seed=1)
    assert with_dyn.survival(start, [10]).survival.iloc[0] == pytest.approx(empirical, abs=.025)
    assert frozen.survival(start, [10]).survival.iloc[0] > empirical + .03


def test_latent_recovery_metric():
    res = ModelGenerator(TV_TRUTH, latent=LAT, measurements=LABS, seed=2).simulate(EventLog.start(200, 'A', T0))
    table = survpm.metrics.latent_recovery(LAT.infer(res.observed), res.truth, res.observed).set_index('metric').value
    assert table['accuracy'] > .85 and 0 < table['coverage'] <= 1
    flipped = LAT.infer(res.observed).assign(value=lambda d: d.value.map({'S': 'M', 'M': 'S'}))
    again = survpm.metrics.latent_recovery(flipped, res.truth, res.observed).set_index('metric').value
    assert again['accuracy'] == pytest.approx(table['accuracy'])       # метки сопоставляются
    num = res.truth.assign(value=(res.truth.value == 'severe').astype(float))
    inf = LAT.infer(res.observed).assign(value=lambda d: (d.value == 'S').astype(float))
    cont = survpm.metrics.latent_recovery(inf, num, res.observed, kind='continuous').set_index('metric').value
    assert {'mae', 'rmse', 'spearman'} <= set(cont.index)
    with pytest.raises(NotImplementedError):
        MarkovLatent(['a']).infer(res.observed)


def test_measurement_process_contract_and_at_entry():
    class Bad(survpm.dynamics.MeasurementProcess):
        features = ('x',)

        def next_time(self, x, rng):
            return 0.

        def sample(self, x, rng):
            return {'x': 1.}
    with pytest.raises(ValueError):
        ModelGenerator(TV_TRUTH, measurements=Bad(), seed=1).generate(EventLog.start(3, 'A', T0))
    labs = PeriodicMeasurements({'CRP': lambda x, r: 10.}, every_days=np.inf, at_entry=True, states=['B'])
    out = ModelGenerator(TV_TRUTH, measurements=labs, seed=1).generate(EventLog.start(20, 'A', T0))
    b = out.events.loc[out.events.activity == 'B'].set_index('case_id').timestamp
    m = out.measurements.set_index('case_id').timestamp
    assert len(m) == len(b) and (m.reindex(b.index) == b).all()       # замер ровно при входе в B


def test_time_varying_requires_support():
    class NoEntry(survpm.EdgeModel):
        def fit(self, durations, events, Z=None, **kw):
            self.lam = max(events.sum(), 1e-9) / durations.sum()
            return self

        def survival(self, t, Z=None, **kw):
            n = 1 if Z is None else len(Z)
            return np.exp(-self.lam * np.outer(np.ones(n), t))
    res = ModelGenerator(TV_TRUTH, measurements=LABS, seed=2).simulate(EventLog.start(80, 'A', T0))
    obs = res.observed.prepare({'starts': ['A'], 'terminals': ['D']})
    with pytest.raises(NotImplementedError):
        ProcessModel(transitions=NoEntry).fit(obs, features=['CRP'], time_varying=True)
    with pytest.raises(NotImplementedError):
        ProcessModel(transitions=survpm.ChoiceThenTimeTransitions()).fit(obs, features=['CRP'], time_varying=True)


def test_markov_latent_is_reproducible_and_uses_own_streams():
    rng_a, rng_b = np.random.default_rng(0), np.random.default_rng(0)
    m = MarkovLatent(['a', 'b'], P=lambda z, x: {'a': .5, 'b': .5})
    assert [m.update({'latent': 'a'}, {}, rng_a)['latent'] for _ in range(20)] == \
           [m.update({'latent': 'a'}, {}, rng_b)['latent'] for _ in range(20)]
