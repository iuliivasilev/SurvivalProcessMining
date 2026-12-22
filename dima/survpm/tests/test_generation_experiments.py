"""Синтетические эксперименты — simulate/SimulationResult, истина
отдельно от журнала, MixtureGenerator, бездействие, recovery, сохранение конфигурации."""
import numpy as np
import pandas as pd
import pytest

import survpm
from survpm import ChoiceThenTimeModel, EventLog, MixtureGenerator, ModelGenerator, ProcessModel, RandomLoss, StudyEnd
from survpm.streamdata import DefaultStreamData
from survpm.experiment import SimulationResult

T0 = pd.Timestamp('2025-01-01', tz='UTC')
DAY = pd.Timedelta(1, unit='D')

FAST = ChoiceThenTimeModel([dict(src='A', dst='B', p=.5, dist=('exponential', {'mean': 1.})),
                            dict(src='A', dst='C', p=.5, dist=('exponential', {'mean': 1.})),
                            dict(src='B', dst='C', p=1., dist=('exponential', {'mean': 1.}))])
SLOW = ChoiceThenTimeModel([dict(src='A', dst='C', p=1., dist=('exponential', {'mean': 10.}))])


def test_simulate_separates_truth_from_the_log():
    class Profile(DefaultStreamData):
        hidden = ('profile',)

        def at(self, log, **kw):
            X = super().at(log, **kw)
            X['profile'] = [int(c.split('-')[1]) % 2 for c in X.case_id]
            return X
    res = ModelGenerator(FAST, data=Profile(), seed=1).simulate(EventLog.start(20, 'A', T0),
                                                                 censoring=StudyEnd(days=1), seed=1)
    assert isinstance(res, SimulationResult)
    assert res.observed.measurements.empty and 'profile' not in res.observed.cases
    assert set(res.truth.name) == {'profile'}
    assert res.case_truth('profile').profile.tolist() == [i % 2 for i in range(20)]
    assert (res.observed.observation.reason == 'study_end').any()
    assert len(res.complete.events) >= len(res.observed.events)
    assert res.config['seed'] == 1 and res.config['survpm'] == survpm.__version__


def test_hidden_state_evolves_through_log_truth():
    class Wear(DefaultStreamData):
        hidden = ('wear',)

        def at(self, log, **kw):
            X = super().at(log, **kw)
            prev = getattr(log, 'truth', None)
            last = {} if prev is None or prev.empty else prev.groupby('case_id').value.last().to_dict()
            X['wear'] = [last.get(c, 0) + 1 for c in X.case_id]
            return X
    res = ModelGenerator(FAST, data=Wear(), seed=1).simulate(EventLog.start(30, 'A', T0))
    steps = res.complete.events.groupby('case_id').size() - 1
    assert res.case_truth('wear', at='last').wear.reindex(steps.index).tolist() == steps.tolist()


def test_step_attributes_go_to_truth():
    class Tagged(survpm.LogGenerator):
        terminals = {'Done'}

        def step(self, X, rng, **kw):
            return pd.DataFrame(dict(case_id=X.case_id, dst='Done', dt=[r.exponential(1.) for r in rng],
                                     source=['disk'] * len(X)))
    res = Tagged(seed=1).simulate(EventLog.start(5, 'Start', T0))
    assert (res.truth.name == 'source').sum() == 5 and set(res.truth.value) == {'disk'}
    assert res.observed.measurements.empty


def test_mixture_generator_profiles():
    gen = MixtureGenerator({'fast': FAST, 'slow': SLOW}, weights={'fast': .3, 'slow': .7}, seed=1)
    res = gen.simulate(EventLog.start(1000, 'A', T0))
    profile = res.case_truth('profile').profile
    assert abs((profile == 'fast').mean() - .3) < .05
    dur = (res.complete.observation.set_index('case_id').end - T0) / DAY
    means = dur.groupby(profile).mean()
    assert means['slow'] > 5 * means['fast']
    again = gen.simulate(EventLog.start(1000, 'A', T0))
    assert again.truth.equals(res.truth)
    by_age = MixtureGenerator({'fast': FAST, 'slow': SLOW}, assign=lambda x: 'slow' if x['Age'] > 60 else 'fast',
                              seed=1).simulate(EventLog.start(10, 'A', T0, X={'Age': 70}))
    assert set(by_age.case_truth('profile').profile) == {'slow'}


def test_save_and_load(tmp_path):
    res = ModelGenerator(survpm.datasets.ad_model(), seed=1).simulate(
        EventLog.start(50, 'A', T0), censoring=RandomLoss(20) + StudyEnd(days=30), seed=3)
    back = SimulationResult.load(res.save(tmp_path / 'run'))
    for a, b in ((res.observed, back.observed), (res.complete, back.complete)):
        pd.testing.assert_frame_equal(a.events.reset_index(drop=True), b.events.reset_index(drop=True))
        pd.testing.assert_frame_equal(a.observation.reset_index(drop=True), b.observation.reset_index(drop=True),
                                      check_dtype=False)
    assert back.config['seed'] == 1 and back.config['censoring_seed'] == 3
    assert back.observed.rules == res.observed.rules


def test_inactivity_terminal_and_censoring():
    t = lambda d: T0 + d * DAY
    ev = pd.DataFrame([('a', 'Buy', t(0)), ('a', 'Buy', t(10)), ('a', 'Buy', t(50)), ('b', 'Buy', t(0)),
                       ('b', 'Buy', t(5)), ('c', 'Buy', t(0)), ('c', 'Buy', t(20))],
                      columns=['case_id', 'activity', 'timestamp'])
    obs = pd.DataFrame(dict(case_id=list('abc'), end=[t(60), t(100), t(30)], event=0, reason='study_end'))
    log = EventLog(ev, pd.DataFrame(index=pd.Index(list('abc'), name='case_id')),
                   pd.DataFrame(columns=['case_id', 'timestamp', 'feature', 'value']), None, obs,
                   {'starts': ['Buy'], 'terminals': []})
    cens = log.inactivity(30).observation.set_index('case_id')
    assert cens.reason.tolist() == ['inactive', 'inactive', 'study_end']
    assert cens.end.tolist() == [t(40), t(35), t(30)]
    churn = log.inactivity(30, 'Churn')
    assert churn.rules['terminals'] == ['Churn']
    assert churn.observation.event.tolist() == [1, 1, 0]
    assert churn.events.groupby('case_id').activity.last().to_dict() == {'a': 'Churn', 'b': 'Churn', 'c': 'Buy'}
    assert (churn.events.timestamp <= t(40)).all()


def test_recovery_improves_with_data():
    truth = survpm.datasets.ad_model()
    rows = {}
    for n in (150, 2000):
        res = ModelGenerator(truth, seed=1).simulate(EventLog.start(n, 'A', T0),
                                                     censoring=RandomLoss(30) + StudyEnd(days=60), seed=1)
        obs = res.observed.prepare({'starts': ['A'], 'terminals': ['D']})
        table = survpm.recovery(ProcessModel(transitions='auto').fit(obs), truth, obs, by_state=True)
        rows[n] = table.loc[table.state == 'all'].set_index('metric').value
        assert set(table.columns) == {'level', 'model', 'state', 'metric', 'value'}
    assert rows[2000]['f1'] == 1
    assert rows[2000]['p_tvd'] < rows[150]['p_tvd']
    same = survpm.recovery(truth, truth, obs).set_index('metric').value
    assert same['p_tvd'] == pytest.approx(0) and same['time_iae_days'] == pytest.approx(0, abs=1e-9)


def test_profile_agreement():
    assert survpm.metrics.profile_agreement(['a', 'a', 'b', 'b'], [1, 1, 2, 2]) == {'ari': 1., 'nmi': 1.}
    assert survpm.metrics.profile_agreement(['a', 'a', 'b', 'b'], [1, 2, 1, 2])['ari'] <= 0
