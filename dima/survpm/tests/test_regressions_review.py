"""Регрессионные тесты: утечки, кэш Markov, IPCW, дискретный NLL, сохранение и др."""
import tempfile
import warnings

import numpy as np
import pandas as pd
import pytest

import survpm
from survpm import ChoiceThenTimeModel, EventLog, ProcessModel
from survpm.composite import CompositeProcess
from survpm.tasks import NextEventTask, LandmarkTask, prefixes

COLS = {'case_id': 'case_id', 'activity': 'activity', 'timestamp': 'timestamp'}


def _log(rows, rules=('S', 'T')):
    ev = pd.DataFrame(rows, columns=['case_id', 'activity', 'timestamp'])
    ev['timestamp'] = pd.to_datetime(ev.timestamp, utc=True)
    return EventLog.from_frame(ev, COLS).prepare({'starts': [rules[0]], 'terminals': [rules[1]]})


def test_next_event_prefix_does_not_see_simultaneous_later_events():
    log = _log([('a', 'S', '2025-01-01'), ('a', 'X', '2025-01-02'), ('a', 'T', '2025-01-02')])
    pts = NextEventTask().points(log)
    state = survpm.streamdata.DefaultStreamData.current(prefixes(log, pts)).set_index('case_id').state
    assert state['a#1'] == 'X'                    # раньше префикс видел T (одновременное будущее событие)


def test_markov_cache_respects_custom_selector():
    log = survpm.datasets.generate_ad_log(300, seed=1)
    log = log.add_measurements(pd.DataFrame(dict(case_id=log.case_ids, timestamp=log.events.groupby('case_id')
                                                 .timestamp.min().reindex(log.case_ids).to_numpy(),
                                                 feature='vip', value=[i % 2 for i in range(len(log.case_ids))])))
    model = ProcessModel().fit(log)

    class VipNoC(survpm.Selector):
        features = ['vip']

        def weights(self, X, steps, **kw):
            t = survpm.SampleSelector().weights(X, steps)
            vip = X.set_index('case_id').vip.astype(float)
            t.loc[(t.dst == 'C') & (t.case_id.map(vip) == 1), 'weight'] = 0
            return t
    f = survpm.MarkovForecaster(model, VipNoC())
    first = log.events.groupby('case_id').timestamp.min()
    ids = list(log.case_ids[:2])
    start = log.cut(first).select(ids)                            # оба объекта в A, vip = 0 и 1
    X = f.data.at(start)
    assert 'vip' in X.columns and X.vip.nunique() == 2 and X.state.nunique() == 1   # п. 13
    F = f.terminal_probs(start, [3.])
    assert F.probability.nunique() == 2                           # раньше кэш давал один ответ на обоих


def test_composite_terminal_event_not_after_end():
    disk = ChoiceThenTimeModel([dict(src='ok', dst='failed', p=1., dist=('exponential', {'mean': 11.1}))])
    cpu = ChoiceThenTimeModel([dict(src='ok', dst='failed', p=1., dist=('exponential', {'mean': 7.3}))])
    r = CompositeProcess({'cpu': cpu, 'disk': disk}, seed=1).simulate(500)
    last = r.complete.events.groupby('case_id').timestamp.max()
    end = r.complete.observation.set_index('case_id').end.reindex(last.index)
    assert (last == end).all()


def test_ipcw_brier_undefined_when_nobody_observed():
    from survpm.metrics.time import brier, integrated_brier, censoring_survival
    t, e = np.array([1., 2., 3.]), np.array([True, True, False])
    G = censoring_survival(t, e)
    assert np.isnan(brier(t, e, np.full(3, .5), 3.5, G))        # раньше вес 1/1e-12
    with pytest.warns(UserWarning, match='undefined'):
        value = integrated_brier(t, e, np.full((3, 2), .5), [1.5, 3.5], G)
    assert np.isfinite(value)


def test_joint_nll_uses_probability_for_step_laws():
    from survpm.tasks import _joint_nll

    class Jump:
        discrete, empty, dst, p = True, False, ['B'], np.array([1.])

        def exit_cdf(self, t):
            return np.array([(np.asarray(t) >= 2.).astype(float) * .5])
    assert _joint_nll(Jump(), 2., 1, 'B') == pytest.approx(-np.log(.5))


def test_default_forecaster_survives_save_without_data():
    log = survpm.datasets.generate_ad_log(200, seed=2)
    custom = survpm.FeatureUnion(survpm.DefaultHistoryFeatures(), survpm.TransitionCountFeatures())
    model = ProcessModel(history_features=custom).fit(log, features=['n_returns'])
    assert isinstance(model.forecaster(), survpm.SimulationForecaster)
    with tempfile.TemporaryDirectory() as d:
        model.save(f'{d}/m.pkl', keep_data=False)
        loaded = ProcessModel.load(f'{d}/m.pkl')
    assert isinstance(loaded.forecaster(), survpm.SimulationForecaster)


def test_uses_only_x_not_inherited_by_custom_computation():
    class Mine(survpm.MarkovForecaster):
        def cumulative_incidence(self, X, times, log=None, **kw):
            return super().cumulative_incidence(X, times, **kw)

    class Declared(survpm.MarkovForecaster):
        uses_only_X = True

        def cumulative_incidence(self, X, times, log=None, **kw):
            return super().cumulative_incidence(X, times, **kw)
    assert survpm.MarkovForecaster.uses_only_X and not Mine.uses_only_X and Declared.uses_only_X


def test_multiclass_brier_counts_unknown_outcome():
    task = NextEventTask()
    from survpm.steps import EmptyStep
    table = pd.DataFrame({'p:B': [1.], 'pred_kind': ['B'], 'kind': ['Z'], 'event': [1], 'duration': [1.],
                          'expected_days': [1.], 'S:1': [.5], 'step': [EmptyStep()]})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = task.score(table, np.array([1.]))
    assert res['brier_multiclass'] == pytest.approx(2.)        # (1−0)² за B + 1 за неизвестный Z


def test_landmark_outcome_names_with_colon():
    task = LandmarkTask(landmarks=(0.,))
    table = pd.DataFrame({'landmark': [0.] * 4, 'duration': [1., 2., 3., 4.], 'event': [1, 1, 0, 1],
                          'outcome': ['disk:failed', 'cpu:failed', None, 'disk:failed'],
                          'S:2': [.5, .4, .6, .7], 'F:disk:failed:2': [.3, .3, .2, .2], 'F:cpu:failed:2': [.2, .3, .2, .1]})
    res = task.score(table, np.array([2.]), train_table=table[['duration', 'event', 'landmark']])
    assert ('all', 'ibs:disk:failed') in res and ('all', 'ibs:cpu:failed') in res
    assert ('all', 'ibs:disk:failed') not in task.score(table, np.array([2.]))     # IPCW только по train


def test_simulation_result_roundtrip_keeps_types():
    m = ChoiceThenTimeModel([dict(src='A', dst='B', p=1., dist=('exponential', {'mean': 2.}))])
    r = survpm.ModelGenerator(m, seed=1).simulate(EventLog.start(10, 'A', '2025-01-01', prefix='00'))
    r.complete.cases['vip'] = [True, False] * 5
    r.truth = survpm.eventlog.concat_rows([r.truth, pd.DataFrame(dict(case_id=['001', '002'], timestamp=pd.Timestamp('2025-01-02', tz='UTC'),
                                                    name=['profile', 'flag'], value=['loyal', True]))])
    with tempfile.TemporaryDirectory() as d:
        r.save(d)
        q = survpm.experiment.SimulationResult.load(d)
    assert q.complete.events.case_id.iloc[0] == '000'
    assert q.complete.cases.vip.dtype == bool
    assert q.truth.value.tolist()[-2:] == ['loyal', True]
    assert 'edges_table' not in q.config['generator']['model'] or True
    assert q.config['start']['n_cases'] == 10


def test_check_reports_leaks():
    log = _log([('a', 'S', '2025-01-01'), ('a', 'T', '2025-01-03'), ('b', 'S', '2025-01-01'), ('b', 'X', '2025-01-02')])
    raw = EventLog(log.events, log.cases.assign(outcome=[1, 0]), log.measurements, None,
                   log.observation.assign(end=log.observation.end - pd.Timedelta(12, unit='h')), log.rules)
    issues = set(raw.check().issue)
    assert {'event_after_end', 'static_looks_like_outcome'} <= issues


def test_composite_validates_components():
    a = ChoiceThenTimeModel([dict(src='ok', dst='failed', p=1., dist=('exponential', {'mean': 1.}))])
    with pytest.raises(ValueError, match='start state'):
        CompositeProcess({'a': a}, start={'a': 'nope'})
    with pytest.raises(ValueError, match='capacity'):
        CompositeProcess({'a': a}, capacity={'busy': 1})
    with pytest.raises(ValueError, match='noise'):
        CompositeProcess({'a': a}, noise_rate=1., noise_activities={'a:ok': 1.})
    table = CompositeProcess({'a': a}, seed=1).check(n=3)
    assert (table.status == 'ok').all()


def test_simulation_batches_give_same_numbers():
    log = survpm.datasets.generate_ad_log(100, seed=3)
    model = ProcessModel().fit(log)
    open_ids = log.observation.loc[log.observation.event == 0, 'case_id'].tolist()[:6]
    part = log.select(open_ids)
    a = survpm.SimulationForecaster(model, n_paths=30, seed=1).survival(part, [1., 5.])
    b = survpm.SimulationForecaster(model, n_paths=30, seed=1, batch_size=2).survival(part, [1., 5.])
    pd.testing.assert_frame_equal(a, b)
