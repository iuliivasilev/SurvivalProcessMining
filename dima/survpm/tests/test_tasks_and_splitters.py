"""Задачи прогноза, метрики времени, нетерминальные цели прогноза,
готовые признаки истории, разбиения, обучаемая схема «выбор, потом время», обёртка sksurv."""
import warnings

import numpy as np
import pandas as pd
import pytest

import survpm
from survpm import ChoiceThenTimeTransitions, EventLog, ModelGenerator, PerEdge, ProcessModel, RandomLoss, SimulationForecaster, StudyEnd
from survpm.tasks import LandmarkTask, NextEventTask
from survpm.metrics import time as tm
from survpm.testing import example_log

warnings.filterwarnings('ignore', category=RuntimeWarning)


@pytest.fixture(scope='module')
def ad():
    truth = survpm.datasets.ad_model()
    res = ModelGenerator(truth, seed=1).simulate(EventLog.start(800, 'A'),
                                                 censoring=RandomLoss(30) + StudyEnd(days=60), seed=1)
    obs = res.observed.prepare({'starts': ['A'], 'terminals': ['D']})
    train, test = obs.split(seed=1)
    return truth, train, test


# --- метрики времени ------------------------------------------------------------------------------
def test_harrell_c_and_brier_sanity():
    rng = np.random.default_rng(0)
    t = rng.exponential(1., 500)
    e = rng.random(500) < .7
    assert tm.harrell_c(t, e, -t) == pytest.approx(1.)         # риск = −время — идеально
    assert tm.harrell_c(t, e, t) == pytest.approx(0.)
    assert abs(tm.harrell_c(t, e, rng.random(500)) - .5) < .06
    G = tm.censoring_survival(t, e)
    times = np.array([.5, 1., 1.5])
    perfect = np.array([[float(ti <= h) for h in times] for ti in t])  # P(событие к h), знаем время
    constant = np.full_like(perfect, .5)
    assert tm.integrated_brier(t, e, perfect, times, G) < .02
    assert tm.integrated_brier(t, e, constant, times, G) == pytest.approx(.25, abs=.03)


# --- задачи прогноза ------------------------------------------------------------------------------
def test_next_event_task_ranks_truth_first(ad):
    truth, train, test = ad
    task = NextEventTask(max_points=400, seed=0)
    fitted = ProcessModel(transitions='weibull').fit(train)
    rows = pd.concat([task.evaluate(m, test, train=train, label=n)
                      for n, m in [('truth', truth), ('weibull', fitted)]])
    assert set(rows.columns) == {'level', 'model', 'subset', 'metric', 'value'}
    nll = rows.loc[rows.metric == 'joint_nll'].set_index('model').value
    assert nll['truth'] <= nll['weibull'] + .05
    acc = rows.loc[rows.metric == 'accuracy'].value
    assert ((acc >= 0) & (acc <= 1)).all()
    table = task.table(fitted, test)
    assert {'duration', 'event', 'kind', 'pred_kind', 'expected_days'} <= set(table.columns)
    assert table.filter(like='p:').sum(axis=1).round(6).eq(1).all()


def test_landmark_task_has_no_future_leak(ad):
    truth, train, test = ad
    task = LandmarkTask(landmarks=(0, 5), max_points=150, seed=0)
    pts = task.points(test)
    starts = test.events.groupby('case_id').timestamp.min()
    lm = (pts.time - pts.case_id.map(starts)) / pd.Timedelta(1, unit='D')
    assert set(np.round(lm, 6)) <= {0., 5.}
    hist = survpm.tasks.prefixes(test, pts)
    last = hist.events.groupby('case_id').timestamp.max()
    assert (last <= pts.set_index('point_id').time.reindex(last.index)).all()
    rows = LandmarkTask(landmarks=(0, 5), max_points=150, seed=0).evaluate(truth, test, train=train, label='truth')
    assert {'all', 'L=0', 'L=5'} <= set(rows.subset)
    assert rows.loc[rows.metric == 'ibs', 'value'].between(0, .5).all()


# --- нетерминальные цели прогноза ----------------------------------------------------------------
def test_visits_matches_terminal_survival():
    truth = survpm.datasets.ad_model()
    start = EventLog.start(2, 'A')
    f = SimulationForecaster(truth, n_paths=1000, seed=1)
    v = f.visits(start, ['B', 'D'], [1, 30])
    assert list(v.columns) == ['case_id', 'horizon', 'state', 'p_enter', 'expected_visits', 'se']
    one = v.loc[v.case_id == start.case_ids[0]].set_index(['state', 'horizon'])
    s30 = f.survival(start.select([start.case_ids[0]]), [30]).survival.iloc[0]
    assert one.loc[('D', 30), 'p_enter'] == pytest.approx(1 - s30, abs=.03)
    assert one.loc[('B', 30), 'expected_visits'] >= one.loc[('B', 30), 'p_enter']
    assert one.loc[('B', 1), 'p_enter'] <= one.loc[('B', 30), 'p_enter']
    with pytest.raises(NotImplementedError):
        survpm.MarkovForecaster(truth).visits(start, ['B'], [1])


# --- признаки истории ---------------------------------------------------------------------------
@pytest.mark.parametrize('builder', [survpm.StateCountFeatures(), survpm.TransitionCountFeatures(),
                                     survpm.InterEventFeatures(), survpm.RFMFeatures(window_days=10)])
def test_ready_builders_pass_contract(builder):
    survpm.testing.check_history_features(builder, example_log(120, 1))


def test_feature_union_and_rfm_values():
    T0 = pd.Timestamp('2025-01-01', tz='UTC')
    ev = pd.DataFrame(dict(case_id='c', activity=['A', 'B', 'A', 'B'],
                           timestamp=[T0, T0 + pd.Timedelta(1, unit='D'), T0 + pd.Timedelta(3, unit='D'),
                                      T0 + pd.Timedelta(40, unit='D')]))
    m = pd.DataFrame(dict(case_id='c', timestamp=ev.timestamp[:3], feature='amount', value=[10., 5., 2.]))
    log = survpm.features.from_frame(ev, 'case_id', 'activity', 'timestamp')
    log = log.add_measurements(m)
    b = survpm.FeatureUnion(survpm.DefaultHistoryFeatures(), survpm.TransitionCountFeatures(),
                            survpm.RFMFeatures(window_days=30, value='amount')).fit(log)
    X = b.transform(log, 'c', T0 + pd.Timedelta(3, unit='D'))['X']
    assert X['history_visits'] == 2 and X['n_returns'] == 1 and X['n_events'] == 3
    assert X['rfm_recency_days'] == pytest.approx(2.) and X['rfm_frequency'] == 3
    assert X['rfm_monetary'] == pytest.approx(17.)
    late = b.transform(log, 'c', T0 + pd.Timedelta(40, unit='D'))['X']
    assert late['rfm_frequency'] == 1 and late['rfm_monetary'] == pytest.approx(0.)
    model = ProcessModel(history_features=b).fit(example_log(100, 2), features=['n_returns', 'history_visits'])
    assert model.history_features_used


def test_feature_union_of_vectorized_builders_is_vectorized():
    log = example_log(60, 3)
    fu = survpm.FeatureUnion(survpm.DefaultHistoryFeatures(), survpm.DefaultHistoryFeatures())
    iv = log.intervals()
    fast = fu.transform_intervals(log, log.events, iv)
    assert fast is not None and len(fast) == len(iv)
    # векторны и построители только с at_entry: значения как по одному интервалу
    fu = survpm.FeatureUnion(survpm.DefaultHistoryFeatures(), survpm.StateCountFeatures(),
                             survpm.RFMFeatures(window_days=5)).fit(log)
    fast = fu.transform_intervals(log, log.events, iv)
    from survpm.process import entry_features

    class Slow(survpm.FeatureUnion):
        transform_intervals = survpm.HistoryFeatures.transform_intervals   # переопределён transform → None
    slow = entry_features(log, log.events, iv, Slow(*fu.builders), list(fast.columns))
    pd.testing.assert_frame_equal(fast[slow.columns].astype(float), slow.astype(float), check_dtype=False)


# --- разбиения ------------------------------------------------------------------------------------
def test_splitters():
    log = example_log(150, 1)
    ids = log.case_ids
    a, b = survpm.splitters.KFoldSplitter(5, 7).split(log), log.folds(5, 7)
    assert all(list(x[1].case_ids) == list(y[1].case_ids) for x, y in zip(a, b))
    groups = {c: f'g{i % 17}' for i, c in enumerate(ids)}
    sp = survpm.splitters.GroupKFoldSplitter(groups, k=4)
    for tr, te in sp.split_ids(log):
        assert not {groups[c] for c in tr} & {groups[c] for c in te}
        assert len(tr) + len(te) == len(ids)
    assert len(survpm.splitters.LeaveOneGroupOut(groups).split_ids(log)) == 17
    with pytest.raises(ValueError):
        survpm.splitters.GroupKFoldSplitter(groups, k=50).split_ids(log)
    for c, (tr, te) in zip(survpm.splitters.TemporalSplitter(n_splits=2).resolve_cutoffs(log),
                           survpm.splitters.TemporalSplitter(n_splits=2).split(log)):
        assert tr.events.timestamp.max() <= c
        assert te.events.groupby('case_id').timestamp.min().min() >= c
    cv = survpm.CrossValidator(splitter=sp, inductive=False).add_metrics('nll')
    out = cv.run(log, progress=None)
    assert out.fold.nunique() == 4 and set(cv.folds_.columns) == {'fold', 'case_id', 'role'}


# --- модели переходов ---------------------------------------------------------------------------
def test_weighted_edges():
    rng = np.random.default_rng(0)
    t = rng.exponential(2., 400)
    e = np.ones(400, bool)
    a = survpm.ExponentialEdge().fit(np.r_[t, t], np.r_[e, e])
    b = survpm.ExponentialEdge().fit(t, e, weights=np.full(400, 2.))
    assert a.rate() == pytest.approx(b.rate())
    w = survpm.WeibullEdge().fit(t, e, weights=np.r_[np.ones(200), np.zeros(200)])
    w2 = survpm.WeibullEdge().fit(t[:200], e[:200])
    assert w.survival(np.array([1.]))[0] == pytest.approx(w2.survival(np.array([1.]))[0], abs=1e-3)
    assert survpm.WeibullEdge.supports_weights and not survpm.EdgeModel.supports_weights


def test_choice_then_time_transitions(ad):
    truth, train, test = ad
    tr = ChoiceThenTimeTransitions('weibull', n_iter=15)
    survpm.testing.check_transition_model(tr)
    m = ProcessModel(transitions=tr).fit(train)
    for trace in m.transitions.history.values():
        assert np.all(np.diff(np.asarray(trace, float)) >= -1e-6)   # EM не уменьшает правдоподобие
    rec = survpm.recovery(m, truth, test).set_index('metric').value
    assert rec['p_tvd'] < .08
    assert np.isfinite(m.nll(test)['nll_per_interval'])


def test_sksurv_edge():
    pytest.importorskip('sksurv')
    from sksurv.linear_model import CoxPHSurvivalAnalysis
    log = example_log(300, 1)
    train, test = log.split(seed=1)
    m = ProcessModel(transitions=PerEdge(survpm.models.SksurvEdge(CoxPHSurvivalAnalysis()))).fit(
        train, features=['history_visits', 'history_elapsed_days'])
    assert np.isfinite(m.nll(train)['nll_per_interval'])        # на тесте у ступенчатой S(t) бывает −inf
    with pytest.raises(ValueError):
        survpm.models.SksurvEdge(CoxPHSurvivalAnalysis()).fit(np.ones(5), np.ones(5, bool))
    syn = ModelGenerator(m, seed=0).generate(EventLog.start(20, 'A'), max_steps=20)
    assert len(syn.events) > 20
