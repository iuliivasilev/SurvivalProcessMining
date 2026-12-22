"""Векторный prepare, кэш MarkovForecaster, метрики без scikit-learn/scikit-survival."""
import numpy as np
import pandas as pd
import pytest

import survpm
from survpm.log import prepare
from survpm.metrics.recovery import adjusted_rand, normalized_mutual_info, macro_f1


def _slow_prepare(raw, start, terminal):
    """Эталон: по объектам по одному (режим simultaneous, без observation_end)."""
    raw = raw.sort_values(['case_id', 'timestamp'], kind='stable')
    parts, rows = [], []
    for cid, g in raw.groupby('case_id', sort=False):
        a = g.activity.to_numpy()
        s = np.flatnonzero(a == start)
        if not len(s):
            continue
        g, a = g.iloc[s[0]:], a[s[0]:]
        e = np.flatnonzero(a == terminal)
        if len(e):
            g, a = g.iloc[:e[0] + 1], a[:e[0] + 1]
        t = g.timestamp.to_numpy()
        new = np.r_[True, (a[1:] != a[:-1]) | (t[1:] != t[:-1])]
        parts.append(g.iloc[np.flatnonzero(new)])
        rows.append((cid, int(len(e) > 0), a[-1]))
    return pd.concat(parts)[['case_id', 'activity', 'timestamp']].reset_index(drop=True), rows


def test_vectorized_prepare_matches_per_case_loop():
    rng = np.random.default_rng(3)
    rows = []
    for c in range(300):
        k = rng.integers(1, 8)
        times = pd.Timestamp('2025-01-01') + pd.to_timedelta(np.sort(rng.integers(0, 15, k)), unit='D')
        rows += [(f'c{c}', a, t) for a, t in zip(rng.choice(list('ABST'), k), times)]
    raw = pd.DataFrame(rows, columns=['case_id', 'activity', 'timestamp']).sample(frac=1, random_state=0)
    log, cases = prepare(raw, 'S', 'T')
    ref, ref_cases = _slow_prepare(raw, 'S', 'T')
    pd.testing.assert_frame_equal(log, ref)
    assert list(zip(cases.case_id, cases.event, cases.last_state)) == ref_cases


def test_markov_cache_matches_row_by_row():
    log = survpm.datasets.generate_ad_log(400, seed=2)
    model = survpm.ProcessModel().fit(log, features=['history_visits'])
    with pytest.warns(UserWarning, match='fixed'):
        f = survpm.MarkovForecaster(model)
    cut = log.cut(log.events.timestamp.quantile(.5))
    X = f.data.at(cut.select(list(cut.case_ids[:40])))
    fast = f.cumulative_incidence(X, [1., 5.])
    for i in [0, 7, 21]:
        one = f.cumulative_incidence(X.iloc[[i]].reset_index(drop=True), [1., 5.])
        mine = fast.loc[fast.case_id == X.case_id.iloc[i]].reset_index(drop=True)
        assert np.allclose(one.cdf.to_numpy(), mine.cdf.to_numpy())


def test_label_metrics_without_sklearn():
    a, b = [0, 0, 1, 1, 2, 2], ['x', 'x', 'y', 'y', 'z', 'z']
    assert adjusted_rand(a, b) == pytest.approx(1.) and normalized_mutual_info(a, b) == pytest.approx(1.)
    assert adjusted_rand([0, 0, 1, 1], [0, 1, 0, 1]) == pytest.approx(-.5)
    assert macro_f1(['a', 'a', 'b'], ['a', 'b', 'b']) == pytest.approx(2 / 3)
    sk = pytest.importorskip('sklearn.metrics')
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 3, 50), rng.integers(0, 4, 50)
    assert adjusted_rand(x, y) == pytest.approx(sk.adjusted_rand_score(x, y))
    assert normalized_mutual_info(x, y) == pytest.approx(sk.normalized_mutual_info_score(x, y))
    assert macro_f1(x, y) == pytest.approx(sk.f1_score(x.astype(str), y.astype(str), average='macro'))


def test_ibs_fallback_matches_sksurv():
    rng = np.random.default_rng(1)
    n = 300
    T, C = rng.exponential(5, n), rng.exponential(8, n)
    d, T = T < C, np.minimum(T, C)
    train = pd.DataFrame(dict(duration=np.minimum(rng.exponential(5, n), rng.exponential(8, n)),
                              event=rng.random(n) < .6))
    grid = np.linspace(0, T.max(), 100)
    S = np.exp(-grid[None, :] / rng.uniform(3, 7, (n, 1)))
    times = np.linspace(1, 8, 15)
    own = survpm.evaluate_survival(S, durations=T, events=d, times=grid, horizons=times,
                                   train=(train.duration, train.event), metrics=['ibs']).value.iloc[0]
    assert 0 < own < 1
    pytest.importorskip('sksurv')
    from sksurv.metrics import integrated_brier_score
    from sksurv.util import Surv
    keep = T < train.duration.max()
    estimate = np.array([np.interp(times, grid, row) for row in S[keep]])
    ref = integrated_brier_score(Surv.from_arrays(train.event, train.duration), Surv.from_arrays(d[keep], T[keep]),
                                 estimate, times)
    assert own == pytest.approx(ref)


def test_simulation_stops_endless_paths_with_warning():
    log = survpm.datasets.generate_ad_log(200, seed=4)
    model = survpm.ProcessModel().fit(log)
    open_ids = log.observation.loc[log.observation.event == 0, 'case_id'].tolist()[:3]
    cut = log.select(open_ids)
    with pytest.warns(UserWarning, match='max_steps'):
        S = survpm.SimulationForecaster(model, n_paths=20, seed=0, max_steps=1).survival(cut, [1000.])
    assert (S.survival >= 0).all()


def test_current_state_vectorized_matches_groupby():
    log = survpm.datasets.generate_ad_log(300, seed=5)
    log.events = log.events.sample(frac=1, random_state=1)        # порядок строк не важен
    cur = survpm.streamdata.DefaultStreamData.current(log).set_index('case_id')
    ev = log.events.sort_values('timestamp', kind='stable')
    last = ev.groupby('case_id').tail(1).set_index('case_id')
    assert (cur.state == last.activity.reindex(cur.index)).all()
    visits = ev.merge(last.activity.rename('cur'), left_on='case_id', right_index=True).query('activity == cur') \
        .groupby('case_id').size()
    assert (cur.visits == visits.reindex(cur.index)).all()
