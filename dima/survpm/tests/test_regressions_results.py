"""Регрессионные тесты: ошибки, искажающие результаты (прогноз при признаках истории, утечки признаков, числовое время)."""
import warnings

import numpy as np
import pandas as pd
import pytest

import survpm
from survpm import DefaultHistoryFeatures, EventLog, Forecaster, MarkovForecaster, ModelGenerator, ProcessModel, SimulationForecaster
from survpm.steps import EmptyStep
from survpm.network import Network
from survpm.steps import ChoiceThenTimeStep

T0 = pd.Timestamp('2025-01-01', tz='UTC')
DAY = pd.Timedelta(1, unit='D')


class LoopTruth:
    """A → B → (A | C); вероятность выхода в C растёт с числом визитов в B."""
    network = Network.from_edges([('A', 'B'), ('B', 'A'), ('B', 'C')], ['A'], ['C'])
    history_features = DefaultHistoryFeatures()

    def predict(self, X, **kw):
        steps = []
        for _, r in X.iterrows():
            if r.state == 'C':
                steps.append(EmptyStep())
            elif r.state == 'A':
                steps.append(ChoiceThenTimeStep(['B'], [1.], [('exponential', {'mean': 1.})], r.elapsed))
            else:
                pc = min(.9, .2 * r.get('history_visits', 1))
                steps.append(ChoiceThenTimeStep(['A', 'C'], [1 - pc, pc], [('exponential', {'mean': 1.})] * 2,
                                                r.elapsed))
        return steps


@pytest.fixture(scope='module')
def loop_log():
    log = ModelGenerator(LoopTruth(), seed=3).generate(EventLog.start(1500, 'A', T0))
    return log.prepare(dict(starts=['A'], terminals=['C']))


def ad_log(n=300, seed=1):
    truth = survpm.datasets.ad_model()
    log = ModelGenerator(truth, seed=seed).generate(EventLog.start(n, truth.network.starts[0], T0))
    log = log.censor(survpm.StudyEnd(days=60))
    return log.prepare(dict(starts=truth.network.starts, terminals=truth.network.terminals))


# 1. Формульные прогнозы и признаки истории ------------------------------------------------------

def test_history_model_defaults_to_simulation_and_formula_warns(loop_log):
    model = ProcessModel().fit(loop_log, features=['history_visits'])
    assert model.history_features_used == ['history_visits']
    assert isinstance(model.forecaster(), SimulationForecaster)
    with pytest.warns(UserWarning, match='fixed after'):
        MarkovForecaster(model)
    start = EventLog.start(1, 'A', T0, rules=loop_log.rules)
    sim = model.forecaster(n_paths=3000, seed=1).survival(start, [10.]).survival.iloc[0]
    truth = SimulationForecaster(LoopTruth(), n_paths=3000, seed=1).survival(start, [10.]).survival.iloc[0]
    assert sim == pytest.approx(truth, abs=.05)


def test_static_features_keep_formula_forecaster():
    log = ad_log()
    model = ProcessModel().fit(log)
    assert model.history_features_used == []
    assert isinstance(model.forecaster(), MarkovForecaster)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        MarkovForecaster(model)


# 2. Утечка будущего в статические признаки ---------------------------------------------------

def wide_log():
    return pd.DataFrame(dict(case=['a', 'a', 'a', 'b', 'b'], act=['S', 'X', 'T', 'S', 'T'],
                             t=['2025-01-01', '2025-01-02', '2025-01-05', '2025-01-01', '2025-01-03'],
                             age=['70', '70', '70', '40', ''],
                             lab=['', '', '7.5', '', '3.0']))


def test_late_value_is_dynamic_not_static():
    log = EventLog.from_frame(wide_log(), dict(case_id='case', activity='act', timestamp='t'))
    assert log.static == ['age'] and log.dynamic == ['lab']
    start = log.prepare(dict(starts=['S'], terminals=['T'])).cut(T0)
    X = survpm.streamdata.DefaultStreamData().at(start)
    assert 'lab' not in X or X.lab.isna().all()


def test_explicit_late_static_warns():
    with pytest.warns(UserWarning, match='leak from the future'):
        EventLog.from_frame(wide_log(), dict(case_id='case', activity='act', timestamp='t'), static=['lab'])


# 3. Метрики для своего Forecaster -------------------------------------------------------------

class DateForecaster(Forecaster):
    """Интенсивность зависит от даты «сейчас» — не только от X без time."""
    def cumulative_incidence(self, X, times, **kw):
        rows = []
        for _, r in X.iterrows():
            lam = 1. if pd.Timestamp(r.time).day % 2 else 2.
            rows += [dict(case_id=r.case_id, horizon=t, outcome=self.terminals[0], cdf=1 - np.exp(-lam*t))
                     for t in times]
        return pd.DataFrame(rows)


def test_metrics_use_direct_forecast_for_custom_forecaster():
    log = ad_log(50)
    model = ProcessModel().fit(log)
    two = log.select(log.case_ids[:2])
    events, obs = two.events.copy(), two.observation.copy()
    later = two.case_ids[1]
    events.loc[events.case_id == later, 'timestamp'] += DAY
    obs.loc[obs.case_id == later, 'end'] += DAY
    two = EventLog(events, two.cases, two.measurements, None, obs, two.rules)
    forecaster = DateForecaster(model)
    oc = survpm.metrics.common.outcomes(two)
    start = two.cut(pd.Series(oc.entry.to_numpy(), index=oc.case_id))
    direct = forecaster.survival(start, [1.]).survival.to_numpy()
    inside = survpm.metrics.predicted_survival(model, two, np.array([1.]), forecaster).ravel()
    assert direct[0] != pytest.approx(direct[1])
    assert inside == pytest.approx(direct)


# 4. Независимые обучения (фолды) --------------------------------------------------------------

class CountingEdges(survpm.PerEdge):
    def fit(self, intervals, network, X=None):
        self.n = getattr(self, 'n', 0) + len(intervals)     # меняет self — так делать не надо, но бывает
        result = super().fit(intervals, network, X)
        result.n = self.n
        return result


def test_fit_does_not_carry_state_between_calls():
    log = ad_log(100)
    spec = ProcessModel(transitions=CountingEdges())
    a = spec.fit(log.select(log.case_ids[:50]))
    b = spec.fit(log.select(log.case_ids[50:]))
    assert a.transitions.n == len(a.training_intervals)
    assert b.transitions.n == len(b.training_intervals)


def test_crossvalidator_fits_a_copy():
    class Stateful:
        calls = 0

        def fit(self, train):
            self.calls += 1
            return self
    cv = survpm.CrossValidator(k=2)
    spec = Stateful()
    assert cv.fit('m', spec, None).calls == 1 and cv.fit('m', spec, None).calls == 1 and spec.calls == 0


# 5. SimulationForecaster и завершённые объекты ------------------------------------------------

def test_simulation_matches_markov_for_finished_case():
    log = ad_log()
    model = ProcessModel().fit(log)
    done = log.observation.loc[log.observation.event == 1, 'case_id'].iloc[0]
    one = log.select([done])
    markov = MarkovForecaster(model).survival(one, [0., 1.]).survival.to_numpy()
    sim = SimulationForecaster(model, n_paths=20, seed=1).survival(one, [0., 1.]).survival.to_numpy()
    assert sim == pytest.approx(markov)
    assert markov == pytest.approx([0., 0.])


# 6. Числовое время ------------------------------------------------------------------------------

def numeric_frame():
    return pd.DataFrame(dict(case=['a', 'a', 'b', 'b'], act=['S', 'T', 'S', 'T'], t=[0, 2.5, 0, 4]))


def test_numeric_time_requires_unit():
    with pytest.raises(ValueError, match='time_unit'):
        EventLog.from_frame(numeric_frame(), dict(case_id='case', activity='act', timestamp='t'))


def test_numeric_time_with_unit():
    log = EventLog.from_frame(numeric_frame(), dict(case_id='case', activity='act', timestamp='t'), time_unit='h')
    iv = log.prepare(dict(starts=['S'], terminals=['T'])).intervals()
    assert iv.duration.to_numpy() == pytest.approx([2.5 / 24, 4 / 24])


# 7. Генерация линейна по числу объектов ----------------------------------------------------------

def test_generation_scales_linearly():
    import time
    truth = survpm.datasets.ad_model()
    start = truth.network.starts[0]

    def seconds(n):
        t = time.perf_counter()
        ModelGenerator(truth, seed=1).generate(EventLog.start(n, start, T0))
        return time.perf_counter() - t
    seconds(200)
    small, large = seconds(1000), seconds(4000)
    assert large < 8 * small         # квадратичный рост дал бы ~16×


def test_stream_data_can_limit_features():
    log = EventLog.from_frame(wide_log(), dict(case_id='case', activity='act', timestamp='t'))
    log = log.prepare(dict(starts=['S'], terminals=['T']))
    full = survpm.streamdata.DefaultStreamData().at(log)
    only_age = survpm.streamdata.DefaultStreamData(features=['age']).at(log)
    assert {'lab', 'lab_age', 'lab_n'} <= set(full.columns)
    assert 'age' in only_age and not {'lab', 'lab_age', 'lab_n'} & set(only_age.columns)
    assert only_age.age.tolist() == full.age.tolist()
