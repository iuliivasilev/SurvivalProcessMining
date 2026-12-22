"""Стабильный публичный API — StepModel, ChoiceThenTimeModel от X,
HistoryFeatures как интерфейс, TransitionModel как базовый класс, survpm.testing."""
import numpy as np
import pandas as pd
import pytest

import survpm
from survpm import (ChoiceThenTimeModel, DefaultHistoryFeatures, EdgeModel, EventLog, Forecaster,
                    HistoryFeatures, MarkovForecaster, ModelGenerator, PerEdge, ProcessModel, Selector,
                    SimulationForecaster, StepModel, TransitionModel)
from survpm import testing as T

T0 = pd.Timestamp('2025-01-01', tz='UTC')


# 1. StepModel и ChoiceThenTimeModel с признаками ------------------------------------------------

def test_step_model_base():
    assert isinstance(ProcessModel(), StepModel)
    assert isinstance(survpm.datasets.ad_model(), StepModel)
    with pytest.raises(TypeError):
        StepModel()


def loop_truth():
    """A → B → (A | C): вероятность выхода в C растёт с числом визитов B, время в B — от возраста."""
    return ChoiceThenTimeModel([
        dict(src='A', dst='B', p=1., dist=('exponential', {'mean': 1.})),
        dict(src='B', dst='A', p=lambda x: 1 - min(.9, .2 * x['history_visits']),
             dist=('exponential', {'mean': 1.})),
        dict(src='B', dst='C', p=lambda x: min(.9, .2 * x['history_visits']),
             dist=('exponential', {'mean': lambda x: 1. if x.get('Age', 0) < 50 else 3.})),
    ])


def test_choice_then_time_depends_on_x():
    truth = loop_truth()
    assert truth.depends_on_x
    X = pd.DataFrame(dict(case_id=['a', 'b'], state=['B', 'B'], elapsed=[0., 0.], history_visits=[1, 4],
                          Age=[30, 70]))
    one, four = truth.predict(X)
    assert one.p.tolist() == pytest.approx([.8, .2]) and four.p.tolist() == pytest.approx([.2, .8])
    assert one.mean_time(1) == pytest.approx(1.) and four.mean_time(1) == pytest.approx(3.)
    young = ModelGenerator(truth, seed=1).generate(EventLog.start(400, 'A', T0, X={'Age': 30}))
    old = ModelGenerator(truth, seed=1).generate(EventLog.start(400, 'A', T0, X={'Age': 70}))
    assert (old.observation.end - T0).mean() > (young.observation.end - T0).mean()
    T.check_step_model(truth)


def test_choice_then_time_static_unchanged():
    log1 = survpm.datasets.generate_ad_log(50, 3)
    assert not survpm.datasets.ad_model().depends_on_x
    assert len(log1.case_ids) == 50


def test_negative_probability_is_an_error():
    bad = ChoiceThenTimeModel([dict(src='A', dst='B', p=lambda x: -1., dist=('exponential', {'mean': 1.}))])
    with pytest.raises(ValueError, match='non-negative'):
        bad.predict(pd.DataFrame(dict(state=['A'])))


# 2. HistoryFeatures — интерфейс -----------------------------------------------------------------

def test_history_features_is_the_interface():
    assert issubclass(DefaultHistoryFeatures, HistoryFeatures)
    assert survpm.models.HistoryFeatures is HistoryFeatures
    base = HistoryFeatures()                      # базовый класс: без своих признаков
    assert type(base) is HistoryFeatures and base.at_entry({'a': 1}, 'A', None, []) == {'a': 1}


def test_custom_history_features_only_at_entry():
    class LastActivity(HistoryFeatures):
        def at_entry(self, X, state, t, history):
            return dict(X, n_events=len(history))
    T.check_history_features(LastActivity())
    log = survpm.datasets.generate_ad_log(120, 2)
    model = ProcessModel(history_features=LastActivity()).fit(log, features=['n_events'])
    assert model.feature_columns == ['n_events']


# 3. TransitionModel — базовый класс ------------------------------------------------------------

def test_transition_model_base():
    assert isinstance(PerEdge(), TransitionModel)
    with pytest.raises(TypeError):
        TransitionModel()
    T.check_transition_model(PerEdge('weibull'))


# 4. survpm.testing ловит ошибки ---------------------------------------------------------------

def test_builtins_pass_all_checks():
    model, log = T._fitted_example()
    for report in [T.check_edge_model('exponential'), T.check_edge_model(survpm.WeibullEdge),
                   T.check_step_model(model), T.check_history_features(DefaultHistoryFeatures()),
                   T.check_stream_data(survpm.streamdata.DefaultStreamData()), T.check_selector(survpm.BestSelector('D')),
                   T.check_forecaster(MarkovForecaster(model)),
                   T.check_forecaster(SimulationForecaster(model, n_paths=50, seed=1)),
                   T.check_generator(ModelGenerator(model, seed=1)),
                   T.check_censoring(survpm.RandomLoss(30) + survpm.StudyEnd(days=40)),
                   T.check_metric(lambda m, t: 1.0)]:
        assert set(report.status) <= {'ok', 'skipped'}


class Growing(EdgeModel):
    """Ошибка: S(t) растёт."""
    def fit(self, d, e, Z=None, **kw):
        return self

    def survival(self, t, Z=None, **kw):
        n = 1 if Z is None else len(Z)
        return np.tile(np.minimum(1., .5 + .05 * np.asarray(t, float)), (n, 1))


class Accumulating(EdgeModel):
    """Ошибка: fit копит состояние между вызовами."""
    exponential = True
    total = 0.

    def fit(self, d, e, Z=None, **kw):
        self.total = self.total + float(np.sum(d))
        self.lam = float(np.sum(e)) / self.total
        return self

    def survival(self, t, Z=None, **kw):
        n = 1 if Z is None else len(Z)
        return np.exp(-np.outer(np.full(n, self.lam), np.asarray(t, float)))


def test_check_edge_model_catches_bugs():
    with pytest.raises(AssertionError, match='S\\(0\\) must be 1|increases'):
        T.check_edge_model(Growing)
    report = T.check_edge_model(Accumulating, raise_errors=False)
    assert report.set_index('check').status['refit independence'] == 'failed'


def test_check_selector_catches_negative_weights():
    class Negative(Selector):
        def weights(self, X, steps, **kw):
            return pd.DataFrame([(c, d, -1.) for c, s in zip(X.case_id, steps) for d in s.dst],
                                columns=['case_id', 'dst', 'weight'])
    report = T.check_selector(Negative(), raise_errors=False)
    assert 'failed' in report.status.tolist()


def test_check_forecaster_catches_unsafe_uses_only_x():
    model, _ = T._fitted_example()

    class ByDate(Forecaster):
        uses_only_X = True          # ошибка: прогноз зависит от даты

        def cumulative_incidence(self, X, times, **kw):
            rows = []
            for r in X.itertuples():
                lam = .5 if pd.Timestamp(r.time).day % 2 else .05
                rows += [dict(case_id=r.case_id, horizon=t, outcome='D', cdf=1 - np.exp(-lam * t)) for t in times]
            return pd.DataFrame(rows)
    report = T.check_forecaster(ByDate(model), raise_errors=False).set_index('check')
    assert report.status['same forecast inside metrics'] == 'failed'


# 5. Примеры из docs/contracts.md запускаются -----------------------------------------------------

def test_contracts_examples_run():
    import re
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'docs' / 'contracts.md'
    if not path.exists():
        pytest.skip('docs/contracts.md not found')
    ns = dict(np=np, pd=pd, survpm=survpm, train=survpm.datasets.generate_ad_log(150, 1))
    blocks = re.findall(r'```python\n(.*?)```', path.read_text(encoding='utf-8'), re.S)
    assert len(blocks) >= 4
    for block in blocks:
        exec(block, ns)
