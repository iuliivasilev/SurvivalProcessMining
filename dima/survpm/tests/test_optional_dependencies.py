"""Оценка без PM4Py, короткий repr журнала, generate(n)."""
import importlib.util
import sys

import pytest

import survpm
from survpm.metrics.core import MissingDependency


@pytest.fixture(scope="module")
def fitted():
    log = survpm.datasets.generate_ad_log(100, seed=1)
    train, test = log.split(seed=1)
    return train, test, survpm.ProcessModel().fit(train)


@pytest.fixture
def no_pm4py(monkeypatch):
    """Окружение без PM4Py (и Ebi): find_spec не находит пакет, import падает."""
    real = importlib.util.find_spec
    hidden = ("pm4py", "ebi")
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name.split(".")[0] in hidden else real(name, *a, **k))
    for name in hidden:
        monkeypatch.setitem(sys.modules, name, None)


def _forbid_petri(monkeypatch, model):
    def boom(*a, **k):
        raise AssertionError("the Petri net must not be built when PM4Py is missing")
    monkeypatch.setattr(model, "to_pm4py", boom, raising=False)


def test_evaluate_with_train_without_pm4py(fitted, no_pm4py, monkeypatch):
    train, test, model = fitted
    _forbid_petri(monkeypatch, model)
    with pytest.warns(survpm.MetricsSkippedWarning):
        table = model.evaluate(test, train=train)
    assert "ibs" in set(table.metric)
    reasons = {s["metric"]: s["reason"] for s in table.attrs["skipped"]}
    for name in ("fitness_token", "precision_token", "generalization", "simplicity",
                 "entropic_relevance", "uemsc", "temporal_deviation_share"):
        assert reasons[name] == "dependency"


@pytest.mark.parametrize("group", ["petri", "stochastic"])
def test_metric_groups_without_pm4py_are_skipped(fitted, no_pm4py, monkeypatch, group):
    train, test, model = fitted
    _forbid_petri(monkeypatch, model)
    with pytest.warns(survpm.MetricsSkippedWarning):
        table = survpm.evaluate(model, test, group, train=train)
    assert table.empty
    assert {s["reason"] for s in table.attrs["skipped"]} == {"dependency"}


@pytest.mark.parametrize("name", ["fitness_token", "simplicity", "uemsc"])
def test_explicit_metric_without_pm4py_is_an_error(fitted, no_pm4py, monkeypatch, name):
    train, test, model = fitted
    _forbid_petri(monkeypatch, model)
    with pytest.raises(MissingDependency, match="pip install"):
        model.evaluate(test, train=train, metrics=[name])


def test_evaluate_petri_without_pm4py(fitted, no_pm4py):
    train, test, model = fitted
    with pytest.warns(survpm.MetricsSkippedWarning):
        table = survpm.metrics.evaluate_petri(model, test, train=train)
    assert table.empty


def test_crossvalidation_with_net_metrics_without_pm4py(no_pm4py):
    log = survpm.datasets.generate_ad_log(120, seed=3)
    cv = survpm.CrossValidator(k=2).add_metrics("all")
    with pytest.warns(survpm.MetricsSkippedWarning):
        table = cv.run(log, progress=None)
    assert "inductive" not in set(table.model)
    assert {"naive", "censor_aware"} <= set(table.model)


def test_eventlog_repr_is_short(fitted):
    train, _, _ = fitted
    text = repr(train)
    assert text.startswith("EventLog(cases=")
    assert "starts=['A'], terminals=['D']" in text
    assert "\n" not in text and len(text) < 200


def test_generate_n_cases_from_the_model_start(fitted):
    _, _, model = fitted
    generator = survpm.ModelGenerator(model, seed=1)
    log = generator.generate(5, horizon=60)
    same = generator.generate(survpm.EventLog.start(5, "A"), horizon=60)
    assert log.case_ids == same.case_ids
    assert log.events.equals(same.events)
    result = generator.simulate(5, censoring=survpm.RandomLoss(10), seed=1)
    assert len(result.observed.case_ids) == 5


def test_generate_n_needs_a_single_start():
    class TwoStarts:
        network = survpm.Network.from_edges([("A", "C"), ("B", "C")], ["A", "B"], ["C"])
        history_features = None
    with pytest.raises(ValueError, match="start states"):
        survpm.ModelGenerator(TwoStarts(), seed=1).generate(3)
    with pytest.raises(TypeError):
        survpm.ModelGenerator(TwoStarts(), seed=1).generate(True)


def test_all_metrics_of_a_model_with_two_starts():
    """С PM4Py или без: у модели с двумя стартами метрики сети пропускаются, а не роняют расчёт."""
    log = survpm.datasets.generate_ad_log(120, seed=1)
    events = log.events.copy()
    first = events.groupby("case_id").head(1).index[:60]
    events.loc[first, "activity"] = "A2"
    two = survpm.EventLog(events, log.cases, log.measurements, None, log.observation) \
        .prepare({"starts": ["A", "A2"], "terminals": ["D"]})
    train, test = two.split(seed=1)
    model = survpm.ProcessModel().fit(train)
    with pytest.warns(survpm.MetricsSkippedWarning):
        table = model.evaluate(test, metrics=["survival", "petri", "stochastic"])
    assert "ibs" in set(table.metric)
    assert {s["level"] for s in table.attrs["skipped"]} >= {"petri", "stochastic"}
    assert all(s["reason"] in ("input", "dependency") for s in table.attrs["skipped"])
    if importlib.util.find_spec("pm4py") is not None:
        with pytest.raises(Exception, match="single start"):
            model.evaluate(test, metrics=["fitness_token"])


def test_censored_mle_equals_events_over_exposure_and_naive_is_biased_up():
    rates = {("A", "B"): .25, ("A", "C"): .10, ("B", "C"): .10, ("B", "D"): .06, ("B", "A"): .04,
             ("C", "D"): .12, ("C", "B"): .08}
    truth = survpm.ProcessModel(survpm.Network.from_edges(list(rates), ["A"], ["D"]),
                                survpm.ExponentialTransitionModel(rates=rates))
    log = survpm.ModelGenerator(truth, seed=1).simulate(3000, censoring=survpm.RandomLoss(10), seed=1).observed
    iv = log.intervals()
    aware = survpm.ProcessModel().fit(log).edges_table().set_index(["src", "dst"]).rate
    naive = survpm.ProcessModel().fit(log, use_censoring=False).edges_table().set_index(["src", "dst"]).rate
    exposure = iv.groupby("src").duration.sum()
    for (s, d), true in rates.items():
        events = int(((iv.src == s) & (iv.dst == d) & iv.observed).sum())
        assert aware[(s, d)] == pytest.approx(events / exposure[s], rel=1e-9)
        assert naive[(s, d)] > aware[(s, d)]
    error = lambda est: sum(abs(est[e] / r - 1) for e, r in rates.items()) / len(rates)
    assert error(aware) < 0.12 < error(naive)


def test_weibull_fit_recovers_the_generating_weibull_model():
    """Правдоподобие конкурирующих рёбер и генерация согласованы и для неэкспоненциальных рёбер."""
    truth = survpm.ProcessModel(transitions="weibull").fit(survpm.datasets.generate_ad_log(800, seed=3))
    log = survpm.ModelGenerator(truth, seed=5).simulate(4000, censoring=survpm.RandomLoss(10), seed=5).observed
    refit = survpm.ProcessModel(truth.network, transitions="weibull").fit(log)
    for edge, model in truth.transitions.edges.items():
        t = [1., 5., 10.]
        assert abs(refit.transitions.edges[edge].survival(t)[0] - model.survival(t)[0]).max() < 0.05
