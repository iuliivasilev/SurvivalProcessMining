import numpy as np
import pandas as pd
import pytest

import survpm as sp
from survpm.metrics.survival import predicted_survival
from survpm.tasks import prefixes


def trace(states, times, **columns):
    df = pd.DataFrame(dict(case_id='a', activity=list(states), timestamp=times, **columns))
    return sp.EventLog.from_frame(df, {k: k for k in df.columns[:3]}, time_unit='D').prepare(
        dict(starts=['A'], terminals=['D']))


class Certain(sp.EdgeModel):
    discrete = True

    def fit(self, durations, events, Z=None, **kw):
        return self

    def survival(self, t, Z=None, **kw):
        return (np.asarray(t)[None, :] < 1.).astype(float)


def test_discrete_nll_through_process_model():
    log = trace('AD', [0, 1])
    model = sp.ProcessModel(transitions=Certain).fit(log)
    with pytest.warns(UserWarning, match='joint_nll'):
        scores = sp.tasks.NextEventTask(times=[1, 2]).evaluate(model, log)
    assert model.nll(log)['nll_per_interval'] == pytest.approx(0.)
    assert scores.set_index('metric').value['joint_nll'] == pytest.approx(0.)


def test_tied_measurements_at_fit_and_prediction():
    log = trace('ABCD', [0, 0, 0, 1], lab=[2, 9, 10, 40])
    pts = sp.tasks.NextEventTask().points(log)
    X = sp.streamdata.DefaultStreamData().at(prefixes(log, pts))
    assert X.lab.tolist() == [2, 9, 10]
    assert X.lab_n.tolist() == [1, 2, 3]
    assert sp.features.at_entry(log.intervals(), log).lab.tolist() == [2, 9, 10]
    for tv in [False, True]:
        model = sp.ProcessModel().fit(log, features=['lab'], time_varying=tv)
        assert model.transitions.training_X.lab.tolist() == [2, 9, 10]


def test_simultaneous_start_excludes_terminal():
    log = trace('AD', [0, 0])
    model = sp.ProcessModel().fit(log)
    assert predicted_survival(model, log, np.array([0., 1.]))[0, 0] == 1.
    table = sp.tasks.TimeToTerminalTask(times=[0., 1.]).table(model, log)
    assert table['S:0'].tolist() == [1.]


def test_overridden_public_survival_used_in_metrics():
    class Calibrated(sp.MarkovForecaster):
        def survival(self, *args, **kwargs):
            out = super().survival(*args, **kwargs)
            out['survival'] **= 2
            return out.assign(cdf=1 - out.survival)
    log = trace('AD', [0, 1])
    model = sp.ProcessModel().fit(log)
    f = Calibrated(model)
    assert predicted_survival(model, log, np.array([1.]), f)[0, 0] == pytest.approx(np.exp(-2))


def test_string_literals_and_missing_values(tmp_path):
    truth = sp.ChoiceThenTimeModel([dict(src='A', dst='NA', p=1., dist=('exponential', {'mean': 1.}))])
    start = sp.EventLog.start(6, 'A', prefix='00')
    start.cases['text'] = ['NA', 'N/A', 'NULL', 'NaN', '', None]
    result = sp.ModelGenerator(truth, seed=1).simulate(start)
    result.save(tmp_path)
    loaded = sp.experiment.SimulationResult.load(tmp_path).complete
    assert loaded.events.activity.tolist() == result.complete.events.activity.tolist()
    assert loaded.cases.text.tolist()[:5] == start.cases.text.tolist()[:5]
    assert pd.isna(loaded.cases.text.iloc[-1])


def test_late_static_diagnostic_survives_prepare_and_select():
    df = pd.DataFrame(dict(case_id=['a','a','b','b'], activity=list('ADAD'),
                           timestamp=[0,1,0,1], lab=[None,5,4,4]))
    with pytest.warns(UserWarning, match='leak'):
        log = sp.EventLog.from_frame(df, {k:k for k in df.columns[:3]}, time_unit='D', static=['lab'])
    log = log.prepare(dict(starts=['A'], terminals=['D']))
    assert 'late_static' in set(log.select(['a']).check().issue)
    assert 'late_static' not in set(log.select(['b']).check().issue)


def test_prefix_batches_are_equivalent():
    log = trace('ABACD', [0, 1, 2, 2, 3])
    model = sp.ProcessModel().fit(log)
    for cls in [sp.tasks.NextEventTask, sp.tasks.LandmarkTask, sp.tasks.TimeToTerminalTask]:
        ref = cls(times=[1, 2]).table(model, log)
        batched = cls(times=[1, 2], batch_size=2).table(model, log)
        cols = ref.columns.drop('step', errors='ignore')
        pd.testing.assert_frame_equal(ref[cols], batched[cols])


def test_competing_discrete_ties_use_first_edge():
    log = trace('AD', [0, 1])
    net = sp.Network.from_edges([('A', 'D'), ('A', 'E')], ['A'], ['D', 'E'])
    model = sp.ProcessModel(net, transitions=Certain).fit(log)
    step = model.predict({'state': 'A'})[0]
    np.testing.assert_allclose(step.p, [1., 0.], atol=1e-14)
    np.testing.assert_allclose(step.exit_cdf([0.999, 1.]), [[0., 1.], [0., 0.]], atol=1e-14)
    assert step.event_mass(0, 1.) == 1.
    assert step.event_mass(1, 1.) == 0.
    assert model.nll(log)['nll_per_interval'] == pytest.approx(0.)


def test_missing_first_measurement_and_independent_measurement():
    log = trace('ABD', [0, 0, 1], lab=[None, 9, 10])
    extra = pd.DataFrame(dict(case_id=['a'], timestamp=[log.events.timestamp.iloc[0]], feature='extra', value=5))
    log = log.add_measurements(extra)
    X = sp.features.at_entry(log.intervals(), log, window='1D')
    assert pd.isna(X.lab.iloc[0]) and X.lab.iloc[1] == 9
    assert X.lab_n.tolist() == [0, 1]
    assert X.extra.tolist() == [5, 5]
    pts = sp.tasks.NextEventTask().points(log)
    Y = sp.streamdata.DefaultStreamData().at(prefixes(log, pts))
    assert Y.lab_n.tolist() == [0, 1]
    assert Y.extra.tolist() == [5, 5]


def test_merged_simultaneous_rows_see_all_their_measurements():
    # Sepsis: несколько анализов одного забора — строки одного состояния в один момент.
    for labs in ([('crp', 5.), ('leuc', 9.)], [('leuc', 9.), ('crp', 5.)]):
        rows = [dict(case_id='a', activity='A', timestamp=0, crp=None, leuc=None)]
        rows += [dict(case_id='a', activity='B', timestamp=1, **{'crp': None, 'leuc': None, f: v}) for f, v in labs]
        rows += [dict(case_id='a', activity='D', timestamp=2, crp=None, leuc=None)]
        df = pd.DataFrame(rows)
        log = sp.EventLog.from_frame(df, {k: k for k in df.columns[:3]}, time_unit='D',
                                     dynamic=['crp', 'leuc']).prepare(
            dict(starts=['A'], terminals=['D'], repeats='simultaneous'))
        X = sp.features.at_entry(log.intervals(), log)
        assert X.crp.tolist()[1] == 5. and X.leuc.tolist()[1] == 9.
        Y = sp.streamdata.DefaultStreamData().at(prefixes(log, sp.tasks.NextEventTask().points(log)))
        assert Y.crp.tolist()[1] == 5. and Y.leuc.tolist()[1] == 9.
