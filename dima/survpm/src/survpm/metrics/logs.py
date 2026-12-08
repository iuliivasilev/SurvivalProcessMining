"""Метрики журналов: насколько синтетический журнал похож на тестовый.

Синтетика по умолчанию — :func:`simulate_like`: те же объекты, что в тесте, стартуют в те же
моменты и в тех же состояниях, генерируются моделью, а у цензурированных в тесте объектов
наблюдение обрывается в тот же момент. Можно передать свой журнал (``synthetic=``), например
обучающий журнал как базовую линию.

* ``emd`` — EMD стохастических языков (трассы как строки, нормированный Левенштейн; POT);
* ``cfld``, ``ngram_3``, ``cycle_time_emd`` (часы), ``absolute_event_emd`` (часы) —
  log-distance-measures;
* ``edge_ks`` — KS двух выборок длительностей по каждому ребру, среднее с весами числа переходов теста;
* ``temporal_deviation_share`` — доля тестовых трасс с отклонением от temporal profile
  синтетики (PM4Py).

log-distance-measures формально требует Python < 3.13:
``pip install --ignore-requires-python log-distance-measures jellyfish pulp``.
"""
import datetime

import numpy as np
import pandas as pd
from scipy import stats

from ..adapters import to_pm4py_log
from .common import MetricGroup, prepared

LDM = ('cfld', 'ngram_3', 'cycle_time_emd', 'absolute_event_emd')


def simulate_like(model, test, seed=0, prefix='sim-'):
    """Синтетический журнал «как тест»: старт тех же объектов, генерация моделью, обрыв
    цензурированных объектов в момент конца их наблюдения в тесте; правила — как у модели."""
    from ..generation import ModelGenerator
    log = prepared(model, test)
    generated = ModelGenerator(model, seed=seed).generate(log.starts(prefix))
    obs = log.observation.set_index('case_id')
    ends = generated.now.copy()
    censored = obs.index[obs.event == 0]
    ends.loc[[f'{prefix}{c}' for c in censored]] = obs.loc[censored, 'end'].to_numpy()
    return prepared(model, generated.cut(ends))


def language(events):
    """Стохастический язык журнала ``case_id, activity, timestamp``: ``{трасса: доля}``."""
    traces = events.groupby('case_id', sort=False)['activity'].agg(tuple)
    return traces.value_counts(normalize=True).to_dict()


def language_emd(log_language, model_language):
    """EMD между стохастическими языками с нормированным Левенштейном, как в PM4Py; матрица
    только «варианты одного журнала × варианты другого» (PM4Py без POT строит плотную ЛП)."""
    import jellyfish
    import ot
    activities = sorted({a for trace in [*log_language, *model_language] for a in trace})
    code = {a: chr(0x4E00 + i) for i, a in enumerate(activities)}
    left = [''.join(code[a] for a in trace) for trace in log_language]
    right = [''.join(code[a] for a in trace) for trace in model_language]
    distance = np.array([[jellyfish.levenshtein_distance(x, y) / max(len(x), len(y), 1) for y in right] for x in left])
    weights = [np.array(list(lang.values()), dtype=float) for lang in (log_language, model_language)]
    return float(ot.emd2(weights[0] / weights[0].sum(), weights[1] / weights[1].sum(), distance))


def edge_ks(test_intervals, synthetic_intervals):
    """Средний KS (две выборки) длительностей завершённых переходов по рёбрам, веса — число переходов теста."""
    a = test_intervals.loc[test_intervals.observed]
    b = synthetic_intervals.loc[synthetic_intervals.observed]
    values, weights = [], []
    for (src, dst), x in a.groupby(['src', 'dst']).duration:
        y = b.loc[(b.src == src) & (b.dst == dst), 'duration']
        if len(y):
            values.append(stats.ks_2samp(x, y).statistic)
            weights.append(len(x))
    return float(np.average(values, weights=weights)) if values else np.nan


def deviation_share(test_events, synthetic_events):
    """Доля тестовых трасс с отклонением от temporal profile, построенного по синтетике."""
    import pm4py
    profile = pm4py.discover_temporal_profile(to_pm4py_log(synthetic_events))
    deviations = pm4py.conformance_temporal_profile(to_pm4py_log(test_events), profile)
    return float(np.mean([len(d) > 0 for d in deviations]))


def _ldm():
    try:
        from log_distance_measures.absolute_event_distribution import absolute_event_distribution_distance
        from log_distance_measures.config import EventLogIDs
        from log_distance_measures.control_flow_log_distance import control_flow_log_distance
        from log_distance_measures.cycle_time_distribution import cycle_time_distribution_distance
        from log_distance_measures.n_gram_distribution import n_gram_distribution_distance
    except ImportError as error:
        raise ImportError("log-distance-measures is required: pip install --ignore-requires-python "
                          "log-distance-measures jellyfish pulp") from error
    ids = EventLogIDs(case='case_id', activity='activity', start_time='timestamp', end_time='timestamp')
    return dict(
        cfld=lambda a, b: control_flow_log_distance(a, ids, b, ids, parallel=False),
        ngram_3=lambda a, b: n_gram_distribution_distance(a, ids, b, ids, n=3, normalize=True),
        cycle_time_emd=lambda a, b: cycle_time_distribution_distance(a, ids, b, ids,
                                                                     bin_size=datetime.timedelta(hours=1)),
        absolute_event_emd=lambda a, b: absolute_event_distribution_distance(a, ids, b, ids))


class LogMetrics(MetricGroup):
    """Сравнение тестового журнала с синтетическим (по умолчанию — :func:`simulate_like`)."""
    level = 'log'
    names = ('emd',) + LDM + ('edge_ks', 'temporal_deviation_share')

    def compute(self, model, test, synthetic=None, seed=0, **context):
        log = prepared(model, test)
        synthetic = simulate_like(model, test, seed) if synthetic is None else prepared(model, synthetic)
        a, b = log.events.reset_index(drop=True), synthetic.events.reset_index(drop=True)
        out = {}
        if 'emd' in self.metrics:
            out['emd'] = language_emd(language(a), language(b))
        wanted = [n for n in LDM if n in self.metrics]
        if wanted:
            functions = _ldm()
            for name in wanted:
                out[name] = float(functions[name](a, b))
        if 'edge_ks' in self.metrics:
            out['edge_ks'] = edge_ks(log.intervals(), synthetic.intervals())
        if 'temporal_deviation_share' in self.metrics:
            out['temporal_deviation_share'] = deviation_share(a, b)
        return out
