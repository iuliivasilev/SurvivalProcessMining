"""Общее для групп метрик: подготовка тестового журнала и исходы трасс."""
import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)


def prepared(model, log):
    """Журнал по правилам модели (начала, терминалы, повторы); без модели — как есть (после ``prepare``)."""
    if hasattr(model, '_prepared'):
        return model._prepared(log)[0]
    if log.rules is None:
        raise ValueError('Pass a log after prepare(rules)')
    return log


def outcomes(log):
    """Исход каждой трассы: ``case_id, entry, end, duration`` (дни от первого события), ``event`` (1 — дошла)."""
    entry = log.events.groupby('case_id').timestamp.min()
    obs = log.observation.loc[log.observation.case_id.isin(entry.index)].copy()
    obs['entry'] = obs.case_id.map(entry)
    obs['duration'] = ((obs.end - obs.entry) / DAY).astype(float).clip(lower=0)
    obs['event'] = obs.event.astype(int)
    return obs[['case_id', 'entry', 'end', 'duration', 'event']].reset_index(drop=True)


def selected(names, available, group):
    """Имена метрик группы: все (``None``) или проверенный список."""
    if names is None:
        return list(available)
    names = [names] if isinstance(names, str) else list(names)
    unknown = [n for n in names if n not in available]
    if unknown:
        raise ValueError(f'{group}: unknown metrics {unknown}; available {list(available)}')
    return names


class MetricGroup:
    """Группа метрик: ``metrics`` — имена (по умолчанию все), :meth:`compute` → ``{имя: значение}``.

    Своя группа — подкласс с ``level``, ``names`` и ``compute(model, test, **context)``;
    подключается в :func:`survpm.evaluate` через :func:`survpm.metrics.register_group`.
    """
    level = None
    names = ()

    def __init__(self, metrics=None):
        self.metrics = selected(metrics, self.names, type(self).__name__)

    def compute(self, model, test, **context):
        raise NotImplementedError

    def table(self, model, test, label='model', **context):
        """Длинная таблица ``level, model, metric, value``."""
        values = self.compute(model, test, **context)
        return pd.DataFrame([dict(level=self.level, model=label, metric=n, value=values.get(n, np.nan))
                             for n in self.metrics])
