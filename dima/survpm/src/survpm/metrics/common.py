"""Общее для групп метрик: подготовка тестового журнала и исходы трасс."""
import pandas as pd

DAY = pd.Timedelta(1, unit='D')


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
