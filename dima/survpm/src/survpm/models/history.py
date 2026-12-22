"""Готовые построители признаков истории и их композиция :class:`FeatureUnion`.

Все — подклассы :class:`~survpm.HistoryFeatures`: считают признаки на входе в состояние только по
событиям не позже этого входа; обучаемое (список состояний) — только по обучающему журналу::

    builder = survpm.FeatureUnion(survpm.DefaultHistoryFeatures(), survpm.RFMFeatures(window_days=30),
                                  survpm.StateCountFeatures())
    model = survpm.ProcessModel(history_features=builder).fit(train, features=["rfm_frequency", "visits_B"])

Сравнение наборов признаков (ablation) — разные ``FeatureUnion`` и ``features`` на одном журнале.
"""
from copy import deepcopy

import numpy as np
import pandas as pd

from .features import HistoryFeatures, timestamp

DAY = pd.Timedelta(1, unit='D')


def _overrides_transform(builder):
    return type(builder).transform is not HistoryFeatures.transform


class FeatureUnion(HistoryFeatures):
    """Несколько построителей вместе: признаки всех (при совпадении имён — последнего)."""

    def __init__(self, *builders):
        if not builders:
            raise ValueError('At least one builder is required')
        self.builders = list(builders)

    def fit(self, train_log):
        return FeatureUnion(*[b.fit(train_log) for b in self.builders])

    def at_entry(self, X, state, t, history):
        for b in self.builders:
            if not _overrides_transform(b):
                X = b.at_entry(X, state, t, history)
        return X

    def transform_intervals(self, log, events, intervals):
        # Векторно, только если векторны все построители (иначе — по одному интервалу).
        parts = []
        for b in self.builders:
            part = b.transform_intervals(log, events, intervals)
            if part is None:
                return None
            parts.append(part)
        out = parts[0]
        for part in parts[1:]:
            out = out.drop(columns=[c for c in part.columns if c in out.columns]).join(part)
        return out

    def transform_current(self, log, current, moment):
        parts = []
        for b in self.builders:
            part = b.transform_current(log, current, moment)
            if part is None:
                return None
            parts.append(part)
        out = parts[0]
        for part in parts[1:]:
            out = out.drop(columns=[c for c in part.columns if c in out.columns]).join(part)
        return out

    def transform(self, log, case_id, as_of):
        out = HistoryFeatures.transform(self, log, case_id, as_of)
        for b in self.builders:
            if _overrides_transform(b):
                extra = b.transform(log, case_id, as_of)['X']
                out['X'] = dict(out['X'], **extra)
        return out


class StateCountFeatures(HistoryFeatures):
    """``visits_<состояние>`` — сколько раз объект входил в каждое состояние к этому входу (включая его).
    ``states`` — список; по умолчанию все состояния обучающего журнала (фиксируются в ``fit``)."""

    def __init__(self, states=None, prefix='visits_'):
        self.states = None if states is None else list(states)
        self.prefix = prefix

    def fit(self, train_log):
        out = deepcopy(self)
        if out.states is None:
            out.states = sorted(train_log.events.activity.unique(), key=str)
        return out

    def at_entry(self, X, state, t, history):
        counts = pd.Series([r['activity'] for r in history]).value_counts() if history else pd.Series(dtype=int)
        states = self.states if self.states is not None else sorted(counts.index, key=str)
        return dict(X, **{f'{self.prefix}{s}': int(counts.get(s, 0)) for s in states})


class TransitionCountFeatures(HistoryFeatures):
    """``n_events`` (событий к этому входу), ``n_distinct_states``, ``n_returns`` (входы в уже
    посещённые состояния — циклы), ``n_self_loops`` (подряд одно и то же состояние)."""

    def at_entry(self, X, state, t, history):
        acts = [r['activity'] for r in history]
        seen, returns = set(), 0
        for a in acts:
            returns += a in seen
            seen.add(a)
        loops = sum(a == b for a, b in zip(acts, acts[1:]))
        return dict(X, n_events=len(acts), n_distinct_states=len(seen), n_returns=returns, n_self_loops=loops)


class InterEventFeatures(HistoryFeatures):
    """Промежутки между событиями до этого входа: ``gap_last_days`` (от предыдущего события),
    ``gap_mean_days``, ``gap_std_days`` (NaN, если промежутков нет)."""

    def at_entry(self, X, state, t, history):
        times = pd.to_datetime([r['timestamp'] for r in history], utc=True)
        gaps = np.diff(times.asi8) / DAY.value if len(times) > 1 else np.array([])
        return dict(X, gap_last_days=float(gaps[-1]) if len(gaps) else np.nan,
                    gap_mean_days=float(gaps.mean()) if len(gaps) else np.nan,
                    gap_std_days=float(gaps.std()) if len(gaps) > 1 else np.nan)


class RFMFeatures(HistoryFeatures):
    """RFM на входе: ``rfm_recency_days`` (дни от предыдущего события), ``rfm_frequency`` (событий за
    последние ``window_days`` дней, включая текущее), ``rfm_monetary`` (сумма замера ``value`` за то же
    окно, например сумма покупки; без ``value`` — не считается)."""

    def __init__(self, window_days=30., value=None, prefix='rfm_'):
        self.window_days, self.value, self.prefix = float(window_days), value, prefix

    def at_entry(self, X, state, t, history):
        times = pd.to_datetime([r['timestamp'] for r in history], utc=True)
        t = timestamp(t)
        before = times[times < t]
        recency = float((t - before.max()) / DAY) if len(before) else np.nan
        frequency = int(((times > t - self.window_days * DAY) & (times <= t)).sum())
        return dict(X, **{f'{self.prefix}recency_days': recency, f'{self.prefix}frequency': frequency})

    def transform(self, log, case_id, as_of):
        out = HistoryFeatures.transform(self, log, case_id, as_of)
        if self.value is not None:
            t = out['entered_at']
            m = log.measurements
            m = m.loc[(m.case_id == case_id) & (m.feature == self.value)
                      & (m.timestamp > t - self.window_days * DAY) & (m.timestamp <= t)]
            out['X'][f'{self.prefix}monetary'] = float(pd.to_numeric(m.value, errors='coerce').sum())
        return out


def window_sums(measurements, feature, cases, times, window_days):
    """Сумма замера ``feature`` за ``(t − window, t]`` для пар (объект, момент) — векторно по объектам."""
    m = measurements.loc[measurements.feature == feature, ['case_id', 'timestamp', 'value']]
    m = m.assign(value=pd.to_numeric(m.value, errors='coerce').fillna(0.)).sort_values('timestamp', kind='stable')
    groups = {c: (g.timestamp.to_numpy(), np.r_[0., np.cumsum(g.value.to_numpy(float))]) for c, g in m.groupby('case_id')}
    times = pd.to_datetime(pd.Series(times), utc=True).to_numpy()
    width = np.timedelta64(int(window_days * 86400e9), 'ns')
    out = np.zeros(len(times))
    for i, (c, t) in enumerate(zip(cases, times)):
        if c in groups:
            ts, cs = groups[c]
            hi = np.searchsorted(ts, t, side='right')
            lo = np.searchsorted(ts, t - width, side='right')
            out[i] = cs[hi] - cs[lo]
    return out


def _rfm_monetary(self, X, log, cases, times):
    if self.value is not None:
        X[f'{self.prefix}monetary'] = window_sums(log.measurements, self.value, cases, times, self.window_days)
    return X


def _rfm_intervals(self, log, events, intervals):
    from .features import interval_events
    X = self._intervals_generic(log, events, intervals)
    rows = interval_events(events, intervals)
    return _rfm_monetary(self, X, log, rows.case_id.to_numpy(), rows.timestamp)


def _rfm_current(self, log, current, moment):
    X = self._current_generic(log, current, moment)
    return _rfm_monetary(self, X, log, current.case_id.to_numpy(), current.entered)


RFMFeatures.transform_intervals = _rfm_intervals
RFMFeatures.transform_current = _rfm_current
