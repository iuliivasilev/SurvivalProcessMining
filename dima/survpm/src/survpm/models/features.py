"""Feature contracts and the default history builder, independent of execution."""
from copy import deepcopy

import pandas as pd

from ..features import values_at

DAY = pd.Timedelta(1, unit='D')


def _defined(cls, name):
    """Функция ``name`` из ближайшего класса MRO, где она определена."""
    for c in cls.__mro__:
        if name in vars(c):
            return vars(c)[name]
    return None


def _records(frame):
    """Строки таблицы словарями (у таблицы без колонок — пустые словари, а не пустой список)."""
    return frame.to_dict('records') if frame.shape[1] else [{} for _ in range(len(frame))]


def interval_events(events, intervals):
    """Событие входа каждого интервала (интервал k трассы — k-е событие ``events``): ``case_id,
    activity, timestamp, _pos``, индекс как у ``intervals``."""
    ev = events[['case_id', 'activity', 'timestamp']].reset_index(drop=True)
    ev['_pos'] = ev.groupby('case_id', sort=False).cumcount()
    pos = intervals.groupby('case_id', sort=False).cumcount().to_numpy()
    keys = pd.DataFrame({'case_id': intervals.case_id.to_numpy(), '_pos': pos})
    rows = keys.merge(ev, on=['case_id', '_pos'], how='left', validate='many_to_one')
    if rows.timestamp.isna().any():
        raise ValueError('Intervals do not match the log events')
    rows.index = intervals.index
    return rows


def histories(events):
    """``{case_id: [события по порядку]}``, событие — словарь ``case_id, activity, timestamp``."""
    ev = events[['case_id', 'activity', 'timestamp']]
    out = {}
    for rec in ev.to_dict('records'):
        out.setdefault(rec['case_id'], []).append(rec)
    return out


def timestamp(t):
    t = pd.Timestamp(t)
    return t.tz_localize('UTC') if t.tzinfo is None else t.tz_convert('UTC')


class HistoryFeatures:
    """Построитель признаков истории — базовый класс (интерфейс). Своё — подкласс; обычно достаточно
    переопределить :meth:`at_entry`.

    Контракт:

    * :meth:`fit` ``(train_log) → обученный построитель`` — только по обучающему журналу; возвращает
      новый объект и не меняет ``self`` (модель и кросс-валидация всё равно работают с копией);
    * :meth:`transform` ``(log, case_id, as_of) → dict`` с ключом ``"X"`` — словарь признаков объекта на
      момент входа в его состояние, действующее в ``as_of``. ``log`` уже обрезан на ``as_of``
      (будущих событий и замеров в нём нет). По умолчанию: последние замеры не позже входа +
      статические признаки, затем :meth:`at_entry`;
    * :meth:`at_entry` ``(X, state, t, history) → dict`` — добавить свои признаки к ``X``: ``state`` —
      состояние, ``t`` — момент входа (UTC), ``history`` — события объекта до ``t`` включительно
      (список словарей ``activity, timestamp``, по времени). По умолчанию ничего не добавляет;
    * необязательный векторный :meth:`transform_intervals` ``(log, events, intervals) → DataFrame | None``
      для быстрого обучения (``None`` — считать по одному интервалу через ``transform``).

    Время — дни; пропуск замера — NaN (кодировщик модели заменит медианой и индикатором пропуска).
    Проверка: :func:`survpm.testing.check_history_features`. Стандартная реализация —
    :class:`DefaultHistoryFeatures` (``history_visits``, ``history_elapsed_days``).
    """

    def fit(self, train_log):
        return deepcopy(self)

    def at_entry(self, X, state, t, history):
        return dict(X)

    def _vectorizable(self):
        """Свой ``transform`` не переопределён: признаки — замеры на входе + ``at_entry``, их можно
        считать одним проходом (без журнала-префикса на каждый интервал)."""
        return _defined(type(self), 'transform') is HistoryFeatures.transform

    def transform_intervals(self, log, events, intervals):
        """Признаки на входе для всех интервалов обучения одним проходом: замеры и статические признаки
        на момент входа (одним ``values_at``), затем ``at_entry`` по каждому интервалу с историей объекта
        до входа включительно. Те же значения, что ``transform``; ``None``, если подкласс переопределил
        ``transform`` (тогда — по одному интервалу)."""
        return self._intervals_generic(log, events, intervals) if self._vectorizable() else None

    def _intervals_generic(self, log, events, intervals):
        rows = interval_events(events, intervals)
        X0 = values_at(intervals.rename(columns={'enter': 'time'}), log)
        hist = histories(events)
        out = [self.at_entry(x, a, t, hist[c][:p + 1]) for x, c, a, t, p in
               zip(_records(X0), rows.case_id, rows.activity, rows.timestamp, rows._pos)]
        return pd.DataFrame(out, index=intervals.index)

    def transform_current(self, log, current, moment):
        """Признаки объектов на «сейчас» одним проходом (для :class:`~survpm.streamdata.DefaultStreamData`):
        ``current`` — таблица ``DefaultStreamData.current(log)``, ``moment`` — моменты замеров (вход или
        «сейчас»). ``None``, если подкласс переопределил ``transform``."""
        return self._current_generic(log, current, moment) if self._vectorizable() else None

    def _current_generic(self, log, current, moment):
        X0 = values_at(current[['case_id']].assign(time=moment.to_numpy()), log)
        now = log.now
        ev = log.events.loc[log.events.timestamp <= log.events.case_id.map(now)]
        hist = histories(ev.sort_values('timestamp', kind='stable'))
        out = [self.at_entry(x, st, t, hist.get(c, [])) for x, c, st, t in
               zip(_records(X0), current.case_id, current.state, current.entered)]
        return pd.DataFrame(out, index=current.index)

    def transform(self, log, case_id, as_of):
        cutoff = timestamp(as_of)
        events = log.events.loc[(log.events.case_id == case_id) & (log.events.timestamp <= cutoff)]
        events = events.sort_values('timestamp', kind='stable')
        if events.empty:
            raise ValueError('No case state at as_of')
        state, entered = events.iloc[-1][['activity', 'timestamp']]
        # Признаки фиксируются на входе, поздние замеры не меняют уже идущее ожидание.
        X = values_at(pd.DataFrame({'case_id': [case_id], 'time': [entered]}), log).iloc[0].to_dict()
        X = self.at_entry(X, state, entered, events.to_dict('records'))
        return dict(case_id=case_id, state=state, X=X, t=cutoff, entered_at=entered,
                    elapsed=float((cutoff-entered)/DAY), history=events.to_dict('records'))


class DefaultHistoryFeatures(HistoryFeatures):
    """Стандартные признаки истории: ``history_visits`` (сколько раз объект входил в текущее
    состояние, считая этот вход) и ``history_elapsed_days`` (дни от первого события до входа)."""

    def at_entry(self, X, state, t, history):
        result = dict(X)
        result['history_visits'] = sum(r['activity'] == state for r in history)
        result['history_elapsed_days'] = float((t-history[0]['timestamp'])/DAY)
        return result

    def transform_intervals(self, log, events, intervals):
        """Признаки на входе для всех интервалов сразу; те же значения, что ``transform``.

        Интервал k трассы соответствует k-му событию подготовленного журнала ``events``.
        Возвращает None, если подкласс переопределил ``transform`` или ``at_entry``: тогда
        :func:`survpm.process.entry_features` считает признаки по одному интервалу.
        """
        cls = type(self)
        if cls.transform is not DefaultHistoryFeatures.transform:
            return None
        if cls.at_entry is not DefaultHistoryFeatures.at_entry:     # свой at_entry — общий проход
            return HistoryFeatures.transform_intervals(self, log, events, intervals)
        ev = events[['case_id', 'activity', 'timestamp']].reset_index(drop=True)
        ev['_pos'] = ev.groupby('case_id', sort=False).cumcount()
        ev['history_visits'] = ev.groupby(['case_id', 'activity'], sort=False).cumcount() + 1
        first = ev.groupby('case_id', sort=False).timestamp.transform('min')
        ev['history_elapsed_days'] = ((ev.timestamp - first) / DAY).astype(float)
        pos = intervals.groupby('case_id', sort=False).cumcount().to_numpy()
        keys = pd.DataFrame({'case_id': intervals.case_id.to_numpy(), '_pos': pos})
        rows = keys.merge(ev, on=['case_id', '_pos'], how='left', validate='many_to_one')
        if rows.timestamp.isna().any():
            raise ValueError('Intervals do not match the log events')
        rows.index = intervals.index
        points = intervals.rename(columns={'enter': 'time'})
        X = values_at(points, log)
        return X.assign(history_visits=rows.history_visits.to_numpy(),
                        history_elapsed_days=rows.history_elapsed_days.to_numpy())
