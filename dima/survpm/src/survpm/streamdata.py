"""Признаки объектов к моменту «сейчас»: базовый класс :class:`StreamData`.

``StreamData().at(log)`` превращает журнал в таблицу X — одна строка на объект::

    case_id  state      elapsed  time                 Age  CRP  history_visits ...
    c42      Admission  1.0      2025-03-10 00:00     70   120  1

* ``state`` — последнее состояние объекта не позже его ``end`` (момент «сейчас»,
  ``log.observation.end``; его ставит :meth:`EventLog.cut`);
* ``elapsed`` — сколько дней объект уже находится в этом состоянии;
* ``time`` — момент «сейчас»;
* остальные колонки — признаки.

Та же таблица — вход ``model.predict``, ``Selector`` и ``Forecaster``; генератор вызывает
``at`` на каждом шаге. Своя динамика признаков — подкласс с методом :meth:`StreamData.at`.
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from .models.features import DefaultHistoryFeatures, timestamp

DAY = pd.Timedelta(1, unit='D')
RESERVED = ("case_id", "state", "elapsed", "time")


def observed_history(log, case_id, t):
    """Журнал одного объекта, обрезанный на ``t``: признаки не видят будущего."""
    from .eventlog import EventLog
    cutoff = timestamp(t)
    events = log.events.loc[(log.events.case_id == case_id) & (log.events.timestamp <= cutoff)].copy()
    measures = log.measurements.loc[(log.measurements.case_id == case_id) & (log.measurements.timestamp <= cutoff)].copy()
    return EventLog(events, log.cases.reindex([case_id]).copy(), measures, pd.Series({case_id: cutoff}))


def frame(X):
    """X как таблица: словарь — одна строка; ``elapsed`` по умолчанию 0."""
    X = pd.DataFrame([X]) if isinstance(X, dict) else X.copy()
    if "state" not in X:
        raise ValueError("X needs a state column")
    if "case_id" not in X:
        X.insert(0, "case_id", range(len(X)))
    if "elapsed" not in X:
        X["elapsed"] = 0.
    return X.reset_index(drop=True)


def features_of(row):
    """Признаки строки X без служебных колонок (словарь)."""
    return {k: v for k, v in dict(row).items() if k not in RESERVED}


class StreamData(ABC):
    """Признаки к моменту «сейчас». Обязательный метод — :meth:`at`.

    ``derived`` — колонки, которые считаются по истории и не пишутся генератором в журнал
    как замеры (например, число посещений состояния). ``hidden`` — истина (скрытое состояние,
    профиль): модель шага видит её в X, генератор пишет её в ``SimulationResult.truth``, но не в
    журнал. Прежние значения истины объекта доступны в ``log.truth`` (таблица ``case_id, timestamp,
    name, value``), если ``at`` вызывает генератор.
    """
    derived = ()
    hidden = ()

    @abstractmethod
    def at(self, log, **kw):
        """Таблица X: ``case_id, state, elapsed, time`` и признаки, одна строка на объект."""


class DefaultStreamData(StreamData):
    """Признаки по умолчанию.

    Последнее состояние, ``elapsed``, статические признаки, последние замеры не позже входа в
    текущее состояние (признаки фиксируются на входе, поздние замеры не меняют идущее ожидание)
    и признаки истории ``history_visits`` (сколько раз объект был в текущем состоянии, считая
    текущий вход) и ``history_elapsed_days`` (дни от первого события до входа).

    ``history_features`` — свой построитель признаков истории (протокол
    :class:`~survpm.models.HistoryFeatures`); по умолчанию — обученный построитель модели или
    :class:`~survpm.DefaultHistoryFeatures`.

    ``at`` — на какой момент брать замеры: ``"entry"`` (по умолчанию, вход в текущее состояние)
    или ``"now"`` (последние замеры не позже «сейчас»; так обучена модель с
    ``fit(..., time_varying=True)``, и прогноз/генерация выбирают это сами).

    ``features`` — какие признаки журнала считать (имена колонок X, например признаки модели);
    ``None`` — все. Генератор и прогноз передают признаки модели: на журнале с десятками замеров
    это в разы быстрее.
    """
    derived = ("history_visits", "history_elapsed_days")

    def __init__(self, history_features=None, at="entry", features=None):
        if at not in ("entry", "now"):
            raise ValueError('at: "entry" or "now"')
        self.history_features = history_features
        self.at_moment = at
        self.features = None if features is None else list(features)

    def _log_features(self, log):
        """Имена признаков журнала для ``values_at``: из колонок X вида ``f``, ``f_age``, ``f_n``."""
        wanted = getattr(self, "features", None)
        if wanted is None:
            return None
        names = set(log.static) | set(log.dynamic)
        out = set()
        for column in wanted:
            if column in names:
                out.add(column)
            else:
                stem = column.rsplit("_", 1)[0]
                if stem in names and column.endswith(("_age", "_n")):
                    out.add(stem)
        return out

    def at(self, log, **kw):
        current = self.current(log)
        builder = self.history_features
        if builder is None or type(builder) is DefaultHistoryFeatures:
            from .features import values_at
            moment = current.time if getattr(self, "at_moment", "entry") == "now" else current.entered
            X = values_at(current[["case_id"]].assign(time=moment), log, self._log_features(log))
            X["history_visits"] = current.visits.to_numpy()
            X["history_elapsed_days"] = current.since_start.to_numpy()
        else:
            moment = current.time if getattr(self, "at_moment", "entry") == "now" else current.entered
            fast = getattr(builder, "transform_current", None)
            X = fast(log, current, moment) if fast is not None else None
            if X is None:                       # свой transform: по одному объекту
                rows = [builder.transform(observed_history(log, c, t), c, t)["X"]
                        for c, t in zip(current.case_id, current.time)]
                X = pd.DataFrame(rows, index=current.index)
            if getattr(self, "at_moment", "entry") == "now":
                # Замеры журнала берутся на «сейчас» при любом построителе истории: построитель
                # отвечает за свои признаки, момент замеров задаёт StreamData.
                from .features import values_at
                measured = values_at(current[["case_id"]].assign(time=current.time), log, self._log_features(log))
                measured.index = X.index
                X = X.drop(columns=[c for c in measured.columns if c in X]).join(measured)
        X = pd.concat([current[list(RESERVED)], X.drop(columns=[c for c in RESERVED if c in X])], axis=1)
        return X.reset_index(drop=True)

    @staticmethod
    def current(log):
        """``case_id, state, elapsed, time, entered, visits, since_start`` по объектам журнала."""
        now = log.now
        events = log.events
        empty = pd.DataFrame(columns=["case_id", *RESERVED[1:], "entered", "visits", "since_start"])
        if events.empty:
            return empty
        # Векторно (вызывается на каждом шаге генерации): коды объектов в порядке первого появления,
        # затем устойчивая сортировка по (объект, время) — последнее событие объекта = текущее состояние.
        codes, uniques = pd.factorize(events.case_id, sort=False)
        keep = (events.timestamp <= events.case_id.map(now)).to_numpy()
        if not keep.any():
            return empty
        stamps = events.timestamp.array
        order = np.lexsort((np.asarray(stamps.asi8 if hasattr(stamps, "asi8") else stamps)[keep], codes[keep]))
        rows = np.flatnonzero(keep)[order]
        group = codes[rows]
        tail = np.r_[group[1:] != group[:-1], True]
        head = np.r_[True, group[:-1] != group[1:]]
        activity = events.activity.to_numpy()[rows]
        last_rows = rows[tail]
        segment = np.cumsum(head) - 1
        current = activity[tail][segment]
        visits = np.bincount(segment, weights=(activity == current)).astype(int)
        ids = list(uniques[group[tail]])
        entered = events.timestamp.iloc[last_rows].reset_index(drop=True)
        first = events.timestamp.iloc[rows[head]].reset_index(drop=True)
        time = now.reindex(ids).reset_index(drop=True)
        return pd.DataFrame(dict(case_id=ids, state=events.activity.to_numpy()[last_rows],
                                 elapsed=((time - entered) / DAY).to_numpy(float),
                                 time=time.to_numpy(), entered=entered.to_numpy(),
                                 visits=visits,
                                 since_start=((entered - first) / DAY).to_numpy(float)))
