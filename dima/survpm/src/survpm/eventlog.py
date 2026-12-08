"""Журнал событий :class:`EventLog`: события, статические признаки, замеры и конец наблюдения.

Данные в покое: подготовка трасс (:meth:`EventLog.prepare`), интервалы состояний,
выборка и разбиение по целым объектам. Признаки на моменты времени — в :mod:`survpm.features`.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .log import COLUMNS, prepare as prepare_events, intervals as event_intervals

MEASUREMENT_COLUMNS = ["case_id", "timestamp", "feature", "value"]


def _as_list(value):
    return None if value is None else ([value] if isinstance(value, str) else list(value))


def process_bounds(log=None, starts=None, terminals=None):
    """``(starts, terminals)``: явно заданные или из ``log.rules`` после :meth:`EventLog.prepare`.

    Принимает и ``start``/``terminal``, и ``starts``/``terminals`` в правилах.
    """
    rules = (getattr(log, "rules", None) or {})
    starts = _as_list(starts if starts is not None else rules.get("starts", rules.get("start")))
    terminals = _as_list(terminals if terminals is not None else rules.get("terminals", rules.get("terminal")))
    if not starts or not terminals:
        raise ValueError("Set starts/terminals or pass a log after log.prepare(rules)")
    return starts, terminals


@dataclass
class EventLog:
    """Журнал с признаками: ``events``, ``cases`` и ``measurements`` (см. описание модуля).

    ``last_seen`` — последний момент, когда трасса наблюдалась (Series по ``case_id``), с учётом
    прозрачных замеров; объединяется с максимумом времени из ``events`` и ``measurements``.
    Для цензурированных трасс совпадает с ``observation.end``: трасса, у которой после
    последнего шага были анализы, цензурируется не раньше последнего анализа.
    """
    events: pd.DataFrame
    cases: pd.DataFrame
    measurements: pd.DataFrame
    last_seen: pd.Series = None
    observation: pd.DataFrame = None
    rules: dict = None

    def __post_init__(self):
        parts = [t[["case_id", "timestamp"]] for t in (self.events, self.measurements) if len(t)]
        times = pd.concat(parts) if parts else self.events[["case_id", "timestamp"]]
        seen = times.groupby("case_id")["timestamp"].max()
        self.last_seen = (seen if self.last_seen is None
                          else pd.concat([self.last_seen, seen]).groupby(level=0).max())
        if self.observation is None:
            self.observation = self.last_seen.rename("end").rename_axis("case_id").reset_index()
            self.observation = self.observation.assign(event=0, reason="lost")
        else:
            self.observation = self.observation[["case_id", "end", "event", "reason"]].copy()
            ends = self.observation.set_index("case_id")["end"]
            self.last_seen = pd.concat([self.last_seen, ends]).groupby(level=0).max()
            censored = self.observation["event"] == 0
            self.observation.loc[censored, "end"] = self.observation.loc[censored, "case_id"].map(self.last_seen)

    @classmethod
    def from_frame(cls, data, mapping, **parse_options):
        """Parse a wide frame; mapping maps canonical names to source columns."""
        from .features import from_frame
        return from_frame(data, **{name: mapping[name] for name in COLUMNS}, **parse_options)

    def prepare(self, rules):
        """Return prepared traces, retaining observation ends and censoring reasons.

        Completed observation metadata requires an observed configured terminal event.
        """
        rules = dict(rules)
        start = rules.get("starts", rules.get("start"))
        terminal = rules.get("terminals", rules.get("terminal"))
        if start is None or terminal is None:
            raise ValueError("prepare requires start/starts and terminal/terminals")
        observation = self.observation.set_index("case_id")
        events, outcomes = prepare_events(self.events, start, terminal,
                                          observation_end=observation["end"],
                                          reason=observation["reason"],
                                          repeats=rules.get("repeats", "simultaneous"))
        for _, row in outcomes.iterrows():
            if (not row["event"] and row["case_id"] in observation.index
                    and observation.loc[row["case_id"], "event"]):
                raise ValueError(f"Case {row['case_id']!r}: completed observation requires a terminal event")
        ids = outcomes["case_id"]
        obs = outcomes[["case_id", "end", "event", "reason"]]
        return EventLog(events, self.cases.loc[self.cases.index.isin(ids)].copy(),
                        self.measurements.loc[self.measurements.case_id.isin(ids)].copy(),
                        self.last_seen.loc[self.last_seen.index.isin(ids)].copy(), obs, rules)

    def check(self, rules=None):
        """Проверка журнала перед обучением: таблица ``issue, n, share, examples, hint``.

        ``rules`` — правила ``prepare`` (по умолчанию ``self.rules``); без них проверяются только
        сами таблицы. Пустая таблица — проблем не найдено. Журнал не меняется.
        """
        rules = rules if rules is not None else self.rules
        ev = self.events
        cases = ev.case_id.drop_duplicates()
        n_cases = max(len(cases), 1)
        rows = []

        def add(issue, ids, hint, n=None):
            ids = pd.Series(ids).drop_duplicates()
            count = len(ids) if n is None else n
            if count:
                rows.append(dict(issue=issue, n=int(count), share=len(ids) / n_cases,
                                 examples=", ".join(map(str, ids.head(3))), hint=hint))

        add("missing_timestamp", ev.loc[ev.timestamp.isna(), "case_id"], "events without timestamp: drop or fill them")
        add("missing_activity", ev.loc[ev.activity.isna(), "case_id"], "events without activity")
        dup = ev.duplicated(["case_id", "activity", "timestamp"], keep="first")
        add("duplicate_event", ev.loc[dup, "case_id"], "same (case, activity, timestamp): merged into one visit with repeats=\"simultaneous\"",
            n=int(dup.sum()))
        if rules:
            start = rules.get("starts", rules.get("start"))
            terminal = rules.get("terminals", rules.get("terminal"))
            start = [start] if isinstance(start, str) else list(start or [])
            terminal = [terminal] if isinstance(terminal, str) else list(terminal or [])
            has_start = ev.loc[ev.activity.isin(start), "case_id"].unique()
            add("no_start", cases[~cases.isin(has_start)], f"no event from starts={start}: trace will be dropped")
            ordered = ev.dropna(subset=["timestamp"]).sort_values(["case_id", "timestamp"], kind="stable")
            hit = ordered.activity.isin(terminal).groupby(ordered.case_id).cumsum()
            after = ordered.loc[(hit > 0) & ~(ordered.activity.isin(terminal) & (hit == 1))]
            add("after_terminal", after.case_id, "events after a terminal: will be cut off", n=len(after))
            obs = self.observation.set_index("case_id")
            reached = set(ordered.loc[ordered.activity.isin(terminal), "case_id"])
            done_no_terminal = obs.index[(obs.event == 1) & ~obs.index.isin(reached)]
            add("completed_without_terminal", done_no_terminal,
                "observation has event=1 but no terminal: prepare will fail")
            try:
                iv = self.prepare(rules).intervals()
            except ValueError:
                iv = None
            if iv is not None and len(iv):
                minimum = rules.get("min_duration", 1 / 1440)
                tiny = iv.loc[iv.observed & (iv.duration <= minimum)]
                add("zero_duration", tiny.case_id, f"transitions at the same moment: duration replaced by {minimum:.4g} days",
                    n=len(tiny))
                censored = iv.loc[~iv.observed]
                short = censored.loc[censored.duration <= 1 / 24]
                if len(censored):
                    rows_before = len(rows)
                    add("censoring_at_last_event", short.case_id,
                        "censored almost at the last event (< 1 h): no end of observation; "
                        "set observation.end (export date), otherwise censoring barely affects estimates")
                    if len(rows) > rows_before:
                        rows[-1]["share"] = len(short) / len(censored)
        return pd.DataFrame(rows, columns=["issue", "n", "share", "examples", "hint"])

    def intervals(self):
        """Intervals with the prepared rules and explicit observation end."""
        if self.rules is None:
            raise ValueError("Call prepare(rules) before intervals()")
        if self.events.empty:
            return pd.DataFrame(columns=["case_id", "src", "dst", "duration", "observed", "reason", "enter"])
        outcomes = self.observation.copy()
        outcomes["entry"] = outcomes.case_id.map(self.events.groupby("case_id").timestamp.min())
        return event_intervals(self.events, outcomes, min_duration=self.rules.get("min_duration", 1 / 1440))

    def features_at(self, case_id, t, cutoff=None):
        """Last known features at min(t, cutoff); future observations are excluded."""
        time = pd.to_datetime(t, utc=True)
        if cutoff is not None:
            time = min(time, pd.to_datetime(cutoff, utc=True))
        points = pd.DataFrame({"case_id": [case_id], "time": [time]})
        from .features import values_at
        return values_at(points, self).iloc[0].to_dict()

    @property
    def case_ids(self):
        """Идентификаторы объектов в порядке первого появления в ``events``."""
        return self.events.case_id.drop_duplicates().tolist()

    def select(self, case_ids):
        """Журнал только из объектов ``case_ids``: все таблицы, конец наблюдения и правила."""
        ids = set(case_ids)
        return EventLog(self.events.loc[self.events.case_id.isin(ids)].copy(),
                        self.cases.loc[self.cases.index.isin(ids)].copy(),
                        self.measurements.loc[self.measurements.case_id.isin(ids)].copy(),
                        self.last_seen.loc[self.last_seen.index.isin(ids)].copy(),
                        self.observation.loc[self.observation.case_id.isin(ids)].copy(),
                        None if self.rules is None else dict(self.rules))

    def split(self, method="by_case", **options):
        """Разбиение по целым объектам на ``(train, test)``; таблицы и правила сохраняются.

        ``by_case``: доля ``ratio`` (по умолчанию .8) в train. Без ``seed`` — первые объекты
        по порядку журнала; с ``seed`` — случайно, с одинаковой долей цензурированных
        объектов в train и test. ``temporal`` требует ``cutoff``: train — объекты, наблюдение
        которых закончилось до cutoff, test — начавшиеся после; пересекающие cutoff
        исключаются, наблюдения не обрезаются.
        """
        ids = self.case_ids
        if method == "by_case":
            ratio = options.get("ratio", .8)
            if not 0 <= ratio <= 1:
                raise ValueError("ratio must be between 0 and 1")
            seed = options.get("seed")
            if seed is None:
                boundary = int(len(ids) * ratio)
                groups = (ids[:boundary], ids[boundary:])
            else:
                rng = np.random.default_rng(seed)
                train = []
                for _, group in self._strata(ids):
                    group = rng.permutation(group)
                    train.extend(group[:int(round(len(group) * ratio))])
                chosen = set(train)
                groups = ([i for i in ids if i in chosen], [i for i in ids if i not in chosen])
        elif method == "temporal":
            if "cutoff" not in options:
                raise ValueError("temporal split requires explicit cutoff")
            cutoff = pd.Timestamp(options["cutoff"])
            entry = self.events.groupby("case_id").timestamp.min()
            groups = (self.observation.loc[self.observation.end <= cutoff, "case_id"],
                      entry.index[entry > cutoff])
        else:
            raise ValueError(f"Unknown split method: {method}")
        return tuple(self.select(group) for group in groups)

    def folds(self, k=5, seed=2026):
        """``k`` пар ``(train, test)`` по целым объектам; доля цензурированных объектов в фолдах одинакова."""
        if k < 2:
            raise ValueError("k must be at least 2")
        rng = np.random.default_rng(seed)
        fold_of = {}
        offset = 0
        for _, group in self._strata(self.case_ids):
            for position, case in enumerate(rng.permutation(group)):
                fold_of[case] = (position + offset) % k
            offset += len(group)
        ids = self.case_ids
        return [(self.select([i for i in ids if fold_of[i] != f]), self.select([i for i in ids if fold_of[i] == f]))
                for f in range(k)]

    def _strata(self, ids):
        event = self.observation.set_index("case_id")["event"].reindex(ids).fillna(0).astype(int)
        return [(value, np.array([i for i in ids if event[i] == value], dtype=object))
                for value in sorted(event.unique())]

    def to_frame(self):
        """Independent copies of the four canonical tables."""
        return {name: getattr(self, name).copy() for name in
                ("events", "cases", "measurements", "observation")}

    @property
    def static(self):
        """Имена статических признаков."""
        return list(self.cases.columns)

    @property
    def dynamic(self):
        """Имена признаков, меняющихся во времени."""
        return sorted(self.measurements["feature"].unique())

    def add_measurements(self, table):
        """Добавить замеры (``case_id, timestamp, feature, value``), например посчитанные отдельно."""
        measurements = pd.concat([self.measurements, table[MEASUREMENT_COLUMNS]], ignore_index=True)
        times = pd.concat([self.last_seen, measurements.groupby("case_id").timestamp.max()])
        last_seen = times.groupby(level=0).max()
        measurements = measurements.sort_values(["case_id", "timestamp"], kind="stable").reset_index(drop=True)
        return EventLog(self.events, self.cases, measurements, last_seen,
                        self.observation, None if self.rules is None else dict(self.rules))

    # --- момент «сейчас», старт генерации, цензура, трассы -----------------------------------
    @property
    def now(self):
        """Момент «сейчас» каждого объекта: ``observation.end`` (Series по ``case_id``)."""
        return self.observation.set_index("case_id")["end"]

    def cut(self, t):
        """Журнал, каким он был на момент ``t``: события и замеры не позже ``t``, ``end = t``.

        ``t`` — дата или Series ``case_id → дата`` (свой момент у каждого объекта). Объекты,
        начавшиеся после ``t``, исключаются; у объектов, наблюдение которых закончилось раньше
        ``t``, таблица наблюдения не меняется. У обрезанных ``event = 0``, ``reason = "cut"``.
        Нужен для проверки на истории; живой журнал уже обрезан на «сейчас».
        """
        ids = pd.Index(self.case_ids)
        if isinstance(t, pd.Series):
            cutoff = pd.to_datetime(t, utc=True).reindex(ids)
            if cutoff.isna().any():
                raise ValueError("cut: a date is required for every case in the log")
        else:
            cutoff = pd.Series(pd.to_datetime(t, utc=True), index=ids)
        cutoff.index.name = "case_id"
        events = self.events.loc[self.events.timestamp <= self.events.case_id.map(cutoff)].copy()
        kept = set(events.case_id)
        measurements = self.measurements.loc[self.measurements.case_id.isin(kept)]
        measurements = measurements.loc[measurements.timestamp <= measurements.case_id.map(cutoff)].copy()
        observation = self.observation.loc[self.observation.case_id.isin(kept)].copy()
        limit = observation.case_id.map(cutoff)
        later = observation.end > limit
        observation.loc[later, "end"] = limit[later]
        observation.loc[later, "event"] = 0
        observation.loc[later, "reason"] = "cut"
        last_seen = self.last_seen.loc[self.last_seen.index.isin(kept)]
        last_seen = pd.concat([last_seen, cutoff.loc[list(kept)]], axis=1).min(axis=1)
        return EventLog(events, self.cases.loc[self.cases.index.isin(kept)].copy(), measurements,
                        last_seen, observation, None if self.rules is None else dict(self.rules))

    @classmethod
    def start(cls, n, state, t="2025-01-01", X=None, prefix="case-", rules=None):
        """``n`` новых объектов в состоянии ``state`` в момент ``t``: вход для генерации.

        ``X`` — статические признаки (словарь, общий для всех объектов) в таблице ``cases``.
        """
        t = pd.Timestamp(t)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        ids = [f"{prefix}{i}" for i in range(n)]
        events = pd.DataFrame(dict(case_id=ids, activity=state, timestamp=t),
                              columns=["case_id", "activity", "timestamp"])
        cases = pd.DataFrame({k: [v]*n for k, v in dict(X or {}).items()}, index=pd.Index(ids, name="case_id"))
        observation = pd.DataFrame(dict(case_id=ids, end=t, event=0, reason="start"),
                                   columns=["case_id", "end", "event", "reason"])
        return cls(events, cases, pd.DataFrame(columns=MEASUREMENT_COLUMNS), None, observation, rules)

    def starts(self, prefix=""):
        """Те же объекты с начала: только первое событие каждого объекта, ``end`` — его момент.

        Вход для генерации «как в журнале» (те же состояния и моменты старта, те же
        статические признаки); ``prefix`` добавляется к ``case_id``.
        """
        first = self.events.sort_values("timestamp", kind="stable").groupby("case_id", sort=False).head(1)
        first = first.set_index("case_id").loc[[c for c in self.case_ids]].reset_index()
        ids = [f"{prefix}{c}" for c in first.case_id]
        events = pd.DataFrame(dict(case_id=ids, activity=first.activity.to_numpy(), timestamp=first.timestamp.to_numpy()))
        cases = self.cases.reindex(first.case_id)
        cases.index = pd.Index(ids, name="case_id")
        observation = pd.DataFrame(dict(case_id=ids, end=first.timestamp.to_numpy(), event=0, reason="start"))
        return EventLog(events, cases, pd.DataFrame(columns=MEASUREMENT_COLUMNS), None, observation,
                        None if self.rules is None else dict(self.rules))

    def censor(self, rule, seed=None):
        """Цензура поверх готового журнала: ``rule`` — :class:`~survpm.censoring.Censoring`
        (например ``StudyEnd(days=90) + RandomLoss(mean_days=60)``). Причина — ``reason`` правила."""
        return rule.apply(self, seed)

    def traces(self):
        """``[(состояния, дни от старта), ...]`` по объектам в порядке журнала."""
        result = []
        for _, group in self.events.sort_values("timestamp", kind="stable").groupby("case_id", sort=False):
            days = ((group.timestamp - group.timestamp.iloc[0]) / pd.Timedelta(days=1)).tolist()
            result.append((group.activity.tolist(), days))
        order = {c: i for i, c in enumerate(self.case_ids)}
        ids = self.events.sort_values("timestamp", kind="stable").case_id.drop_duplicates().tolist()
        return [result[i] for i in sorted(range(len(ids)), key=lambda i: order[ids[i]])]
