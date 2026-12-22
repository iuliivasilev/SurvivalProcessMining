"""Признаки трасс: статические и меняющиеся во времени.

Журнал с признаками — три таблицы (:class:`EventLog`):

- ``events``: ``case_id, activity, timestamp`` — шаги процесса, по ним строится сеть;
- ``cases``: индекс ``case_id``, колонки — статические признаки (известны с начала трассы);
- ``measurements``: ``case_id, timestamp, feature, value`` — значения, которые меняются
  во времени (анализы, показания датчиков, сумма заказа…), одна строка — один замер.

Замер не обязан быть шагом процесса. Активности из ``measurement_activities`` в
:func:`read_log` «прозрачны»: их строки уходят из ``events`` и только обновляют признаки.

К интервалам признаки присоединяются на момент входа в состояние (:func:`at_entry`) или
по кускам между замерами (:func:`split`). Берётся последнее известное значение (LOCF):
замер в будущем никогда не попадает в признаки интервала.

Пример::

    log = survpm.read_log(path, "case_id", "activity", "timestamp",
                          measurement_activities=["Examination"])
    log = log.prepare({"starts": ["Registration"], "terminals": ["Discharge"]})
    X = survpm.features.at_entry(log.intervals(), log)
"""
import numpy as np
import pandas as pd

from ._compat import as_timedelta
from .log import COLUMNS, DAY
from .eventlog import EventLog, MEASUREMENT_COLUMNS  # noqa: F401  (EventLog — часть API features)

_TRUE, _FALSE = {"true", "yes", "1", "t", "y"}, {"false", "no", "0", "f", "n"}


def coerce(values):
    """Строки → числа, да/нет → 1/0, иначе строки как категории; пустые строки — пропуски."""
    values = pd.Series(values).replace("", np.nan)
    present = values.dropna()
    if present.empty:
        return values.astype(float)
    lower = present.astype(str).str.strip().str.lower()
    if lower.isin(_TRUE | _FALSE).all() and lower.isin(_TRUE - {"1"} | _FALSE - {"0"}).any():
        return values.map(lambda v: np.nan if pd.isna(v) else float(str(v).strip().lower() in _TRUE))
    numbers = pd.to_numeric(present, errors="coerce")
    if numbers.notna().all():
        return pd.to_numeric(values, errors="coerce").astype(float)
    return values.astype(object)


def _sort_measurements(table):
    return table.sort_values(["case_id", "timestamp"], kind="stable").reset_index(drop=True)


def _known_at_start(values, cases, times):
    """Для каждой трассы: есть ли непустое значение уже в момент её первого события
    (трассы без значения вовсе считаются известными: пропуск виден с начала)."""
    first = times.groupby(cases).transform("min")
    at_start = values.notna() & (times == first) & ~cases.duplicated()
    known = at_start.groupby(cases).any()
    any_value = values.notna().groupby(cases).any()
    return known | ~any_value


def classify_columns(raw, case_id="case_id", exclude=(), timestamp=None):
    """``(static, dynamic)``: колонка статическая, если в каждой трассе у неё не больше одного
    значения и (при заданном ``timestamp``) это значение известно уже в момент первого события
    трассы. Значение, которое появляется позже (анализ при выписке), — динамическое: иначе
    признак из будущего был бы виден модели на старте. Константы на весь журнал пропускаются."""
    static, dynamic = [], []
    times = raw[timestamp] if timestamp is not None else None
    for column in raw.columns:
        if column in exclude or column == timestamp:
            continue
        values = raw[column].replace("", np.nan)
        if values.nunique(dropna=True) <= 1:
            continue
        per_case = values.groupby(raw[case_id]).nunique(dropna=True)
        is_static = per_case.max() <= 1
        if is_static and times is not None:
            is_static = bool(_known_at_start(values, raw[case_id], times).all())
        (static if is_static else dynamic).append(column)
    return static, dynamic


def _parse_time(values, time_unit=None, origin="2000-01-01"):
    """Время событий: даты как есть; числа — только с ``time_unit`` (``"D"``, ``"h"``, ``"min"``,
    ``"s"``): момент = ``origin`` + число единиц. Без ``time_unit`` числа — ошибка, а не
    наносекунды от 1970 года, как сделал бы ``pd.to_datetime``."""
    values = pd.Series(values)
    if pd.api.types.is_datetime64_any_dtype(values):
        numeric, numbers = False, None
    elif pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        numeric, numbers = True, values.astype(float)
    else:
        present = values.replace("", np.nan).dropna()
        is_text_or_number = present.map(lambda v: isinstance(v, (str, int, float, np.number))).all()
        numbers = pd.to_numeric(values.replace("", np.nan), errors="coerce") if is_text_or_number else None
        numeric = bool(is_text_or_number and len(present) and numbers.notna().sum() == len(present))
    if time_unit is not None:
        if not numeric:
            raise ValueError("time_unit is set, but the timestamp column is not numeric")
        start = pd.Timestamp(origin)
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        return start + pd.to_timedelta(numbers.astype(float), unit=time_unit)
    if numeric:
        raise ValueError("Timestamps are numbers: set time_unit (\"D\", \"h\", \"min\" or \"s\") "
                         "and optionally origin, e.g. from_frame(..., time_unit=\"h\")")
    return pd.to_datetime(values, utc=True)


def from_frame(raw, case_id, activity, timestamp, static=None, dynamic=None, measurement_activities=(),
               exclude=(), time_unit=None, origin="2000-01-01"):
    """Широкая таблица событий (одна строка — событие, признаки — колонки) → :class:`EventLog`.

    ``static``, ``dynamic`` — списки колонок; ``None`` у обоих — разобрать автоматически
    (:func:`classify_columns`). Статическое значение — первое непустое в трассе.
    Динамическое — каждое непустое значение в строке события становится замером в момент
    события. ``measurement_activities`` — активности-замеры: их строки дают только замеры
    и не попадают в ``events``. ``exclude`` — колонки, которые не нужны. Числовое время —
    ``time_unit`` (``"D"``, ``"h"``, ``"min"``, ``"s"``) от момента ``origin``.

    Статическим автоматически считается только признак, известный уже в момент первого события
    трассы; явный ``static`` с более поздними значениями даёт предупреждение (утечка из будущего).
    """
    raw = raw.rename(columns={case_id: "case_id", activity: "activity", timestamp: "timestamp"})
    raw["case_id"] = raw["case_id"].astype(str)
    raw["timestamp"] = _parse_time(raw["timestamp"], time_unit, origin)
    raw = raw.sort_values(["case_id", "timestamp"], kind="stable").reset_index(drop=True)
    late = {}
    if static is None and dynamic is None:
        static, dynamic = classify_columns(raw.drop(columns=["activity"]), "case_id",
                                           exclude=set(exclude) | {"case_id"}, timestamp="timestamp")
    elif static:
        for c in static:
            if c in raw.columns:
                known = _known_at_start(raw[c].replace("", np.nan), raw["case_id"], raw["timestamp"])
                if not known.all():
                    late[c] = known.index[~known].tolist()
        if late:
            import warnings
            warnings.warn(f"Static features {list(late)} appear after the first event of some cases: their values "
                          "will be visible from the start (leak from the future). Pass them in dynamic instead.",
                          UserWarning, stacklevel=2)
    static, dynamic = list(static or []), list(dynamic or [])
    missing = set(static + dynamic) - set(raw.columns)
    if missing:
        raise KeyError(f"Missing columns {sorted(missing)}; the log has: {list(raw.columns)}")

    cases = pd.DataFrame(index=pd.Index(raw["case_id"].unique(), name="case_id"))
    for column in static:
        values = raw[column].replace("", np.nan)
        cases[column] = coerce(values.groupby(raw["case_id"], sort=False).first().reindex(cases.index))

    if late:
        cases.attrs["late_static"] = late
    # Порядок нужен только для замеров из строк одновременных событий.
    event = ~raw["activity"].isin(list(measurement_activities))
    ordered = bool(dynamic and raw.loc[event].duplicated(["case_id", "timestamp"]).any())
    if ordered:
        raw["_order"] = raw.groupby(["case_id", "timestamp"], sort=False).cumcount().where(event, -1)
    order = ["_order"] if ordered else []
    parts = []
    for column in dynamic:
        values = raw[column].replace("", np.nan)
        rows = raw.loc[values.notna(), ["case_id", "timestamp"] + order]
        parts.append(rows.assign(feature=column, value=coerce(values[values.notna()]).to_numpy()))
    measurements = (pd.concat(parts, ignore_index=True) if parts
                    else pd.DataFrame(columns=MEASUREMENT_COLUMNS))
    events = raw.loc[event, COLUMNS + order].reset_index(drop=True)
    last_seen = raw.groupby("case_id")["timestamp"].max()
    return EventLog(events, cases, _sort_measurements(measurements[MEASUREMENT_COLUMNS + order]), last_seen)


def read_log(path, case_id, activity, timestamp, static=None, dynamic=None, measurement_activities=(),
             exclude=(), sep=",", time_unit=None, origin="2000-01-01"):
    """CSV → :class:`EventLog`; аргументы как у :func:`from_frame`.

    Читает всё как строки без подстановки пропусков , типы
    признаков определяет :func:`coerce`.
    """
    raw = pd.read_csv(path, sep=sep, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    return from_frame(raw, case_id, activity, timestamp, static, dynamic, measurement_activities, exclude,
                      time_unit, origin)


def _asof(points, measurements, feature):
    """Для точек ``case_id, time`` — последнее значение ``feature`` не позже ``time``, его время
    и число замеров к этому моменту; порядок строк ``points`` сохраняется."""
    ordered = "_order" in points and "_order" in measurements
    cols = ["case_id", "timestamp", "value"] + (["_order"] if ordered else [])
    right = measurements.loc[measurements["feature"] == feature, cols]
    right = right.assign(timestamp=pd.to_datetime(right["timestamp"], utc=True).astype("datetime64[ns, UTC]"))
    right = right.sort_values("timestamp", kind="stable")
    left = points.reset_index(names="_row").sort_values("time", kind="stable")
    left["time"] = pd.to_datetime(left["time"], utc=True).astype("datetime64[ns, UTC]")
    if ordered:
        # Лексикографический ключ (время, порядок) без сдвига реальных дат.
        dates = pd.concat([left.time, right.timestamp], ignore_index=True)
        order = pd.concat([left.pop("_order").fillna(np.inf), right.pop("_order").fillna(-1)], ignore_index=True)
        ranks = pd.DataFrame(dict(t=dates, k=order)).groupby(["t", "k"], sort=True).ngroup().to_numpy()
        left["_key"], right["_key"] = ranks[:len(left)], ranks[len(left):]
        left = left.sort_values("_key", kind="stable")
        right = right.sort_values("_key", kind="stable")
        right["count"] = right.groupby("case_id").cumcount() + 1
        merged = pd.merge_asof(left, right, on="_key", by="case_id")
    else:
        right["count"] = right.groupby("case_id").cumcount() + 1
        merged = pd.merge_asof(left, right, left_on="time", right_on="timestamp", by="case_id")
    return merged.set_index("_row").sort_index()


def _window_counts(points, measurements, feature, window, counts):
    """Число замеров ``feature`` в окне ``(time − window, time]``."""
    right = measurements.loc[measurements["feature"] == feature]
    times = {c: pd.DatetimeIndex(g["timestamp"]).asi8 for c, g in right.groupby("case_id")}
    out = np.zeros(len(points), dtype=int)
    for i, (case, time) in enumerate(zip(points["case_id"], points["time"])):
        t = times.get(case)
        if t is not None:
            out[i] = counts[i] - np.searchsorted(t, (time - window).value, "right")
    return out


def values_at(points, log, features=None, window=None):
    """Признаки на моменты ``points`` (колонки ``case_id, time``); индекс ``points`` сохраняется.

    Для статического признака ``f`` — колонка ``f``. Для динамического: ``f`` — последнее значение
    не позже момента (пропуск, если замеров ещё не было), ``f_age`` — сколько дней назад оно
    измерено, ``f_n`` — число замеров к этому моменту; с ``window`` (например ``"1D"``) ещё
    ``f_n_<window>`` — число замеров за окно.
    """
    features = None if features is None else set(features)
    keep = lambda f: features is None or f in features
    points = points[["case_id", "time"] + (["_order"] if "_order" in points else [])]
    out = pd.DataFrame(index=points.index)
    static = [f for f in log.static if keep(f)]
    if static:
        cases = log.cases.reindex(points["case_id"])[static]
        cases.index = points.index
        out = out.join(cases)
    window = as_timedelta(window) if window is not None else None
    for f in log.dynamic:
        if not keep(f):
            continue
        merged = _asof(points, log.measurements, f)
        values = merged["value"]
        numbers = pd.to_numeric(values, errors="coerce")
        out[f] = (numbers if numbers.notna().sum() == values.notna().sum() else values).to_numpy()
        out[f"{f}_age"] = ((merged["time"] - merged["timestamp"]) / DAY).to_numpy()
        out[f"{f}_n"] = merged["count"].fillna(0).astype(int).to_numpy()
        if window is not None:
            out[f"{f}_n_{window_label(window)}"] = _window_counts(
                points, log.measurements, f, window, out[f"{f}_n"].to_numpy())
    return out


def window_label(window):
    """``Timedelta`` → короткая подпись для имени колонки: ``1D``, ``12h``, ``30min``."""
    seconds = int(as_timedelta(window).total_seconds())
    for unit, size in (("D", 86400), ("h", 3600), ("min", 60)):
        if seconds % size == 0:
            return f"{seconds // size}{unit}"
    return f"{seconds}s"


def at_entry(intervals, log, features=None, window=None):
    """Признаки на момент входа в состояние для каждой строки ``intervals`` (колонка ``enter``).

    Возвращает таблицу с тем же индексом, что у ``intervals``; колонки — как в :func:`values_at`.
    Склеить: ``intervals.join(at_entry(intervals, log))``.
    """
    return values_at(intervals.rename(columns={"enter": "time"}), log, features, window)


def split(intervals, log, features=None, window=None):
    """Интервалы, разрезанные по моментам замеров (формат counting process).

    Каждое пребывание ``[0, duration]`` режется в моменты замеров внутри него; кусок
    ``(t0, t1]`` (дни от входа в ``src``) несёт признаки на свой начальный момент. Только
    последний кусок наблюдаемого интервала имеет ``observed=True`` и ``dst``; остальные — как
    цензура в ``t1`` с отсечением слева в ``t0``. Колонки: ``interval`` (индекс строки
    ``intervals``), ``case_id, src, dst, t0, t1, observed, reason, start`` + признаки.
    """
    rows = []
    cuts = log.measurements.groupby("case_id")["timestamp"].unique()
    for index, row in intervals.iterrows():
        enter = row["enter"]
        times = cuts.get(row["case_id"])
        offsets = np.array([]) if times is None else ((pd.DatetimeIndex(times) - enter) / DAY).to_numpy()
        offsets = np.unique(offsets[(offsets > 0) & (offsets < row["duration"])])
        bounds = [0., *offsets, float(row["duration"])]
        for k, (t0, t1) in enumerate(zip(bounds[:-1], bounds[1:])):
            last = k == len(bounds) - 2
            rows.append(dict(interval=index, case_id=row["case_id"], src=row["src"],
                             dst=row["dst"] if last else None, t0=t0, t1=t1,
                             observed=bool(row["observed"]) and last,
                             reason=row["reason"] if last else "", start=enter + pd.Timedelta(t0, unit="D")))
    pieces = pd.DataFrame(rows)
    points = pieces.rename(columns={"start": "time"})
    if "_order" in intervals:
        points["_order"] = pieces.interval.map(intervals["_order"]).where(pieces.t0 == 0)
    return pieces.join(values_at(points, log, features, window))
