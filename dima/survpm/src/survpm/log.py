"""Журнал событий → трассы и интервалы между состояниями.

Журнал — таблица с колонками ``case_id, activity, timestamp`` (одна строка — одно событие).
Время во всех таблицах — в днях.
"""
import numpy as np
import pandas as pd

COLUMNS = ["case_id", "activity", "timestamp"]
REPEATS = ("simultaneous", "collapse", "keep")
DAY = pd.Timedelta(1, unit="D")


def prepare(raw, start, terminal, observation_end=None, reason="lost", repeats="simultaneous"):
    """Журнал входов в состояния и таблица трасс.

    Трасса начинается с первого ``start`` (трассы без него отбрасываются) и обрезается после
    первого ``terminal``. Подряд идущие повторы состояния (``repeats``):

    - ``"simultaneous"`` — склеиваются только записи в один и тот же момент (несколько анализов
      одного забора); повтор позже остаётся отдельным заходом и даёт петлю ``s → s``;
    - ``"collapse"`` — схлопывается вся серия, время входа — первое событие серии (как в версиях
      до 28.10.2026);
    - ``"keep"`` — ничего не склеивается.

    ``cases``: ``case_id, entry, end, event, reason, last_state, duration``.
    Конец незавершённой трассы — ``observation_end[case_id]`` (Series), если задан,
    иначе её последняя запись. ``reason`` — причина цензуры: строка или Series по ``case_id``.
    """
    if repeats not in REPEATS:
        raise ValueError(f"repeats={repeats!r}; allowed: {REPEATS}")
    raw = raw.sort_values(["case_id", "timestamp"], kind="stable")
    n = len(raw)
    if not n:
        raise ValueError(f"No trace contains start={start!r}")
    # Векторно по всем трассам сразу: границы трасс в отсортированном журнале.
    case = raw["case_id"].to_numpy()
    activity = raw["activity"].to_numpy()
    times = raw["timestamp"].to_numpy()
    first = np.r_[True, case[1:] != case[:-1]]
    group = np.cumsum(first) - 1
    offset = np.flatnonzero(first)

    def within(x):
        """Накопленная сумма внутри трассы."""
        total = np.cumsum(x)
        return total - np.r_[0, total[offset[1:] - 1]][group]

    is_start = np.isin(activity, [start] if isinstance(start, str) else list(start))
    started = within(is_start) > 0
    is_end = np.isin(activity, [terminal] if isinstance(terminal, str) else list(terminal)) & started
    keep = started & (within(is_end) - is_end == 0)
    if not keep.any():
        raise ValueError(f"No trace contains start={start!r}")
    idx = np.flatnonzero(keep)
    kg, kact, ktime = group[idx], activity[idx], times[idx]
    head = np.r_[True, kg[1:] != kg[:-1]]
    tail = np.r_[kg[1:] != kg[:-1], True]
    new_state = np.r_[True, kact[1:] != kact[:-1]] | head
    if repeats == "simultaneous":
        new_state |= np.r_[True, ktime[1:] != ktime[:-1]]
    elif repeats == "keep":
        new_state[:] = True
    log = raw.iloc[idx[new_state]][COLUMNS + (["_order"] if "_order" in raw else [])].reset_index(drop=True)
    if "_order" in raw:
        # Склеенный заход начинается, когда произошли все его записи в момент входа
        # (например, все анализы одного забора): иначе видимость замеров зависела бы
        # от порядка строк внутри одной метки времени.
        run = np.cumsum(new_state) - 1
        at_entry = ktime == ktime[np.flatnonzero(new_state)][run]
        order = raw["_order"].to_numpy(float)[idx]
        log["_order"] = pd.Series(np.where(at_entry, order, -np.inf)).groupby(run).max().to_numpy()
    ids = case[idx[head]]
    event = np.zeros(len(ids), dtype=bool)
    np.logical_or.at(event, np.cumsum(head) - 1, is_end[idx])
    end = pd.Series(ktime[tail], index=pd.Index(ids))
    if observation_end is not None:
        later = observation_end.reindex(end.index)
        open_ = ~event & later.notna().to_numpy()
        if open_.any():
            end[open_] = np.maximum(end[open_].to_numpy(), later[open_].to_numpy())
    if isinstance(reason, pd.Series):
        reasons = reason.reindex(end.index).fillna("lost").to_numpy(dtype=object)
    else:
        reasons = np.full(len(ids), reason, dtype=object)
    reasons[event] = ""
    cases = pd.DataFrame(dict(case_id=ids, entry=ktime[head], end=end.to_numpy(), event=event.astype(int),
                              reason=reasons, last_state=kact[tail]))
    cases["duration"] = (cases["end"] - cases["entry"]) / DAY
    return log, cases


def intervals(log, cases, min_duration=1 / 1440):
    """Интервалы ``case_id, src, dst, duration, observed, reason, enter`` по журналу из :func:`prepare`.

    Соседние состояния дают завершённый интервал. Незавершённая трасса добавляет
    цензурированное ожидание в последнем состоянии (``dst=None``, ``observed=False``)
    от входа в него до ``cases.end``. Длительности меньше ``min_duration`` (одинаковые
    timestamp) заменяются на ``min_duration``: плотности lognormal, gamma, weibull в нуле
    не определены. ``enter`` — момент входа в ``src`` (по нему присоединяются признаки).
    """
    case = log["case_id"]
    following = log.groupby(case, sort=False)
    nxt = following["activity"].shift(-1)
    gap = (following["timestamp"].shift(-1) - log["timestamp"]) / DAY
    completed = pd.DataFrame(dict(case_id=case, src=log["activity"], dst=nxt, duration=gap,
                                  observed=True, reason="", enter=log["timestamp"]))[nxt.notna()]
    last = log.loc[following.cumcount(ascending=False) == 0].set_index("case_id")
    open_cases = cases.loc[cases["event"] == 0].set_index("case_id")
    censored = pd.DataFrame(dict(case_id=open_cases.index, src=last.loc[open_cases.index, "activity"].to_numpy(),
                                 dst=None,
                                 duration=((open_cases["end"] - last.loc[open_cases.index, "timestamp"]) / DAY).to_numpy(),
                                 observed=False, reason=open_cases["reason"].to_numpy(),
                                 enter=last.loc[open_cases.index, "timestamp"].array))
    result = pd.concat([completed, censored], ignore_index=True)
    if "_order" in log:
        result["_order"] = np.r_[log.loc[nxt.notna(), "_order"], last.loc[open_cases.index, "_order"]]
    result["duration"] = result["duration"].astype(float).clip(lower=min_duration)
    order = {c: i for i, c in enumerate(cases["case_id"])}
    return result.sort_values("case_id", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)


def censoring_summary(intervals):
    """Наблюдаемые вероятности за одно ожидание в состоянии, по причинам цензуры.

    Колонки: ``src, n_visits, n_completed, p_completed, q_censored`` и пары
    ``n_<reason>``, ``q_<reason>`` для каждой встретившейся причины.
    """
    reasons = sorted(intervals.loc[~intervals["observed"], "reason"].unique())
    rows = []
    for src, group in intervals.groupby("src", sort=True):
        n_visits = len(group)
        counts = group.loc[~group["observed"], "reason"].value_counts()
        row = dict(src=src, n_visits=n_visits, n_completed=int(group["observed"].sum()))
        row["p_completed"] = row["n_completed"] / n_visits
        row["q_censored"] = 1 - row["p_completed"]
        for reason in reasons:
            row[f"n_{reason}"] = int(counts.get(reason, 0))
            row[f"q_{reason}"] = row[f"n_{reason}"] / n_visits
        rows.append(row)
    return pd.DataFrame(rows)
