# Идея шага из SurvivalProcessMining/yu_xiaoli/2026.10.31/step1/generate_log.py.
# Вместо заданных вручную параметров используем частоты и интервалы реальных сессий.

from random import Random

import pandas as pd
from scipy.stats import ks_2samp

from src.component_experiment import SOURCES, discover, evaluate, replay_sample
from src.component_similarity import compare_tables
from src.model_quality import _to_event_log
from src.models import transition_table


def observed_steps(log):
# START совпадает с началом System. При равных временах сохраняем порядок seq.
    rows = log.sort_values(["case_id", "seq"]).copy()
    cases = rows.groupby("case_id")
    rows["src"] = cases.activity.shift().fillna("START")
    rows["dst"] = rows.activity
    previous = cases.time.shift().fillna(rows.t_start)
    rows["seconds"] = (rows.time - previous).dt.total_seconds()
    terminal = rows.activity.isin(["END_FAIL", "END_CENSORED"])
    if (log.empty or not terminal.equals(cases.cumcount(ascending=False).eq(0))
            or rows.loc[terminal, "src"].eq("START").any()
            or rows.seconds.isna().any() or (rows.seconds < 0).any()
            or rows.loc[~terminal, "level"].isna().any()):
        raise ValueError("Проверьте события, интервалы и окончания сессий")
    return rows[["src", "dst", "seconds", "level"]]


def fit_generator(train):
# В месте src лежит одна фишка. Один наблюдавшийся шаг = один вариант выбора.
    if not train.part.eq("train").all():
        raise ValueError("Для обучения допустима только часть train")
    steps = observed_steps(train)
    outgoing = {}
    for src, part in steps.groupby("src"):
        outgoing[src] = list(part[["dst", "seconds", "level"]].itertuples(index=False, name=None))
    return outgoing


def generate_log(outgoing, name, n_cases, seed=42, max_steps=10000):
    rng = Random(seed)
    rows = []
    for number in range(1, n_cases + 1):
        state = "START"
        elapsed = 0
        for seq in range(max_steps):
            state, delay, level = rng.choice(outgoing[state])
            elapsed += delay
            rows.append((number, seq, state, elapsed, level))
            if state in ("END_FAIL", "END_CENSORED"):
                break
        else:
            raise RuntimeError("Достигнут предел шагов. Сессия не была искусственно завершена.")
    log = pd.DataFrame(rows, columns=["session_no", "seq", "activity", "seconds", "level"])
    log["machine_id"] = f"synthetic_{name}_{seed}"
    log["case_id"] = log.machine_id + "_" + log.session_no.astype(str).str.zfill(5)
    log["t_start"] = pd.Timestamp("2000-01-01")
    log["time"] = log.t_start + pd.to_timedelta(log.seconds, unit="s")
    return log


def session_summary(log):
    cases = log.sort_values(["case_id", "seq"]).groupby("case_id")
    return pd.DataFrame({
        "hours": (cases.time.last() - cases.t_start.first()).dt.total_seconds() / 3600,
        "events": cases.size() - 1,
        "outcome": cases.activity.last(),
    })


def save_log(folder, name, log):
    folder.mkdir(parents=True, exist_ok=True)
    events = log[~log.activity.str.startswith("END_")].copy()
    events["SourceName"] = SOURCES[name]
    events = events.rename(columns={"activity": "EventID", "level": "Level"})
    fields = ["case_id", "seq", "EventID", "SourceName", "Level", "time"]
    events[fields].to_csv(folder / "events.csv", index=False)
    session_summary(log).to_csv(folder / "sessions.csv")


def edge_parameters(log):
    steps = observed_steps(log)
    table = steps.groupby(["src", "dst"]).seconds.agg(
        count="size", median_seconds="median", mean_seconds="mean").reset_index()
    table["prob"] = table["count"] / table.groupby("src")["count"].transform("sum")
    return table


def compare_logs(synthetic, real):
# Все реальные школьные сессии с событиями источника служат эталоном.
    left, right = session_summary(synthetic), session_summary(real)
    stats = {}
    for col in ["hours", "events"]:
        stats[f"{col}_real"] = right[col].median()
        stats[f"{col}_sim"] = left[col].median()
        stats[f"ks_{col}"] = ks_2samp(left[col], right[col], method="asymp").statistic
    for key, frame in [("real", right), ("sim", left)]:
        stats[f"fail_{key}"] = frame.outcome.eq("END_FAIL").mean()
    return {**stats, **compare_tables(transition_table(synthetic), transition_table(real))}


def recovery(synthetic_train, synthetic_test, real_test):
# Восстановление по отдельному синтетическому журналу и проверка на двух выборках.
    net = discover(synthetic_train)
    rows = []
    for label, log in [("Synthetic", synthetic_test), ("Real", real_test)]:
        sample = _to_event_log(replay_sample(log))
        rows.append({"test": label, "n": len(sample), **evaluate(net, sample)})
    return pd.DataFrame(rows)


def run_component(name, log, training, folder, repetitions=10):
    if training not in {"school", "all_groups"}:
        raise ValueError(training)
    train = log[log.part == "train"]
    if training == "school":
        train = train[train.group != "previous"]
    real = log[(log.part == "test") & (log.group != "previous")]
    n = real.case_id.nunique()
    model = fit_generator(train)
    generated = generate_log(model, name, 600, seed=42)
    save_log(folder / "discovery", name, generated)
    source_edges = edge_parameters(train)
    recovered = edge_parameters(generated)
    edge_check = compare_tables(recovered, source_edges)
    source_edges.merge(recovered, on=["src", "dst"], how="outer", suffixes=("_train", "_sim")
                       ).to_csv(folder / "recovered_edges.csv", index=False)

    rows = []
    for seed in range(43, 43 + repetitions):
        sample = generate_log(model, name, n, seed)
        rows.append({"component": name, "seed": seed, "sessions": n, **compare_logs(sample, real)})
        if seed == 43:
            first = sample
            save_log(folder / "evaluation", name, first)
    quality = recovery(generated, first, real)
    quality.insert(0, "component", name)
    distributions = {"Реальные": session_summary(real), "Синтетические": session_summary(first)}
    return pd.DataFrame(rows), quality, {"component": name, **edge_check}, distributions
