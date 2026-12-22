"""Наборы данных: синтетическая сеть A–D с известной истиной и журнал Sepsis.

Истинная модель A–D: ``AD_TRANSITIONS`` — выбор выхода по ``p``, время из ``dist`` (в днях),
то есть :class:`~survpm.ChoiceThenTimeModel`. Цензура: случайная потеря наблюдения
(экспонента со средним ``LOSS_MEAN_DAYS`` от старта объекта) и общий конец исследования.

Пример::

    log = datasets.generate_ad_log(1000, seed=2026)                                   # EventLog A–D
    log = datasets.load_sepsis_log("Med_Eremina/Sepsis Cases - Event Log_grouped.csv")  # Sepsis с признаками
"""
import numpy as np
import pandas as pd

from .censoring import RandomLoss, StudyEnd
from .eventlog import EventLog
from .features import read_log

AD_START = "A"
AD_TERMINAL = "D"
AD_TRANSITIONS = [
    dict(name="A→B", src="A", dst="B", p=0.7, dist=("exponential", {"mean": 2.0})),
    dict(name="A→C", src="A", dst="C", p=0.3, dist=("lognormal", {"median": 5.0, "sigma": 0.5})),
    dict(name="B→A", src="B", dst="A", p=0.2, dist=("uniform", {"low": 1.0, "high": 3.0})),
    dict(name="B→C", src="B", dst="C", p=0.5, dist=("gamma", {"shape": 2.0, "scale": 1.5})),
    dict(name="B→D", src="B", dst="D", p=0.3, dist=("weibull", {"shape": 1.5, "scale": 10.0})),
    dict(name="C→B", src="C", dst="B", p=0.4, dist=("exponential", {"mean": 3.0})),
    dict(name="C→D", src="C", dst="D", p=0.6, dist=("weibull", {"shape": 0.8, "scale": 6.0})),
]
LOSS_MEAN_DAYS = 60


def ad_model(transitions=AD_TRANSITIONS):
    """Истинная модель A–D: :class:`~survpm.ChoiceThenTimeModel` по ``transitions``."""
    from .steps import ChoiceThenTimeModel
    return ChoiceThenTimeModel(transitions)


def generate_ad_log(n_cases, seed, transitions=AD_TRANSITIONS, loss_mean_days=LOSS_MEAN_DAYS,
                    study_start="2025-01-01", enroll_days=60, study_days=90, prefix="case_"):
    """Синтетика A–D как :class:`~survpm.EventLog` после ``prepare`` (начало A, терминал D).

    Объект входит в исследование в A равномерно в первые ``enroll_days`` дней, дальше идёт по
    истинной модели (:func:`ad_model`, :class:`~survpm.ModelGenerator`); наблюдение обрывает
    ``RandomLoss(loss_mean_days) + StudyEnd(date=study_start + study_days)``.
    """
    from .generation import ModelGenerator
    start = EventLog.start(n_cases, AD_START, study_start, prefix=prefix)
    ids = [f"{prefix}{i + 1:04d}" for i in range(n_cases)]
    offsets = pd.to_timedelta(np.random.default_rng(seed).uniform(0, enroll_days, n_cases), unit="D")
    entry = (pd.Series(start.events.timestamp.to_numpy()) + pd.Series(offsets)).dt.round("s").to_numpy()
    start = EventLog(pd.DataFrame(dict(case_id=ids, activity=AD_START, timestamp=entry)),
                     pd.DataFrame(index=pd.Index(ids, name="case_id")), start.measurements, None,
                     pd.DataFrame(dict(case_id=ids, end=entry, event=0, reason="start")))
    log = ModelGenerator(ad_model(transitions), seed=seed).generate(start, max_steps=10_000)
    log.events["timestamp"] = log.events.timestamp.dt.round("s")
    log.observation["end"] = log.observation.end.dt.round("s")
    study_end = pd.Timestamp(study_start, tz="UTC") + pd.Timedelta(study_days, unit='D')
    log = log.censor(RandomLoss(loss_mean_days) + StudyEnd(date=study_end), seed=seed)
    return log.prepare({"starts": [AD_START], "terminals": [AD_TERMINAL]})


SEPSIS_START, SEPSIS_TERMINAL = "Registration", "Discharge"


SEPSIS_MEASUREMENTS = ["Examination"]
SEPSIS_EXCLUDE = ["concept:name", "org:group", "lifecycle:transition"]


def load_sepsis_log(path, state_column="event_group", measurement_activities=(), exclude=SEPSIS_EXCLUDE):
    """Журнал Sepsis с признаками (:class:`survpm.features.EventLog`).

    Признаки разбираются автоматически: Age, Diagnose и флаги SIRS/Diagnostic* — статические
    (записаны в Registration), CRP, Leucocytes, LacticAcid — замеры. По умолчанию трассы не
    упрощаются: Examination остаётся состоянием, а значения
    анализов дополнительно попадают в ``measurements``.
    ``measurement_activities=SEPSIS_MEASUREMENTS`` делает Examination «прозрачной»: анализы
    только обновляют признаки и не считаются состоянием.
    """
    return read_log(path, "case_id", state_column, "time:timestamp",
                    measurement_activities=measurement_activities, exclude=exclude)
