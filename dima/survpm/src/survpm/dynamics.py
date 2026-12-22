"""Скрытое состояние объекта и замеры между событиями — для генерации и прогноза.

* :class:`LatentModel` — скрытое состояние ``z`` (тяжесть болезни, износ, профиль): задаётся на старте
  (:meth:`~LatentModel.init`), меняется при входе в новое состояние (:meth:`~LatentModel.update`) и со
  временем (:meth:`~LatentModel.evolve`). Генератор добавляет ``z`` в X (модель шага и замеры его
  видят), пишет в истину ``SimulationResult.truth`` и не пишет в журнал. Восстановление по
  наблюдаемой истории — отдельный метод :meth:`~LatentModel.infer` (своя реализация исследователя);
  сравнение с истиной — :func:`survpm.metrics.latent_recovery`.
* :class:`MeasurementProcess` — замеры по своему расписанию, а не только на событиях: когда следующий
  замер (:meth:`~MeasurementProcess.next_time`) и какие значения (:meth:`~MeasurementProcess.sample`,
  NaN — пропуск). После замера генератор заново спрашивает закон шага при прошедшем ``elapsed`` и
  новых признаках: так риск пересчитывается после каждого замера (для модели с
  ``time_varying=True`` — точно по её смыслу).

::

    severity = survpm.dynamics.MarkovLatent(["mild", "severe"], P={"mild": {"mild": .8, "severe": .2},
                                                         "severe": {"severe": 1.}}, init={"mild": 1.})
    labs = survpm.dynamics.PeriodicMeasurements({"CRP": lambda x, r: r.normal(50 if x["latent"] == "mild" else 150, 10)},
                                       every_days=1., missing=.1)
    result = survpm.ModelGenerator(truth, latent=severity, measurements=labs, seed=1).simulate(start)
    result.observed.measurements      # CRP каждый день; тяжести в журнале нет
    result.truth                      # тяжесть по времени

Случайность — только через переданный ``rng`` (у скрытого состояния и замеров свои потоки объекта,
поэтому траектории без них не меняются).
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class LatentModel(ABC):
    """Скрытое состояние объекта. Обязательно — :meth:`init`.

    ``names`` — имена компонент ``z`` (колонки X и имена в истине). Значения — числа или метки.
    """
    names = ('latent',)

    @abstractmethod
    def init(self, x, rng, log=None):
        """``z`` на старте объекта: словарь ``{имя: значение}``. ``x`` — строка X (состояние, статические
        признаки), ``log`` — наблюдаемый журнал (все объекты шага; свой — ``log.select([x["case_id"]])``). При прогнозе по реальному журналу истины
        нет — переопределите, чтобы брать ``z`` из апостериорного распределения по ``log``."""

    def update(self, z, x, rng):
        """``z`` после входа в новое состояние ``x["state"]`` (по умолчанию не меняется)."""
        return dict(z)

    def evolve(self, z, x, dt, rng):
        """``z`` через ``dt`` дней без событий (вызывается перед каждым событием и замером; по
        умолчанию не меняется). Модель шага видит ``z`` только в эти моменты."""
        return dict(z)

    def infer(self, log):
        """Восстановление по наблюдаемой истории: таблица ``case_id, timestamp, name, value`` (формат
        истины). Не обязательно для генерации; своя реализация — исследователя."""
        raise NotImplementedError(f'{type(self).__name__} has no infer(); implement it to recover the latent state')

    def __repr__(self):
        return f'{type(self).__name__}(names={list(self.names)})'


class MarkovLatent(LatentModel):
    """Дискретное скрытое состояние, меняющееся при каждом переходе по матрице ``P``.

    ``states`` — значения; ``P`` — ``{из: {в: вероятность}}`` (строки нормируются; нет строки — не
    меняется) или функция ``(z, x) → {в: вероятность}``; ``init`` — ``{значение: вероятность}``
    (по умолчанию поровну) или функция ``x → {значение: вероятность}``. Пример — тяжесть болезни или
    уровень износа (верхнетреугольная ``P``: только ухудшение).
    """

    def __init__(self, states, P=None, init=None, name='latent'):
        self.states = list(states)
        self.P, self.prior, self.name = P, init, name
        self.names = (name,)

    @staticmethod
    def _draw(probs, rng):
        keys = list(probs)
        p = np.asarray([float(probs[k]) for k in keys])
        if (p < 0).any() or p.sum() <= 0:
            raise ValueError('Latent probabilities must be non-negative with a positive sum')
        return keys[int(rng.choice(len(keys), p=p / p.sum()))]

    def init(self, x, rng, log=None):
        prior = self.prior(x) if callable(self.prior) else (self.prior or {s: 1. for s in self.states})
        return {self.name: self._draw(prior, rng)}

    def update(self, z, x, rng):
        current = z[self.name]
        row = self.P(current, x) if callable(self.P) else (self.P or {}).get(current)
        return {self.name: current if not row else self._draw(row, rng)}


class MeasurementProcess(ABC):
    """Замеры между событиями. Обязательно — :meth:`next_time` и :meth:`sample`.

    ``features`` — имена замеров; ``at_entry = True`` — ещё и замер при каждом входе в состояние
    (до розыгрыша шага: шаг видит этот замер).
    """
    features = ()
    at_entry = False

    @abstractmethod
    def next_time(self, x, rng):
        """Дни от «сейчас» до следующего замера (> 0; ``inf`` — замеров больше нет). ``x`` — строка X
        (``state``, ``elapsed`` и признаки, в том числе скрытые)."""

    @abstractmethod
    def sample(self, x, rng):
        """Значения замера: ``{признак: значение}``; NaN или отсутствие — пропуск."""

    def __repr__(self):
        return f'{type(self).__name__}(features={list(self.features)})'


class PeriodicMeasurements(MeasurementProcess):
    """Замеры каждые ``every_days`` дней (число или функция ``(x, rng) → дни``; ``random=True`` —
    пуассоновский поток с этим средним), ``jitter`` — равномерный сдвиг ±jitter дней.

    ``features`` — ``{имя: функция(x, rng) → значение}`` (значение может зависеть от состояния и
    скрытого ``z`` в ``x``); ``missing`` — вероятность пропуска каждого значения; ``states`` —
    только в этих состояниях (по умолчанию во всех); ``at_entry`` — замер и при входе в состояние.
    """

    def __init__(self, features, every_days=1., random=False, jitter=0., missing=0., states=None,
                 at_entry=False):
        if not features:
            raise ValueError('At least one feature is required')
        self.functions = dict(features)
        self.features = tuple(self.functions)
        self.every_days, self.random, self.jitter = every_days, random, float(jitter)
        self.missing = float(missing)
        self.states = None if states is None else set(states)
        self.at_entry = at_entry

    def next_time(self, x, rng):
        if self.states is not None and x['state'] not in self.states:
            return np.inf
        mean = float(self.every_days(x, rng) if callable(self.every_days) else self.every_days)
        if not np.isfinite(mean) or mean <= 0:
            return np.inf
        dt = rng.exponential(mean) if self.random else mean
        if self.jitter:
            dt += rng.uniform(-self.jitter, self.jitter)
        return max(float(dt), 1e-9)

    def sample(self, x, rng):
        if self.states is not None and x['state'] not in self.states:
            return {}
        out = {}
        for name, f in self.functions.items():
            value = f(x, rng)
            out[name] = np.nan if self.missing and rng.random() < self.missing else value
        return out


def latent_start(latent, X, truth, rng_of, log=None):
    """Начальные ``z`` строк X: последние значения истины объекта (продолжение симуляции) или ``init``."""
    known = {}
    if truth is not None and len(truth):
        rows = truth.loc[truth.name.isin(latent.names)].sort_values('timestamp', kind='stable')
        for (c, name), value in rows.groupby(['case_id', 'name'], sort=False).value.last().items():
            known.setdefault(c, {})[name] = value
    out = {}
    for x in X.to_dict('records'):
        c = x['case_id']
        z = known.get(c)
        if z is None or set(z) != set(latent.names):
            z = latent.init(x, rng_of(c), log=log)
        out[c] = _check_z(latent, z)
    return out


def _check_z(latent, z):
    z = dict(z)
    missing = [n for n in latent.names if n not in z]
    if missing:
        raise ValueError(f'{type(latent).__name__} returned no value for {missing}')
    return {n: z[n] for n in latent.names}


__all__ = ['LatentModel', 'MarkovLatent', 'MeasurementProcess', 'PeriodicMeasurements']
