"""Закон одного шага: :class:`StepDistribution` и реализации.

``model.predict(X)`` возвращает список шагов, по одному на строку X. Шаг из состояния при
признаках X и уже прошедшем времени ``elapsed`` описывает:

* ``dst`` — возможные выходы, ``p`` — их вероятности (при условии, что за ``elapsed`` выхода не было);
* :meth:`StepDistribution.sample` — розыгрыш ``(dst, dt)`` по закону;
* :meth:`StepDistribution.sample_time`, :meth:`StepDistribution.mean_time` — время при выходе ``j``;
* :meth:`StepDistribution.time_cdf` — P(T ≤ t | выход j) (нужен формульным прогнозам).

Реализации: :class:`ExponentialStep` (конкурирующие экспоненты), :class:`CompetingStep`
(конкурирующие времена рёбер с любым законом), :class:`ChoiceThenTimeStep`
(выход по ``p``, затем время из распределения выхода), :class:`SampledStep` (модель, которая
умеет только разыгрывать ``next_transition``). Своя модель — свой подкласс.
"""
from abc import ABC, abstractmethod

import numpy as np
from ._compat import trapezoid
import pandas as pd
from scipy import stats

from .network import Network
from .models.features import DefaultHistoryFeatures
from .streamdata import frame, features_of


def sample_time(dist, rng):
    """Время перехода из ``(семейство, параметры)``: exponential(mean), lognormal(median, sigma),
    gamma(shape, scale), weibull(shape, scale), uniform(low, high); или ``callable(rng)``."""
    if callable(dist):
        return float(dist(rng))
    kind, par = dist
    if kind == 'exponential':
        return rng.exponential(par['mean'])
    if kind == 'lognormal':
        return rng.lognormal(np.log(par['median']), par['sigma'])
    if kind == 'gamma':
        return rng.gamma(par['shape'], par['scale'])
    if kind == 'weibull':
        return par['scale'] * rng.weibull(par['shape'])
    if kind == 'uniform':
        return rng.uniform(par['low'], par['high'])
    raise ValueError(kind)


class StepDistribution(ABC):
    """Шаг из одного состояния. Обязательные методы — :meth:`sample_time` и :meth:`time_cdf`."""
    dst = ()
    p = np.zeros(0)
    rates = None        # интенсивности выходов, если закон экспоненциальный (MarkovForecaster)

    @property
    def empty(self):
        """Выходов нет (терминал или тупик)."""
        return len(self.dst) == 0 or float(np.sum(self.p)) <= 0

    def sample(self, rng):
        """``(dst, dt)`` по закону; ``(None, inf)``, если выходов нет."""
        if self.empty:
            return None, np.inf
        j = rng.choice(len(self.p), p=self.p)
        return self.dst[j], self.sample_time(j, rng)

    @abstractmethod
    def sample_time(self, j, rng):
        """Время до выхода ``j`` (дни от «сейчас»), разыгранное при условии выхода ``j``."""

    @abstractmethod
    def time_cdf(self, t):
        """P(T ≤ t | выход j): массив ``(len(dst), len(t))``, t — дни от «сейчас»."""

    def mean_time(self, j, upper=None):
        """Среднее время при выходе ``j`` (по умолчанию численно по :meth:`time_cdf`)."""
        upper = upper or 1e4
        grid = np.linspace(0, upper, 200_001)
        return float(trapezoid(1 - self.time_cdf(grid)[j], grid))

    def exit_cdf(self, t):
        """P(выход j, T ≤ t): ``p_j · time_cdf_j(t)``."""
        return self.p[:, None] * self.time_cdf(t)

    @property
    def table(self):
        return pd.DataFrame(dict(dst=list(self.dst), p=self.p))


class EmptyStep(StepDistribution):
    """Выходов нет."""
    def sample_time(self, j, rng):
        raise ValueError("No exits")

    def time_cdf(self, t):
        return np.zeros((0, len(np.atleast_1d(t))))


class ExponentialStep(StepDistribution):
    """Конкурирующие экспоненты: из каждого ребра «тикают» часы с интенсивностью λ_d.

    p_d = λ_d / Λ, время ~ Exp(Λ) при любом выходе, ``elapsed`` не влияет (нет памяти).
    :meth:`sample` разыгрывает все часы и берёт первый (как ``ExponentialTransitionModel``),
    поэтому при том же seed числа совпадают с прежним движком.
    Подписи ``rates`` нужны :class:`~survpm.MarkovForecaster`.
    """
    def __init__(self, rates):
        rates = {d: float(r) for d, r in rates.items()}
        self.dst = list(rates)
        self.rates = np.array(list(rates.values()), float)
        self.total = float(self.rates.sum())
        self.p = self.rates / self.total if self.total > 0 else np.zeros(len(self.rates))

    def sample(self, rng):
        positive = [(d, r) for d, r in zip(self.dst, self.rates) if r > 0]
        if not positive:
            return None, np.inf
        times = rng.exponential(1 / np.array([r for _, r in positive]))
        draws = dict(zip([d for d, _ in positive], times))
        dst = min(draws, key=draws.get)
        return dst, float(draws[dst])

    def sample_time(self, j, rng):
        return float(rng.exponential(1 / self.total))

    def mean_time(self, j, upper=None):
        return 1 / self.total

    def time_cdf(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        return np.tile(1 - np.exp(-self.total * t), (len(self.dst), 1))


class CompetingStep(StepDistribution):
    """Конкурирующие времена рёбер с любым законом (модели :class:`~survpm.EdgeModel`).

    Из каждого ребра d «тикают» свои часы с функцией выживания S_d(t | z); объект уходит по
    ребру, чьи часы сработали первыми. При условии, что за ``elapsed`` выхода не было::

        H_d(t) = −log S_d(elapsed + t) + log S_d(elapsed),   S(t) = exp(−Σ_d H_d(t))
        P(выход j, T ≤ t) = ∫₀ᵗ h_j(u) S(u) du

    Интеграл считается на сетке (0 и ``n_grid`` точек в геометрической прогрессии до момента,
    когда S < 1e−9): падение S в каждой ячейке делится между рёбрами пропорционально приросту
    H_d. Для полностью дискретной модели скачки в одной ячейке считаются одновременными,
    приоритет задаёт порядок рёбер. Для близких разных скачков увеличьте n_grid.
    ``p`` — вероятности выходов (сумма 1 − S(∞); меньше 1, если часть объектов не уходит
    никогда). :meth:`sample` точен: разыгрывает время каждого ребра и берёт минимум.
    Сетка строится при первом обращении к ``p``/``time_cdf``: розыгрышу она не нужна.
    """
    def __init__(self, dst, models, Z=None, elapsed=0., n_grid=2000):
        self.dst, self.models = list(dst), list(models)
        self.Z, self.elapsed, self.n_grid = Z, float(elapsed), int(n_grid)
        self._grid = None

    @property
    def empty(self):
        return len(self.dst) == 0

    def event_mass(self, j, duration):
        """P(T = duration, выход j) по скачкам исходных S без интерполяции.

        При совпадении времён выигрывает первое ребро, как в sample (argmin).
        Более ранние в списке часы должны показать T > t, более поздние — T ≥ t.
        """
        t = self.elapsed + duration
        before = np.nextafter(t, -np.inf) if duration > 0 else t
        mass = 1.
        for i, model in enumerate(self.models):
            alive, left, right = model.survival(np.array([self.elapsed, before, t]), self.Z)[0]
            if alive <= 0:
                return 0.
            factor = left - right if i == j else (right if i < j else left)
            mass *= np.clip(factor / alive, 0., 1.)
        return float(mass)

    def survival(self, times):
        """Вероятность отсутствия выхода непосредственно по законам рёбер."""
        return np.exp(-self._hazards(np.atleast_1d(times)).sum(axis=0))

    def _hazards(self, t):
        """H_d(t) условно на ``elapsed``: массив ``(len(dst), len(t))``."""
        t = np.asarray(t, float)
        rows = []
        for m in self.models:
            S = m.survival(np.r_[self.elapsed, self.elapsed + t], self.Z)[0]
            alive, S = S[0], S[1:]
            cond = S / alive if alive > 0 else (t <= 0).astype(float)
            rows.append(-np.log(np.clip(cond, 1e-300, 1.)))
        return np.array(rows)

    @staticmethod
    def _discrete_drop(dH, alive):
        """Вероятность первого срабатывания в ячейке с учётом порядка рёбер."""
        jumps = -np.expm1(-dH)
        # Не оставляем искусственный хвост из-за нижней границы в _hazards.
        prior = np.ones_like(jumps)
        prior[1:] = np.cumprod(1 - jumps[:-1], axis=0)
        return alive * prior * jumps

    def _build(self):
        if self._grid is not None:
            return self._grid
        T = 1.
        while np.exp(-self._hazards([T]).sum()) > 1e-9 and T < 1e5:
            T *= 2
        grid = np.r_[0., np.geomspace(T * 1e-7, T, self.n_grid)]
        H = self._hazards(grid)
        S = np.exp(-H.sum(axis=0))
        dH = np.diff(H, axis=1)
        if all(m.discrete for m in self.models):
            increments = self._discrete_drop(dH, S[:-1])
        else:
            total = dH.sum(axis=0)
            share = np.divide(dH, total, out=np.full_like(dH, 1 / len(self.dst)), where=total > 0)
            increments = share * np.clip(S[:-1] - S[1:], 0, None)
        cif = np.concatenate([np.zeros((len(self.dst), 1)), np.cumsum(increments, axis=1)], axis=1)
        self._grid = (grid, cif, S)
        return self._grid

    @property
    def p(self):
        return self._build()[1][:, -1]

    @property
    def survival_at_end(self):
        """P(не уйти никогда) — масса, оставшаяся за сеткой."""
        return float(self._build()[2][-1])

    def sample(self, rng):
        times = np.array([m.sample(rng, self.Z, self.elapsed) for m in self.models], float)
        if not len(times) or not np.isfinite(times).any():
            return None, np.inf
        j = int(np.argmin(times))
        return self.dst[j], float(times[j])

    def exit_cdf(self, t):
        if len(self.models) == 1 and self.models[0].discrete:
            return (1 - self.survival(t))[None, :]
        grid, cif, _ = self._build()
        t = np.atleast_1d(np.asarray(t, float))
        if all(m.discrete for m in self.models):
            t = np.clip(t, 0., grid[-1])
            idx = np.searchsorted(grid, t, side="right") - 1
            start = self._hazards(grid[idx])
            return cif[:, idx] + self._discrete_drop(self._hazards(t) - start, np.exp(-start.sum(axis=0)))
        return np.array([np.interp(t, grid, row) for row in cif])

    def time_cdf(self, t):
        p = self.p
        F = self.exit_cdf(t)
        return np.divide(F, p[:, None], out=np.zeros_like(F), where=p[:, None] > 0)

    def sample_time(self, j, rng):
        grid, cif, _ = self._build()
        if cif[j, -1] <= 0:
            return np.inf
        return float(np.interp(rng.random() * cif[j, -1], cif[j], grid))

    def mean_time(self, j, upper=None):
        grid, cif, _ = self._build()
        if cif[j, -1] <= 0:
            return np.inf
        middle = (grid[1:] + grid[:-1]) / 2
        return float((middle * np.diff(cif[j])).sum() / cif[j, -1])


def _scipy(dist):
    kind, par = dist
    if kind == "exponential":
        return stats.expon(scale=par["mean"])
    if kind == "lognormal":
        return stats.lognorm(s=par["sigma"], scale=par["median"])
    if kind == "gamma":
        return stats.gamma(a=par["shape"], scale=par["scale"])
    if kind == "weibull":
        return stats.weibull_min(c=par["shape"], scale=par["scale"])
    if kind == "uniform":
        return stats.uniform(loc=par["low"], scale=par["high"] - par["low"])
    raise ValueError(kind)


class ChoiceThenTimeStep(StepDistribution):
    """Сначала выход по ``p``, затем время из распределения этого выхода.

    ``dists`` — ``(семейство, параметры)`` как в :func:`sample_time`
    или ``callable(rng)``. При ``elapsed > 0`` вероятности и время условны: за ``elapsed``
    выхода не было (для ``callable`` — отбором; формульные прогнозы его не поддерживают).
    """
    def __init__(self, dst, p, dists, elapsed=0.):
        self._draw = sample_time
        self.dst, self.dists, self.elapsed = list(dst), list(dists), float(elapsed)
        p = np.asarray(p, float)
        self.prior = p / p.sum() if p.sum() > 0 else p
        if self.elapsed > 0 and all(not callable(d) for d in self.dists):
            alive = np.array([_scipy(d).sf(self.elapsed) for d in self.dists])
            w = self.prior * alive
            self.p = w / w.sum() if w.sum() > 0 else w
        else:
            self.p = self.prior

    def sample(self, rng):
        if self.empty:
            return None, np.inf
        if self.elapsed == 0:
            j = rng.choice(len(self.prior), p=self.prior)
            return self.dst[j], self._draw(self.dists[j], rng)
        if all(not callable(d) for d in self.dists):     # точно: выход по условным p, время — обратной S
            if self.p.sum() <= 0:
                return None, np.inf
            j = rng.choice(len(self.p), p=self.p / self.p.sum())
            return self.dst[j], self._conditional_time(j, rng)
        for _ in range(100_000):    # совместное (выход, время) при условии T > elapsed
            j = rng.choice(len(self.prior), p=self.prior)
            t = self._draw(self.dists[j], rng)
            if t > self.elapsed:
                return self.dst[j], t - self.elapsed
        raise ValueError("Could not sample a time conditional on elapsed")

    def _conditional_time(self, j, rng):
        d = _scipy(self.dists[j])
        alive = d.sf(self.elapsed)
        if alive <= 0:
            return np.inf
        return float(max(d.isf(rng.random() * alive) - self.elapsed, 0.))

    def sample_time(self, j, rng):
        if self.elapsed > 0 and not callable(self.dists[j]):
            return self._conditional_time(j, rng)
        for _ in range(100_000):
            t = self._draw(self.dists[j], rng)
            if t > self.elapsed:
                return t - self.elapsed
        raise ValueError("Could not sample a time conditional on elapsed")

    def mean_time(self, j, upper=None):
        if callable(self.dists[j]):
            raise NotImplementedError("Mean is undefined for a callable distribution")
        d = _scipy(self.dists[j])
        if self.elapsed == 0:
            return float(d.mean())
        return float(d.expect(lambda x: x - self.elapsed, lb=self.elapsed, conditional=True))

    def time_cdf(self, t):
        if any(callable(d) for d in self.dists):
            raise NotImplementedError("time_cdf is undefined for a callable distribution")
        t = np.atleast_1d(np.asarray(t, float))
        rows = []
        for d in self.dists:
            d = _scipy(d)
            alive = d.sf(self.elapsed)
            rows.append((d.cdf(self.elapsed + t) - d.cdf(self.elapsed)) / alive if alive > 0 else np.ones_like(t))
        return np.array(rows)


class SampledStep(StepDistribution):
    """Шаг модели, которая умеет только разыгрывать ``(dst, dt)``: вероятности неизвестны.

    Работает с :class:`~survpm.SampleSelector` (генерация и ``SimulationForecaster``).
    """
    def __init__(self, draw, dst=None):
        # dst не задан — выходы неизвестны заранее (шаг не пустой, розыгрыш решает сам);
        # dst=[] — выходов нет.
        self._sample, self._known = draw, dst is not None
        self.dst = list(dst) if dst is not None else []
        self.p = np.full(len(self.dst), np.nan)

    @property
    def empty(self):
        return self._known and len(self.dst) == 0

    def sample(self, rng):
        return self._sample(rng)

    def sample_time(self, j, rng):
        raise NotImplementedError("Model can only sample a whole step; use SampleSelector")

    def time_cdf(self, t):
        raise NotImplementedError("Model can only sample a step; analytic forecasting is unavailable")


class StepModel(ABC):
    """Модель шага: по таблице X — закон следующего шага для каждой строки. Обязательный метод —
    :meth:`predict`; обязательный атрибут — :attr:`network`.

    Это вход :class:`~survpm.ModelGenerator`, :class:`~survpm.MarkovForecaster`,
    :class:`~survpm.GridForecaster`, :class:`~survpm.SimulationForecaster` и метрик. Готовые
    реализации — :class:`~survpm.ProcessModel` (обучается по журналу) и :class:`ChoiceThenTimeModel`
    (заданная истина). Наследоваться не обязательно: подходит любой объект с теми же атрибутами
    и ``predict``; базовый класс даёт значения по умолчанию и проверку ``survpm.testing.check_step_model``.

    Контракт ``predict(X, **kw)``:

    * ``X`` — таблица :meth:`StreamData.at <survpm.streamdata.StreamData.at>`: ``case_id, state, elapsed, time``
      и признаки; ``elapsed`` — дни в текущем состоянии на «сейчас»;
    * ответ — список :class:`StepDistribution` той же длины и в том же порядке, что строки X;
    * терминал или состояние без выходов — :class:`EmptyStep` (или шаг с ``empty == True``);
    * при ``elapsed > 0`` шаг условный: за ``elapsed`` выхода не было (у экспоненты не важно);
    * пропущенный признак (нет колонки или NaN) — не ошибка: модель решает сама (обычно медиана
      обучения); время — в днях; модель не меняет X и не хранит состояние между вызовами;
    * ``kw`` может содержать ``log`` (журнал, по которому построена X) и ``check_features``.

    Атрибуты: ``network`` — :class:`~survpm.Network` (старты и терминалы); ``history_features`` —
    построитель признаков истории для :class:`~survpm.streamdata.DefaultStreamData` (``None`` — без них);
    ``features_at`` — ``"entry"`` или ``"now"`` (на какой момент брать замеры);
    ``feature_columns`` — признаки, которые модель читает из X (``None`` — неизвестно, StreamData
    считает все).
    """
    network = None
    history_features = None
    features_at = "entry"
    feature_columns = None

    @abstractmethod
    def predict(self, X, **kw):
        """Список :class:`StepDistribution`, по одному на строку X."""

    def evaluate(self, test, metrics='all', **kwargs):
        """Метрики модели на журнале ``test`` одной таблицей ``level, model, metric, value`` — то же,
        что :func:`survpm.evaluate(model, test, ...) <survpm.evaluate>`: следующее событие (закон
        шага), время до терминала (прогноз от старта; у модели без своего прогноза —
        :class:`~survpm.SimulationForecaster`), журнал (генерация «как тест»), NLL (если у модели есть
        ``nll``), при ``truth=`` — структура и восстановление. Неприменимые метрики из ``"all"``
        пропускаются с причиной."""
        from .metrics.evaluation import evaluate
        return evaluate(self, test, metrics, **kwargs)


def _of_x(value, row):
    """Значение или функция строки X (словарь признаков)."""
    return value(row) if callable(value) else value


def _dist_for(dist, row):
    """``(семейство, параметры)`` с параметрами-функциями строки X → числа; ``callable(rng)`` — как есть."""
    if callable(dist) or not any(callable(v) for v in dist[1].values()):
        return dist
    kind, par = dist
    return kind, {k: _of_x(v, row) for k, v in par.items()}


class ChoiceThenTimeModel(StepModel):
    """Заданная истина: выход по ``p``, время из ``dist`` выбранного ребра.

    ``edges`` — словари ``src, dst, p, dist``. ``p`` — число или функция строки X
    (``lambda x: 0.8 if x["Age"] > 60 else 0.3``); ``dist`` — ``(семейство, параметры)`` как в
    :func:`sample_time`, где каждый параметр — число или функция строки X
    (``("exponential", {"mean": lambda x: 2 + x["history_visits"]})``), или ``callable(rng)``.
    Вероятности выходов из состояния нормируются по строке. Строка X — словарь со всеми колонками
    (``state``, ``elapsed``, статические признаки, замеры, ``history_visits``…); отсутствующий
    признак читайте через ``x.get(name, default)``.

    Сеть строится по рёбрам: ``starts`` — состояния без входов, ``terminals`` — без выходов
    (или заданные явно). Пример — синтетика A–D:
    ``ModelGenerator(ChoiceThenTimeModel(edges)).generate(EventLog.start(...))``.

    ``features_at="now"`` — X берётся с последними замерами на «сейчас» (нужно, чтобы шаг реагировал на
    замеры между событиями, :class:`~survpm.dynamics.MeasurementProcess`); по умолчанию — на входе в состояние.
    """
    def __init__(self, edges, starts=None, terminals=None, features_at="entry"):
        if features_at not in ("entry", "now"):
            raise ValueError('features_at: "entry" or "now"')
        self.features_at = features_at
        self.edges = [dict(e) for e in edges]
        src = {e["src"] for e in self.edges}
        dst = {e["dst"] for e in self.edges}
        starts = list(starts or sorted(src - dst) or [self.edges[0]["src"]])
        terminals = list(terminals or sorted(dst - src))
        self.network = Network.from_edges([(e["src"], e["dst"]) for e in self.edges], starts, terminals)
        self.history_features = DefaultHistoryFeatures()
        self._out = {}
        for e in self.edges:
            self._out.setdefault(e["src"], []).append(e)
        self.depends_on_x = any(callable(e["p"]) or (not callable(e["dist"])
                                                       and any(callable(v) for v in e["dist"][1].values()))
                                for e in self.edges)

    def predict(self, X, **kw):
        X = frame(X)
        steps = []
        rows = X.to_dict("records") if self.depends_on_x else [None] * len(X)
        for state, elapsed, row in zip(X.state, X.elapsed, rows):
            out = self._out.get(state, [])
            if not out or state in self.network.terminals:
                steps.append(EmptyStep())
                continue
            p = [float(_of_x(e["p"], row)) for e in out]
            if any(not np.isfinite(v) or v < 0 for v in p):
                raise ValueError(f"Edge probabilities from {state!r} must be finite and non-negative, got {p}")
            steps.append(ChoiceThenTimeStep([e["dst"] for e in out], p,
                                            [_dist_for(e["dist"], row) for e in out], elapsed))
        return steps
