"""Прогноз: базовый класс :class:`Forecaster` и реализации.

Прогноз — функции кумулятивной инцидентности конкурирующих исходов

    F_k(t) = P(T ≤ t, исход = k | журнал объекта до его end),

где T — время от «сейчас» (``end`` объекта; его ставит :meth:`EventLog.cut`) до терминала.
Базовый класс задаёт только этот интерфейс, превращает журнал в таблицу X
(``StreamData.at``) и проверяет ответ; как считать F_k, решает подкласс. Остальное —
тождества конкурирующих рисков, верные для любого закона::

    S(t) = 1 − Σ_k F_k(t)
    h_k(a, b] = (F_k(b) − F_k(a)) / S(a) / (b − a)
    RMST(h) = ∫₀ʰ S(t) dt

Свой прогноз — подкласс с одним методом::

    class AlwaysExp(survpm.Forecaster):
        def cumulative_incidence(self, X, times, **kw):     # X — одна или несколько строк
            return pd.DataFrame(dict(horizon=times, outcome="D", cdf=1 - np.exp(-.5 * np.asarray(times))))

    AlwaysExp(terminals=["D"]).survival(log.cut(t), [1, 7, 30])

Реализации: :class:`MarkovForecaster` (точно для экспоненциального закона), :class:`GridForecaster`
(уравнение марковского восстановления на сетке, любой закон с ``time_cdf``),
:class:`SimulationForecaster` (Монте-Карло по :class:`~survpm.ModelGenerator`). Все принимают
``selector``: прогноз при заданном правиле выбора переходов (по умолчанию — по закону модели).
"""
from abc import ABC, abstractmethod

import numpy as np
from ._compat import trapezoid
import pandas as pd
from scipy.linalg import expm as _scipy_expm


def expm(A):
    """exp(A) без особого пути SciPy < 1.11 для матриц 2 × 2: там формула через cosh/sinh
    переполняется при больших интенсивностях (λ ~ 10³/день) и даёт NaN/inf. Матрица 2 × 2
    дополняется нулевой строкой и столбцом (exp блочно-диагональной матрицы — блоки exp)."""
    A = np.asarray(A, float)
    if A.shape == (2, 2):
        padded = np.zeros((3, 3))
        padded[:2, :2] = A
        out = _scipy_expm(padded)[:2, :2]
    else:
        out = _scipy_expm(A)
    if not np.isfinite(out).all():
        raise FloatingPointError('Matrix exponential overflowed: rates are too large for this horizon')
    return out

from .eventlog import EventLog
from .selection import SampleSelector, builtin_rule, selector_features
from .streamdata import DefaultStreamData, features_of, frame

DAY = pd.Timedelta(1, unit='D')
INCIDENCE_COLUMNS = ['horizon', 'outcome', 'cdf']


def _times(times):
    times = np.asarray(times, float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or (times < 0).any():
        raise ValueError('Horizons must be finite and non-negative')
    return times


def _many(case_id):
    return isinstance(case_id, (list, tuple, np.ndarray, pd.Index, pd.Series))


class Forecaster(ABC):
    """Базовый прогноз. Обязательный метод — :meth:`cumulative_incidence`.

    ``model`` — модель шага (нужна реализациям, которые её используют), ``selector`` — правило
    выбора (по умолчанию :class:`~survpm.SampleSelector`), ``data`` — признаки
    (:class:`~survpm.streamdata.StreamData`), ``terminals`` — исходы (по умолчанию терминалы сети модели).
    Методы :meth:`terminal_probs`, :meth:`survival`, :meth:`hazard`, :meth:`expected_time`
    реализованы в базе через F_k. Вход — журнал (каждый объект от его ``end``) или готовая
    таблица X. Ответ — таблица с колонкой ``case_id``.
    """

    #: Прогноз зависит только от строки X без ``case_id`` и ``time`` (не от журнала, даты, объекта).
    #: Тогда метрики считают одинаковые строки X один раз. По умолчанию False: своя реализация
    #: может зависеть от чего угодно; включайте, только если это гарантировано.
    uses_only_X = False

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        # Подкласс сам подтверждает, что его прогноз допускает устранение повторов.
        if 'uses_only_X' not in cls.__dict__:
            cls.uses_only_X = False

    def __init__(self, model=None, selector=None, data=None, terminals=None, **kw):
        if terminals is None and model is not None:
            terminals = model.network.terminals
        if terminals is None:
            raise ValueError('Set terminals or model')
        self.terminals = list([terminals] if isinstance(terminals, str) else terminals)
        if not self.terminals:
            raise ValueError('At least one terminal is required')
        self.model = model
        self.selector = selector if selector is not None else SampleSelector()
        self.data = data if data is not None else DefaultStreamData(getattr(model, 'history_features', None),
                                                                    at=getattr(model, 'features_at', 'entry'))

    # --- обязательно: математика --------------------------------------------------------------
    @abstractmethod
    def cumulative_incidence(self, X, times, **kw):
        """F_k(t) для строк X (``case_id, state, elapsed, time`` и признаки). ``times`` — дни
        от «сейчас», неотрицательные, по возрастанию. Таблица ``horizon, outcome, cdf``
        (+ ``case_id``, если строк несколько; + свои колонки). ``kw["log"]`` — журнал, если
        прогноз строился по журналу."""

    def visits(self, log, states, times, case_id=None):
        """Нетерминальные цели: P(войти в состояние к t) и ожидаемое число входов. Реализовано в
        :class:`SimulationForecaster` (по путям); своя реализация — переопределите."""
        raise NotImplementedError(f'{type(self).__name__} has no visits(); use SimulationForecaster')

    # --- база: вход и проверки ----------------------------------------------------------------
    def features(self, log, case_id=None):
        """Таблица X по журналу (каждый объект на его ``end``) или сама X."""
        if isinstance(log, EventLog):
            if case_id is not None:
                log = log.select(list(case_id) if _many(case_id) else [case_id])
            return self.data.at(log), log
        X = frame(log)
        if case_id is not None:
            X = X.loc[X.case_id.isin(list(case_id) if _many(case_id) else [case_id])].reset_index(drop=True)
        return X, None

    def incidence(self, X, times, log=None):
        """:meth:`cumulative_incidence` с проверкой: 0 ≤ F_k ≤ 1, F_k не убывает, Σ_k F_k ≤ 1."""
        times = _times(times)
        if len(X) == 0:
            raise ValueError('No objects to forecast: the log or X is empty (check select/cut: '
                             'objects that have not started by t are not in log.cut(t))')
        grid = np.unique(times)
        table = pd.DataFrame(self.cumulative_incidence(X, grid, log=log))
        if 'case_id' not in table:
            if len(X) == 1:
                table.insert(0, 'case_id', X.case_id.iloc[0])
            else:
                parts = [pd.DataFrame(self.cumulative_incidence(X.iloc[[i]].reset_index(drop=True), grid, log=log))
                         .assign(case_id=X.case_id.iloc[i]) for i in range(len(X))]
                table = pd.concat(parts, ignore_index=True)
        if set(INCIDENCE_COLUMNS) - set(table.columns):
            raise ValueError(f'cumulative_incidence must return columns {INCIDENCE_COLUMNS}')
        ids = X.case_id.to_numpy()
        table = table.drop_duplicates(['case_id', 'horizon', 'outcome'], keep='first') \
            .set_index(['case_id', 'horizon', 'outcome'])
        full = table['cdf'].reindex(pd.MultiIndex.from_product([pd.unique(ids), grid, self.terminals]))
        if full.isna().any():
            raise ValueError('cumulative_incidence must give cdf for every horizon and every terminal')
        values = full.to_numpy(float).reshape(-1, len(grid), len(self.terminals))
        eps = 1e-9
        if (values < -eps).any() or (values > 1 + eps).any():
            raise ValueError('F_k(t) outside [0, 1]')
        if (np.diff(values, axis=1) < -eps).any():
            raise ValueError('F_k(t) decreases in t')
        if (values.sum(axis=2) > 1 + eps).any():
            raise ValueError('Sum of F_k(t) over outcomes exceeds 1')
        index = pd.MultiIndex.from_product([ids, times, self.terminals], names=['case_id', 'horizon', 'outcome'])
        return table.reindex(index).reset_index()

    # --- база: производные величины (можно переопределить) -------------------------------------
    def terminal_probs(self, log, times, case_id=None):
        """F_k(t): таблица ``case_id, horizon, outcome, probability``."""
        X, source = self.features(log, case_id)
        return self.incidence(X, times, source).rename(columns={'cdf': 'probability'})

    def _survival(self, X, times, log=None):
        table = self.incidence(X, times, log)
        times = _times(times)
        ids = X.case_id.to_numpy()
        total = table.groupby(['case_id', 'horizon'], sort=False).cdf.sum()
        cdf = np.minimum(total.reindex(pd.MultiIndex.from_product([ids, times])).to_numpy(float), 1.)
        return pd.DataFrame(dict(case_id=np.repeat(ids, len(times)), horizon=np.tile(times, len(ids)),
                                 survival=1 - cdf, cdf=cdf))

    def evaluate(self, test, metrics='survival', train=None, horizons=None, n_grid=400, label='model', *,
                 risk_horizon=None, rmst_horizon=None, km_horizon=None):
        """Метрики выживания этого прогноза от старта каждой трассы ``test`` (группа ``survival``):
        C-index, IBS, td-AUC, IPCW C, Каплан–Майер, log-rank. ``train`` — для распределения цензуры
        (по умолчанию ``model.train_log``), ``horizons`` — горизонты оценки;
        ``risk_horizon``, ``rmst_horizon``, ``km_horizon`` — как в :func:`survpm.evaluate`."""
        from .metrics.evaluation import ModelEvaluator, _only_groups
        evaluator = ModelEvaluator(metrics, horizons=horizons, train=train, label=label, n_grid=n_grid, forecaster=self,
                                   risk_horizon=risk_horizon, rmst_horizon=rmst_horizon, km_horizon=km_horizon)
        _only_groups(evaluator, ('survival',), 'a Forecaster')
        return evaluator.evaluate(self.model, test)

    def survival(self, log, times, case_id=None):
        """S(t) = 1 − Σ_k F_k(t): таблица ``case_id, horizon, survival, cdf``."""
        X, source = self.features(log, case_id)
        return self._survival(X, times, source)

    def hazard(self, log, times, case_id=None):
        """Интенсивность исхода k на интервалах (a, b]: (F_k(b) − F_k(a)) / S(a) / (b − a).

        ``times`` — правые края, строго по возрастанию; первый интервал начинается в 0.
        Если S(a) = 0, интенсивность не определена (NaN). Таблица ``case_id, horizon, outcome, hazard``."""
        times = np.asarray(times, float)
        if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or (np.diff(np.r_[0., times]) <= 0).any():
            raise ValueError('hazard times must be strictly increasing and positive')
        edges = np.r_[0., times]
        X, source = self.features(log, case_id)
        table = self.incidence(X, edges, source)
        rows = []
        for cid in X.case_id:
            F = table.loc[table.case_id == cid].pivot(index='horizon', columns='outcome', values='cdf') \
                .reindex(index=edges, columns=self.terminals).to_numpy(float)
            S = 1 - F.sum(axis=1)
            for i, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
                for j, outcome in enumerate(self.terminals):
                    value = (F[i + 1, j] - F[i, j]) / S[i] / (right - left) if S[i] > 0 else np.nan
                    rows.append(dict(case_id=cid, horizon=right, outcome=outcome, hazard=value))
        return pd.DataFrame(rows, columns=['case_id', 'horizon', 'outcome', 'hazard'])

    def restricted_mean(self, X, horizon, log=None, n_grid=2000):
        """``(RMST, P(не завершён к horizon))`` для одной строки X; RMST = ∫₀ʰ S(t) dt (трапеции)."""
        grid = np.linspace(0., horizon, n_grid + 1)
        S = self._survival(X, grid, log).survival.to_numpy()
        return float(trapezoid(S, grid)), float(S[-1])

    def expected_time(self, log, horizon, case_id=None):
        """Ограниченное среднее время до любого терминала и доля незавершённых к ``horizon``:
        таблица ``case_id, restricted_mean_time, probability_unfinished``."""
        horizon = float(_times([horizon])[0])
        X, source = self.features(log, case_id)
        rows = []
        for i in range(len(X)):
            rmst, unfinished = self.restricted_mean(X.iloc[[i]].reset_index(drop=True), horizon, source)
            rows.append(dict(case_id=X.case_id.iloc[i], restricted_mean_time=rmst, probability_unfinished=unfinished))
        return pd.DataFrame(rows, columns=['case_id', 'restricted_mean_time', 'probability_unfinished'])


# --- общий помощник: шаги всех состояний при признаках строки ---------------------------------

def state_steps(model, selector, row, states):
    """Шаги и нормированные веса Selector для ``states`` при признаках строки ``row`` (elapsed = 0)."""
    X = pd.DataFrame([dict(features_of(row), case_id=s, state=s, elapsed=0.) for s in states])
    if not len(X):
        return [], []
    steps = selector.transform(X, model.predict(X, check_features=False))
    return steps, selector.weight_matrix(X, steps, model=model)


def _model_features_only(forecaster, data):
    """Встроенным прогнозам нужны только признаки модели: StreamData по умолчанию считает только их."""
    if data is None and isinstance(forecaster.data, DefaultStreamData):
        forecaster.data.features = selector_features(forecaster.selector,
                                                     getattr(forecaster.model, 'feature_columns', None))


def _warn_frozen(forecaster):
    """Предупреждение: формульный прогноз замораживает признаки, меняющиеся после переходов."""
    used = getattr(forecaster.model, 'history_features_used', None)
    if used:
        import warnings
        warnings.warn(f'{type(forecaster).__name__} keeps features {used} fixed after "now", but the model '
                      'recomputes them after every transition: long-horizon forecasts are biased. '
                      'Use SimulationForecaster (model.forecaster() does this).',
                      UserWarning, stacklevel=3)


# --- точное решение для экспоненциальных времён ------------------------------------------------

class MarkovForecaster(Forecaster):
    """Точный прогноз для экспоненциальных конкурирующих времён (марковская цепь).

    Q[s, d] = Λ_s · w_sd, где Λ_s — общая интенсивность выхода из s (из ``model.predict``),
    w_sd — веса Selector (по умолчанию p_sd, тогда Q — интенсивности модели); петли s → s
    в Q не входят (при отсутствии памяти не меняют состояние). Признаки
    зафиксированы на «сейчас», терминалы и тупики поглощающие. F_k(t) = [exp(Q t)]_{s,k},
    RMST = Σ_{j ∉ терминалов} [∫₀ʰ exp(Q t) dt]_{s,j}. Время в текущем состоянии не влияет.
    """
    uses_only_X = True

    def __init__(self, model, selector=None, data=None, **kw):
        super().__init__(model, selector, data, **kw)
        _model_features_only(self, data)
        _warn_frozen(self)

    def generator_matrix(self, row):
        """``(состояния, Q)`` при признаках строки ``row``."""
        states = list(self.model.network.states)
        if row['state'] not in states:
            raise ValueError(f"State {row['state']!r} is not in the model network")
        index = {s: i for i, s in enumerate(states)}
        inner = [s for s in states if s not in self.terminals]
        Q = np.zeros((len(states), len(states)))
        for s, step, w in zip(inner, *state_steps(self.model, self.selector, row, inner)):
            if step.empty:
                continue
            if step.rates is None:
                raise ValueError('MarkovForecaster needs an exponential step law; '
                                 'otherwise use GridForecaster or SimulationForecaster')
            if not np.isfinite(step.rates).all() or (step.rates < 0).any():
                raise ValueError('MarkovForecaster needs finite non-negative rates')
            for d, weight in zip(step.dst, w):
                if d != s:          # петля s → s не меняет состояние (нет памяти): в Q её нет
                    Q[index[s], index[d]] += step.total * weight
            Q[index[s], index[s]] = -Q[index[s]].sum()
        return states, Q

    def cumulative_incidence(self, X, times, **kw):
        # Q зависит только от признаков строки (не от объекта и состояния): одна матрица и одна
        # экспонента на группу одинаковых признаков, а не на каждую строку.
        times = np.asarray(times, float)
        terminals = list(self.terminals)
        cache, parts = {}, []
        used = getattr(self.model, 'feature_columns', None)
        if not builtin_rule(self.selector):
            used = None                  # свой Selector может смотреть на любые колонки X
        for _, row in X.iterrows():
            features = features_of(row)
            if used is not None:      # модель смотрит только на свои признаки
                features = {k: features.get(k) for k in used}
            key = tuple(sorted((k, repr(v)) for k, v in features.items()))
            if key not in cache:
                states, Q = self.generator_matrix(row)
                cols = [states.index(k) for k in terminals]
                cache[key] = (states, np.stack([expm(Q * t)[:, cols] for t in times]))
            states, P = cache[key]
            if row['state'] not in states:
                raise ValueError(f"State {row['state']!r} is not in the model network")
            parts.append((row['case_id'], P[:, states.index(row['state'])]))
        if not parts:
            return pd.DataFrame(columns=['case_id', 'horizon', 'outcome', 'cdf'])
        n_t, n_k = len(times), len(terminals)
        return pd.DataFrame(dict(
            case_id=np.repeat(np.array([c for c, _ in parts], dtype=object), n_t * n_k),
            horizon=np.tile(np.repeat(times, n_k), len(parts)),
            outcome=np.tile(np.array(terminals, dtype=object), n_t * len(parts)),
            cdf=np.clip(np.concatenate([p.ravel() for _, p in parts]), 0, 1)))

    def restricted_mean(self, X, horizon, log=None, n_grid=None):
        row = X.iloc[0]
        states, Q = self.generator_matrix(row)
        n, s = len(states), states.index(row['state'])
        block = np.zeros((2*n, 2*n))
        block[:n, :n], block[:n, n:] = Q, np.eye(n)
        integral = expm(block * horizon)[:n, n:][s]           # ∫₀ʰ exp(Q t) dt, строка s
        alive = [i for i, st in enumerate(states) if st not in self.terminals]
        P = expm(Q * horizon)[s]
        return float(integral[alive].sum()), float(np.clip(P[alive].sum(), 0, 1))


# --- уравнение марковского восстановления на сетке ---------------------------------------------

class GridForecaster(Forecaster):
    """Полумарковский прогноз на сетке для любого закона шага с ``time_cdf``.

    F_s(t) = Σ_d ∫₀ᵗ F_d(t − u) dG_sd(u), G_sd(u) = w_sd · P(T ≤ u | выход d), F_k = 1 в терминале k.
    На равномерной сетке из ``n_grid`` шагов до max(times): массы G по ячейкам точные, F_d
    внутри ячейки — линейно между её концами в средней точке ухода (её позиция считается по
    G внутри ячейки, поэтому быстрые переходы не портят ответ). Ошибка O(h²). Первое
    ожидание — при условии ``elapsed``, следующие — с нуля. Признаки зафиксированы на «сейчас».
    """
    uses_only_X = True

    def __init__(self, model, selector=None, data=None, n_grid=1000, **kw):
        super().__init__(model, selector, data, **kw)
        self.n_grid = int(n_grid)
        _model_features_only(self, data)
        _warn_frozen(self)

    # Точки внутри ячейки (доли h): сгущаются у начала, чтобы быстрые переходы считались верно.
    _SUB = np.r_[0., np.geomspace(1e-7, .1, 13), np.linspace(.2, 1., 9)]

    def _masses(self, steps, weights, grid, columns):
        """``(P, B)``: P[m, i, c] — вероятность уйти из i в c в ячейке m (m = 1..N, P[0] = 0),
        B[m, i, c] — средняя позиция ухода внутри ячейки в долях h (0 — начало, 1 — конец)."""
        h = grid[1] - grid[0]
        N = len(grid) - 1
        points = (grid[:-1, None] + h * self._SUB[None, :]).ravel()
        P = np.zeros((N + 1, len(steps), len(columns)))
        M = np.zeros_like(P)
        for i, (step, w) in enumerate(zip(steps, weights)):
            if step.empty:
                continue
            G = (w[:, None] * step.time_cdf(points)).reshape(len(step.dst), N, len(self._SUB))
            mass = G[:, :, -1] - G[:, :, 0]
            # ∫ (u − a)/h dG по ячейке [a, a + h] = G(b) − (1/h)∫ G du  (по частям)
            moment = G[:, :, -1] - trapezoid(G, self._SUB, axis=2)
            for d, m_, mo in zip(step.dst, mass, moment):
                P[1:, i, columns[d]] += m_
                M[1:, i, columns[d]] += mo
        B = np.divide(M, P, out=np.full_like(P, .5), where=P > 1e-300)
        return P, np.clip(B, 0., 1.)

    def cumulative_incidence(self, X, times, **kw):
        times = np.asarray(times, float)
        T = float(times.max())
        rows = []
        for _, row in X.iterrows():
            if row['state'] in self.terminals or T == 0:
                F = np.array([[float(row['state'] == k) for k in self.terminals]]*len(times))
            else:
                F = self._solve(row, T)
                grid = np.linspace(0., T, self.n_grid + 1)
                F = np.column_stack([np.interp(times, grid, F[:, j]) for j in range(len(self.terminals))])
            for t, values in zip(times, np.maximum.accumulate(np.clip(F, 0, 1), axis=0)):
                rows.extend(dict(case_id=row['case_id'], horizon=t, outcome=k, cdf=float(v))
                            for k, v in zip(self.terminals, values))
        return pd.DataFrame(rows)

    def _solve(self, row, T):
        # F(t_n) = CT(t_n) + Σ_m Pa[m] F(t_{n−m+1}) + Pb[m] F(t_{n−m}):
        # уход в ячейке m, F_d между концами ячейки — линейно по средней позиции ухода B.
        grid = np.linspace(0., T, self.n_grid + 1)
        inner = [s for s in self.model.network.states if s not in self.terminals]
        I, K, N = len(inner), len(self.terminals), self.n_grid
        columns = {s: i for i, s in enumerate(inner)}
        columns.update({k: I + j for j, k in enumerate(self.terminals)})
        steps, weights = state_steps(self.model, self.selector, row, inner)
        P, B = self._masses(steps, weights, grid, columns)
        Pa, Pb = (P * (1 - B))[:, :, :I], (P * B)[:, :, :I]
        CT = np.cumsum(P[:, :, I:], axis=0)
        F = np.zeros((N + 1, I, K))
        A = np.eye(I) - Pa[1]
        for n in range(1, N + 1):
            rhs = CT[n] + Pb[1] @ F[n - 1]
            if n >= 2:
                rhs = rhs + np.einsum('mij,mjk->ik', Pa[2:n + 1], F[n - 1:0:-1][:n - 1]) \
                          + np.einsum('mij,mjk->ik', Pb[2:n + 1], F[n - 2::-1][:n - 1])
            F[n] = np.linalg.solve(A, rhs)
        # первое ожидание — из самой строки (с её elapsed)
        start_x = pd.DataFrame([row])
        start_step = self.selector.transform(start_x, self.model.predict(start_x, check_features=False))
        start_w = self.selector.weight_matrix(start_x, start_step, model=self.model)
        P0, B0 = self._masses(start_step, start_w, grid, columns)
        Pa0, Pb0 = (P0 * (1 - B0))[:, 0, :I], (P0 * B0)[:, 0, :I]
        CT0 = np.cumsum(P0[:, 0, I:], axis=0)
        out = np.zeros((N + 1, K))
        for n in range(1, N + 1):
            out[n] = CT0[n] + np.einsum('mi,mik->k', Pa0[1:n + 1], F[n::-1][:n]) \
                            + np.einsum('mi,mik->k', Pb0[1:n + 1], F[n - 1::-1][:n])
        return out


# --- Монте-Карло ------------------------------------------------------------------------------

class SimulationForecaster(Forecaster):
    """Монте-Карло: F_k(t) — доля из ``n_paths`` путей, завершившихся в k не позже t.

    Пути строит :class:`~survpm.ModelGenerator` с тем же ``selector`` и ``data`` (признаки
    пересчитываются на каждом шаге пути; ``latent`` и ``measurements`` — скрытое состояние и замеры
    между событиями, как у генератора: тогда прогноз учитывает и будущую динамику признаков). Оценка несмещённая, стандартная ошибка
    √(F(1−F)/n) — колонка ``se``. Нужен журнал объекта, а не только X.
    """
    def __init__(self, model, n_paths=1000, seed=None, selector=None, data=None, latent=None,
                 measurements=None, max_steps=10_000, batch_size=None, **kw):
        if n_paths < 1:
            raise ValueError('n_paths must be positive')
        super().__init__(model, selector, data, **kw)
        self.latent, self.measurements = latent, measurements
        # Защита от «вечных» путей (петля с огромной интенсивностью до горизонта): путь,
        # сделавший max_steps переходов, останавливается и считается не дошедшим до терминала.
        self.max_steps = max_steps
        # Объекты считаются пакетами по batch_size (None — все сразу): для больших выборок ограничивает память.
        self.batch_size = batch_size
        _model_features_only(self, data)
        self.n_paths, self.seed = n_paths, seed
        self._cache = {}


    def generator(self):
        from .generation import ModelGenerator
        return ModelGenerator(self.model, self.selector, self.data, self.seed,
                              latent=getattr(self, 'latent', None), measurements=getattr(self, 'measurements', None))

    def paths(self, case_id, log, horizon):
        """``(duration, outcome)`` путей объекта: дни от «сейчас» до конца пути и терминал (или None)."""
        return self.paths_many([case_id], log, horizon)[case_id]

    def paths_many(self, case_ids, log, horizon):
        """Пути сразу для нескольких объектов — один прогон генератора на все ``n_paths × объекты``.

        ``{case_id: (duration, outcome)}``. Путь i каждого объекта получает тот же поток случайных
        чисел, что при отдельном прогоне, поэтому числа не зависят от того, сколько объектов
        считается вместе. Объект уже в терминале: время 0, исход — этот терминал.
        """
        if log is None:
            raise ValueError('SimulationForecaster: pass a log (log.cut(t)), not only X')
        case_ids = list(case_ids)
        key = (tuple(case_ids), float(horizon), id(log))
        if key in self._cache:
            return self._cache[key]
        part = log.select(case_ids)
        now = part.now
        current = DefaultStreamData.current(part).set_index('case_id').state
        result, todo = {}, []
        for cid in case_ids:
            if current.get(cid) in self.terminals:
                result[cid] = (np.zeros(self.n_paths), np.full(self.n_paths, current[cid], dtype=object))
            else:
                todo.append(cid)
        n = self.n_paths
        size = getattr(self, 'batch_size', None) or len(todo) or 1
        for first in range(0, len(todo), size):
            # пакетами по batch_size объектов: память ~ batch_size × n_paths путей; числа те же
            # (у каждого пути свой поток случайных чисел)
            batch = todo[first:first + size]
            out, ids, end = self._generate_paths(batch, part, horizon)
            obs = out.observation.set_index('case_id').loc[ids]
            last = out.events.groupby('case_id').activity.last().reindex(ids)
            duration = ((obs.end - end) / DAY).to_numpy(float)
            outcome = np.where(obs.event.to_numpy() == 1, last.to_numpy(), None)
            for k, cid in enumerate(batch):
                block = slice(k * n, (k + 1) * n)
                result[cid] = (duration[block], outcome[block])
        self._cache = {key: result}
        return result

    def _generate_paths(self, todo, part, horizon):
        """Один прогон генератора: ``n_paths`` копий каждого объекта ``todo`` от его ``end``.
        Ответ ``(журнал путей, id путей "k:i", Series id → исходный end)``."""
        n = self.n_paths
        path_of, source = {}, {}
        ids = []
        for k, cid in enumerate(todo):
            for i in range(n):
                pid = f'{k}:{i}'
                ids.append(pid)
                path_of[pid], source[pid] = i, cid
        copies = pd.DataFrame(dict(case_id=ids, _src=[source[p] for p in ids]))

        def rep(table):
            table = table.rename(columns={'case_id': '_src'})
            merged = copies.merge(table, on='_src', how='inner', sort=False)
            return merged.drop(columns='_src')
        ends = part.now.reindex(todo)
        events = part.events.loc[part.events.case_id.isin(todo)]
        events = events.loc[events.timestamp <= events.case_id.map(ends)]
        cases = part.cases.reindex([source[p] for p in ids])
        cases.index = pd.Index(ids, name='case_id')
        end = pd.Series([ends[source[p]] for p in ids], index=ids)
        paths = EventLog(rep(events), cases, rep(part.measurements), end,
                         pd.DataFrame(dict(case_id=ids, end=end.to_numpy(), event=0, reason='')), part.rules)
        generator = self.generator()
        generator.rng_key = path_of.__getitem__       # путь i — тот же поток, что при прогоне одного объекта
        max_steps = getattr(self, 'max_steps', None)
        out = generator.generate(paths, max_steps=max_steps, horizon=horizon)
        stopped = int((out.observation.reason == 'max_steps').sum())
        if stopped:
            import warnings
            warnings.warn(f'SimulationForecaster: {stopped} of {len(ids)} paths made max_steps={max_steps} '
                          'transitions before the horizon and were stopped (counted as not reaching a terminal); '
                          'the model probably has a very fast loop', UserWarning, stacklevel=3)
        return out, ids, end

    def visits(self, log, states, times, case_id=None):
        """Нетерминальные цели по путям: для каждого объекта, горизонта ``t`` (дни от «сейчас») и
        состояния ``s`` — ``p_enter`` = P(войти в s хотя бы раз к t) и ``expected_visits`` = ожидаемое
        число входов в s к t (входы после «сейчас»; текущее состояние не считается), ``se`` — стандартная
        ошибка ``p_enter``. Таблица ``case_id, horizon, state, p_enter, expected_visits, se``."""
        if not isinstance(log, EventLog):
            raise TypeError('visits(log, ...): an EventLog is required')
        if case_id is not None:
            log = log.select(list(case_id) if _many(case_id) else [case_id])
        states = [states] if isinstance(states, str) else list(states)
        times = np.sort(np.asarray(times, float))
        current = DefaultStreamData.current(log).set_index('case_id').state
        todo = [c for c in log.case_ids if current.get(c) not in self.terminals]
        rows = []
        pending = set(todo)
        for c in log.case_ids:
            if c not in pending:
                rows += [(c, t, s, 0., 0., 0.) for t in times for s in states]
        size = getattr(self, 'batch_size', None) or len(todo) or 1
        for first in range(0, len(todo), size):
            batch = todo[first:first + size]
            out, ids, end = self._generate_paths(batch, log, float(times.max()))
            ev = out.events.loc[out.events.timestamp > out.events.case_id.map(end)]
            ev = ev.assign(days=((ev.timestamp - ev.case_id.map(end)) / DAY).astype(float),
                           k=ev.case_id.str.split(':').str[0].astype(int))
            n = self.n_paths
            for k, c in enumerate(batch):
                part = ev.loc[ev.k == k]
                for s in states:
                    hits = part.loc[part.activity == s]
                    for t in times:
                        upto = hits.loc[hits.days <= t]
                        p = upto.case_id.nunique() / n
                        rows.append((c, float(t), s, p, len(upto) / n, float(np.sqrt(p * (1 - p) / n))))
        return pd.DataFrame(rows, columns=['case_id', 'horizon', 'state', 'p_enter', 'expected_visits', 'se'])

    def cumulative_incidence(self, X, times, log=None, **kw):
        times = np.asarray(times, float)
        many = self.paths_many(list(X.case_id), log, float(times.max()))
        rows = []
        for cid in X.case_id:
            duration, outcome = many[cid]
            for t in times:
                for k in self.terminals:
                    F = float(np.mean((outcome == k) & (duration <= t)))
                    rows.append(dict(case_id=cid, horizon=t, outcome=k, cdf=F,
                                     se=float(np.sqrt(F*(1-F)/len(duration)))))
        return pd.DataFrame(rows)

    def restricted_mean(self, X, horizon, log=None, n_grid=None):
        # По путям точно: среднее min(T, h), у незавершённых — h.
        duration, outcome = self.paths(X.case_id.iloc[0], log, horizon)
        completed = (outcome != None) & (duration <= horizon)  # noqa: E711
        return (float(np.mean(np.where(completed, duration, horizon))), float(np.mean(~completed)))
