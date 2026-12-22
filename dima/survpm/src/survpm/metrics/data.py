"""Единый внутренний формат входных данных метрик и их строгая проверка.

* :class:`Outcomes` — наблюдённые исходы: ``durations`` (дни), ``events`` (1 — событие, 0 — цензура),
  необязательные ``case_ids``. Из журнала (:meth:`Outcomes.from_log`, время от первого события
  объекта) или из массивов (обычный survival-датасет).
* :class:`SurvivalPredictions` — прогноз: кривые ``S`` (объекты × ``times``) и/или скалярный риск
  ``risk`` (больше — событие раньше). Из таблицы ``case_id, horizon, survival``
  (:meth:`~SurvivalPredictions.from_frame`) или массивов. Строки сопоставляются с исходами только по
  ``case_id`` (:meth:`~SurvivalPredictions.aligned`), без молчаливого переупорядочивания.
* :class:`PetriNet` — сеть Петри PM4Py ``(net, im, fm)``; :class:`StochasticModel` — стохастический
  автомат для Ebi (у обычной сети Петри вероятностей нет).

Интерполяция кривых — линейная и только внутри сетки прогноза; до первого горизонта считается
S(0) = 1 (прогноз «от старта»). За последним горизонтом — ошибка, а не экстраполяция.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .core import IncompatibleInput, UndefinedMetric

TOL = 1e-9


def check_grid(values, what='horizons', min_points=1) -> np.ndarray:
    """Проверенная сетка времени: одномерный массив конечных неотрицательных значений, строго
    возрастающий (без повторов), не короче ``min_points``. Единая проверка для сетки прогнозов
    (``times``) и горизонтов оценки (``horizons``) во всех Evaluator, задачах и метриках времени.
    Нарушение — ``ValueError`` с причиной (сетка не сортируется и не чистится молча)."""
    grid = np.asarray(values, dtype=float)
    if grid.ndim == 0:
        grid = grid.reshape(1)
    if grid.ndim != 1:
        raise ValueError(f'{what} must be one-dimensional, got shape {grid.shape}')
    if len(grid) < min_points:
        raise ValueError(f'{what}: at least {min_points} point(s) needed, got {len(grid)}')
    if not np.isfinite(grid).all():
        raise ValueError(f'{what} contain NaN or infinite values')
    if (grid < 0).any():
        raise ValueError(f'{what} must be non-negative, got {grid[grid < 0][:3].tolist()}')
    step = np.diff(grid)
    if (step == 0).any():
        raise ValueError(f'{what} contain duplicates, e.g. {grid[1:][step == 0][:3].tolist()}: pass unique values')
    if (step < 0).any():
        raise ValueError(f'{what} must be strictly increasing (got {grid[:6].tolist()}…): sort them; the order '
                         'changes integrals such as IBS')
    return grid


def _risk_by_ids(risk, ids, what='risk'):
    """Риск ``pandas.Series`` (индекс — ``case_id``) в порядке ``ids``: по идентификаторам, не по
    позиции. Недостающие, лишние и повторяющиеся идентификаторы — ошибка."""
    index = _ids(risk.index, what)
    missing, extra = ids.difference(index), index.difference(ids)
    problems = []
    if len(missing):
        problems.append(f'no risk score for {len(missing)} objects, e.g. {list(map(str, missing[:3]))}')
    if len(extra):
        problems.append(f'{len(extra)} risk scores for unknown objects, e.g. {list(map(str, extra[:3]))}')
    if problems:
        text = '; '.join(problems)
        raise ValueError(f'{what} (a Series indexed by case_id): ' + text)
    return risk.to_numpy(float)[index.get_indexer(ids)]


def _ids(values, what):
    ids = pd.Index(np.asarray(values, dtype=object))
    if ids.hasnans:
        raise ValueError(f'{what}: case_ids contain missing values')
    dup = ids[ids.duplicated()]
    if len(dup):
        raise ValueError(f'{what}: duplicated case_ids, e.g. {list(map(str, dup[:3]))}')
    return ids


@dataclass(frozen=True, eq=False)
class Outcomes:
    """Исходы: ``durations`` ≥ 0 (дни), ``events`` ∈ {0, 1}, ``case_ids`` (уникальные) или ``None``."""
    durations: np.ndarray
    events: np.ndarray
    case_ids: pd.Index | None = None

    def __post_init__(self):
        d = np.asarray(self.durations, float)
        if d.ndim != 1:
            raise ValueError(f'durations must be one-dimensional, got shape {d.shape}')
        e = np.asarray(self.events)
        if e.shape != d.shape:
            raise ValueError(f'durations and events differ in length: {d.shape[0]} vs {e.shape[0] if e.ndim else 0}')
        if not np.isfinite(d).all():
            raise ValueError('durations contain NaN or infinite values')
        if (d < 0).any():
            raise ValueError('durations must be non-negative')
        if not np.isin(e, [0, 1, True, False]).all():
            raise ValueError('events must be 0/1 (1 = the event happened, 0 = censored)')
        object.__setattr__(self, 'durations', d)
        object.__setattr__(self, 'events', e.astype(bool))
        if self.case_ids is not None:
            ids = _ids(self.case_ids, 'outcomes')
            if len(ids) != len(d):
                raise ValueError(f'case_ids ({len(ids)}) and durations ({len(d)}) differ in length')
            object.__setattr__(self, 'case_ids', ids)

    def __len__(self):
        return len(self.durations)

    @classmethod
    def from_log(cls, log) -> 'Outcomes':
        """Исходы объектов журнала после ``prepare``: время от первого события до терминала или конца наблюдения."""
        from .common import outcomes
        if getattr(log, 'rules', None) is None:
            raise ValueError('Pass a log after prepare(rules)')
        oc = outcomes(log)
        return cls(oc.duration.to_numpy(float), oc.event.to_numpy(int), oc.case_id.to_numpy())

    @classmethod
    def coerce(cls, value, what='test') -> 'Outcomes':
        if value is None or isinstance(value, Outcomes):
            return value
        from ..eventlog import EventLog
        if isinstance(value, EventLog):
            return cls.from_log(value)
        if isinstance(value, pd.DataFrame) and {'duration', 'event'} <= set(value.columns):
            ids = value['case_id'].to_numpy() if 'case_id' in value else None
            return cls(value['duration'].to_numpy(float), value['event'].to_numpy(), ids)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            return cls(*value)
        raise TypeError(f'{what}: expected an EventLog, Outcomes, a (durations, events) pair or a table with '
                        f'duration/event columns, got {type(value).__name__}')

    def frame(self):
        return pd.DataFrame(dict(case_id=self.case_ids if self.case_ids is not None else np.arange(len(self)),
                                 duration=self.durations, event=self.events.astype(int)))


@dataclass(frozen=True, eq=False)
class SurvivalPredictions:
    """Прогноз выживания: ``S`` (n × len(times), S(t) = P(события ещё нет к t)) и/или ``risk`` (n;
    больше — событие раньше). ``case_ids`` — объект каждой строки (нужны при сопоставлении с журналом).

    Сопоставление риска: ``pandas.Series`` — по индексу (``case_id``), порядок строк не важен;
    массив без индекса — по позиции, в порядке строк ``S`` (или ``case_ids``)."""
    S: np.ndarray | None = None
    times: np.ndarray | None = None
    case_ids: pd.Index | None = None
    risk: np.ndarray | None = None

    def __post_init__(self):
        if self.S is None and self.risk is None:
            raise ValueError('Give survival curves S (with times) or risk scores')
        n = None
        if self.S is not None:
            S = np.asarray(self.S, float)
            if S.ndim != 2:
                raise ValueError(f'S must be two-dimensional (objects × times), got shape {S.shape}')
            if self.times is None:
                raise ValueError('times are required with survival curves S')
            t = check_grid(self.times, 'times (prediction grid)')
            if len(t) != S.shape[1]:
                raise ValueError(f'times ({t.shape}) must match the columns of S ({S.shape[1]})')
            if not np.isfinite(S).all():
                bad = int((~np.isfinite(S)).any(axis=1).sum())
                raise ValueError(f'S contains NaN or infinite values in {bad} rows')
            if (S < -TOL).any() or (S > 1 + TOL).any():
                raise ValueError(f'S must lie in [0, 1]; range is [{S.min():.6g}, {S.max():.6g}]')
            if S.shape[1] > 1 and (np.diff(S, axis=1) > 1e-7).any():
                bad = int((np.diff(S, axis=1) > 1e-7).any(axis=1).sum())
                raise ValueError(f'S must be non-increasing in time; {bad} rows increase')
            object.__setattr__(self, 'S', np.clip(S, 0., 1.))
            object.__setattr__(self, 'times', t)
            n = S.shape[0]
        if isinstance(self.risk, pd.Series):
            # Series сопоставляется по индексу (case_id), никогда по позиции
            if self.case_ids is not None:
                object.__setattr__(self, 'risk', _risk_by_ids(self.risk, _ids(self.case_ids, 'predictions')))
            elif self.S is None:
                object.__setattr__(self, 'case_ids', self.risk.index)
                object.__setattr__(self, 'risk', self.risk.to_numpy(float))
            else:
                raise ValueError('risk is a pandas Series (matched by its case_id index), but the curves have no '
                                 'case_ids: pass case_ids, or risk as an array in the row order of S')
        if self.risk is not None:
            r = np.asarray(self.risk, float)
            if r.ndim != 1:
                raise ValueError(f'risk must be one-dimensional, got shape {r.shape}')
            if not np.isfinite(r).all():
                raise ValueError('risk contains NaN or infinite values')
            if n is not None and len(r) != n:
                raise ValueError(f'risk ({len(r)}) and S ({n}) differ in length')
            object.__setattr__(self, 'risk', r)
            n = len(r) if n is None else n
        if self.case_ids is not None:
            ids = _ids(self.case_ids, 'predictions')
            if len(ids) != n:
                raise ValueError(f'case_ids ({len(ids)}) and predictions ({n}) differ in length')
            object.__setattr__(self, 'case_ids', ids)

    def __len__(self):
        return len(self.S) if self.S is not None else len(self.risk)

    @property
    def has_curves(self):
        return self.S is not None

    # --- построение ----------------------------------------------------------------------------
    @classmethod
    def from_frame(cls, table: pd.DataFrame) -> 'SurvivalPredictions':
        """Таблица ``case_id, horizon, survival``: у каждого объекта — одна и та же сетка горизонтов."""
        need = {'case_id', 'horizon', 'survival'}
        if not isinstance(table, pd.DataFrame) or not need <= set(table.columns):
            raise ValueError(f'A predictions table needs columns {sorted(need)}')
        dup = table.duplicated(['case_id', 'horizon'])
        if dup.any():
            example = table.loc[dup, ['case_id', 'horizon']].iloc[0].tolist()
            raise ValueError(f'Duplicated predictions for (case_id, horizon), e.g. {example}')
        wide = table.pivot(index='case_id', columns='horizon', values='survival')
        if wide.isna().any().any():
            rows = wide.index[wide.isna().any(axis=1)]
            raise ValueError(f'Missing predictions: {len(rows)} objects lack some horizons, e.g. '
                             f'{list(map(str, rows[:3]))} (every object needs the same horizons)')
        order = pd.unique(table['case_id'])
        wide = wide.reindex(order)
        return cls(wide.to_numpy(float), wide.columns.to_numpy(float), wide.index.to_numpy())

    @classmethod
    def coerce(cls, value, times=None, case_ids=None, risk=None) -> 'SurvivalPredictions':
        if isinstance(value, SurvivalPredictions):
            if times is not None or case_ids is not None:
                raise ValueError('times/case_ids are already inside SurvivalPredictions')
            if risk is not None:
                if value.risk is not None:
                    raise ValueError('risk is already inside SurvivalPredictions: do not pass risk= as well')
                return cls(value.S, value.times, value.case_ids, risk)   # Series — по case_id, массив — по строкам
            return value
        if isinstance(value, pd.DataFrame):
            if times is not None:
                raise ValueError('A predictions table carries its own horizons: do not pass times')
            out = cls.from_frame(value)
            if case_ids is not None:
                raise ValueError('A predictions table carries its own case_id column: do not pass case_ids')
            if risk is not None:
                out = cls(out.S, out.times, out.case_ids, risk)        # Series — по case_id, массив — по строкам
            return out
        if value is None and risk is None:
            raise ValueError('No predictions: pass curves (predictions=) or risk scores (risk=)')
        if isinstance(risk, pd.Series) and value is None and case_ids is not None:
            raise ValueError('risk= is a Series indexed by case_id: do not pass case_ids')
        return cls(None if value is None else np.asarray(value, float), times, case_ids,
                   risk if risk is None or isinstance(risk, pd.Series) else np.asarray(risk, float))

    # --- сопоставление и значения --------------------------------------------------------------
    def aligned(self, outcomes: Outcomes) -> 'SurvivalPredictions':
        """Строки в порядке ``outcomes`` по ``case_id``; лишние и недостающие объекты — ошибка."""
        if self.case_ids is None or outcomes.case_ids is None:
            if (self.case_ids is None) != (outcomes.case_ids is None):
                raise ValueError('Rows must be matched by case_id: give case_ids for the predictions '
                                 '(or use arrays durations/events without ids on both sides)')
            if len(self) != len(outcomes):
                raise ValueError(f'{len(self)} predictions for {len(outcomes)} observed outcomes')
            return self
        missing = outcomes.case_ids.difference(self.case_ids)
        extra = self.case_ids.difference(outcomes.case_ids)
        problems = []
        if len(missing):
            problems.append(f'no predictions for {len(missing)} test objects, e.g. {list(map(str, missing[:3]))}')
        if len(extra):
            problems.append(f'{len(extra)} predictions for objects not in the test set, e.g. '
                            f'{list(map(str, extra[:3]))}')
        if problems:
            text = '; '.join(problems)
            raise ValueError(text[0].upper() + text[1:])
        pos = self.case_ids.get_indexer(outcomes.case_ids)
        return SurvivalPredictions(None if self.S is None else self.S[pos], self.times, outcomes.case_ids,
                                   None if self.risk is None else self.risk[pos])

    def require_curves(self, name):
        if self.S is None:
            raise IncompatibleInput(f'{name!r} needs survival curves S(t); only risk scores were given')

    def at(self, horizons) -> np.ndarray:
        """S в точках ``horizons`` (n × len): линейно внутри сетки, S(0) = 1 до первого горизонта."""
        self.require_curves('survival')
        h = np.asarray(horizons, float)
        upper = self.times[-1]
        if (h > upper + TOL).any() or (h < 0).any():
            raise UndefinedMetric(f'horizons {h[(h > upper + TOL) | (h < 0)][:3].tolist()} lie outside the '
                                  f'prediction grid [0, {upper:g}]: no extrapolation')
        t, S = self.times, self.S
        if t[0] > 0:
            t, S = np.r_[0., t], np.c_[np.ones(len(S)), S]
        idx = np.clip(np.searchsorted(t, h, side='right') - 1, 0, len(t) - 1)
        nxt = np.clip(idx + 1, 0, len(t) - 1)
        span = np.where(nxt > idx, t[nxt] - t[idx], 1.)
        w = np.where(nxt > idx, (h - t[idx]) / span, 0.)
        return S[:, idx] * (1 - w) + S[:, nxt] * w

    def at_each(self, horizons) -> np.ndarray:
        """S_i(h_i): своя точка для каждой строки (те же правила интерполяции, что у :meth:`at`)."""
        self.require_curves('survival')
        h = np.asarray(horizons, float)
        if h.shape != (len(self),):
            raise ValueError(f'one horizon per row is required: {h.shape} for {len(self)} rows')
        upper = self.times[-1]
        if (h > upper + TOL).any() or (h < 0).any():
            raise UndefinedMetric(f'{int(((h > upper + TOL) | (h < 0)).sum())} observed times lie outside the '
                                  f'prediction grid [0, {upper:g}]: no extrapolation')
        t, S = self.times, self.S
        if t[0] > 0:
            t, S = np.r_[0., t], np.c_[np.ones(len(S)), S]
        idx = np.clip(np.searchsorted(t, h, side='right') - 1, 0, len(t) - 1)
        nxt = np.clip(idx + 1, 0, len(t) - 1)
        span = np.where(nxt > idx, t[nxt] - t[idx], 1.)
        w = np.where(nxt > idx, (h - t[idx]) / span, 0.)
        rows = np.arange(len(S))
        return S[rows, idx] * (1 - w) + S[rows, nxt] * w

    def risk_scores(self, horizon=None, rmst_horizon=None) -> np.ndarray:
        """Риск для C-index (больше — событие раньше).

        * ``risk``, если он дан и не задан ``horizon``;
        * ``horizon`` (горизонт риска) — ``1 − S(horizon)``;
        * иначе −RMST = −∫₀^τ S(t) dt, τ = ``rmst_horizon`` (по умолчанию — конец сетки прогноза).
          У сравниваемых моделей τ должен быть общим (:meth:`SurvivalEvaluator.compare` выбирает общий)."""
        if horizon is not None and rmst_horizon is not None:
            raise ValueError('Give either a risk horizon (1 - S(h)) or an RMST horizon, not both')
        if horizon is None and rmst_horizon is None and self.risk is not None:
            return self.risk
        self.require_curves('c_index')
        if horizon is not None:
            return 1 - self.at([horizon])[:, 0]
        return -self.rmst(rmst_horizon)

    def rmst(self, tau=None) -> np.ndarray:
        """RMST_i(τ) = ∫₀^τ S_i(t) dt (линейная интерполяция, S(0) = 1); τ — внутри сетки прогноза."""
        self.require_curves('rmst')
        from .._compat import trapezoid
        tau = float(self.times[-1] if tau is None else tau)
        if tau <= 0:
            raise ValueError(f'RMST horizon must be positive, got {tau:g}')
        if tau > self.times[-1] + TOL:
            raise UndefinedMetric(f'RMST horizon {tau:g} is beyond the prediction grid (ends at '
                                  f'{self.times[-1]:g}): no extrapolation')
        t = np.unique(np.r_[0., self.times[self.times < tau], tau])
        return trapezoid(self.at(t), t, axis=1)

    def frame(self):
        if self.S is None:
            raise IncompatibleInput('No curves to tabulate')
        ids = self.case_ids if self.case_ids is not None else np.arange(len(self))
        return pd.DataFrame(dict(case_id=np.repeat(np.asarray(ids, dtype=object), len(self.times)),
                                 horizon=np.tile(self.times, len(self)), survival=self.S.ravel()))


@dataclass(frozen=True)
class PetriNet:
    """Сеть Петри PM4Py: ``net``, начальная ``im`` и финальная ``fm`` маркировки."""
    net: Any
    im: Any
    fm: Any

    @classmethod
    def coerce(cls, value) -> 'PetriNet':
        if isinstance(value, PetriNet):
            return value
        if isinstance(value, tuple) and len(value) == 3:
            net = value[0]
            if not (hasattr(net, 'places') and hasattr(net, 'transitions')):
                raise TypeError('A Petri net tuple must be (net, initial_marking, final_marking) from PM4Py')
            return cls(*value)
        raise IncompatibleInput(f'Expected a Petri net (net, im, fm), got {type(value).__name__}')

    def __iter__(self):
        return iter((self.net, self.im, self.fm))


class StochasticModel:
    """Стохастический автомат для метрик Ebi. ``source`` — объект с ``to_sdfa(censoring, digits)``
    (например :class:`~survpm.ProcessModel`) или готовый текст SDFA Ebi."""

    def __init__(self, source):
        if isinstance(source, tuple):
            raise IncompatibleInput('A Petri net (net, im, fm) has no transition probabilities: stochastic metrics '
                                    'need a stochastic model (ProcessModel or SDFA text)')
        if not (isinstance(source, str) or callable(getattr(source, 'to_sdfa', None))):
            raise IncompatibleInput(f'Expected an object with to_sdfa() or SDFA text, got {type(source).__name__}')
        self.source = source

    @classmethod
    def coerce(cls, value):
        return value if isinstance(value, StochasticModel) else cls(value)

    def sdfa(self, censoring=True, digits=3):
        if isinstance(self.source, str):
            return self.source
        return self.source.to_sdfa(censoring, digits)


__all__ = ['Outcomes', 'SurvivalPredictions', 'PetriNet', 'StochasticModel', 'check_grid']
