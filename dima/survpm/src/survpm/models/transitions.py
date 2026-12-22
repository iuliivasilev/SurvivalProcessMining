"""Модель переходов: по одной модели времени на каждое ребро сети (:class:`PerEdge`).

Схема::

    ProcessModel ── network (какие рёбра есть)
                 └─ transitions = PerEdge(edge="weibull")      ← одна модель на все рёбра
                        ├─ encoder: FeatureEncoder (общий для всех рёбер)
                        └─ edges: {(src, dst): EdgeModel}     ← обученная модель каждого ребра

``fit(intervals, network, X)`` обучает для каждого ребра s → d свою копию модели по всем заходам
в s (событие — уход в d, остальное — цензура). ``predict(X)`` собирает из рёбер закон шага:

* все рёбра экспоненциальные → :class:`~survpm.steps.ExponentialStep` (точно, нужен MarkovForecaster);
* иначе → :class:`~survpm.steps.CompetingStep` (минимум времён рёбер, численно).

Своя модель переходов целиком — любой объект с ``fit(intervals, network, X)``,
``predict(X, network=None)`` и ``log_likelihood(intervals, X)`` (базовый класс :class:`TransitionModel`).
"""
from copy import deepcopy
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ..encoding import FeatureEncoder
from .edges import AutoEdge, EdgeModel, ExponentialEdge, edge_model, truncated_loglik


class TransitionModel(ABC):
    """Модель всех переходов сети — базовый класс. Обязательные методы — :meth:`fit`, :meth:`predict`,
    :meth:`log_likelihood`. Стандартная реализация — :class:`PerEdge`.

    Контракт:

    * ``fit(intervals, network, X=None) → обученная модель``. ``intervals`` — таблица
      :meth:`EventLog.intervals <survpm.EventLog.intervals>`: ``case_id, src, dst, enter, duration``
      (дни, > 0), ``observed`` (False — ожидание оборвано цензурой, ``dst`` пустой). ``X`` — признаки на
      входе в ``src`` с тем же индексом (или ``None``). Возвращает новый объект, ``self`` не меняет;
      цензурированные интервалы обязаны входить в правдоподобие как «не ушёл до ``duration``»;
    * ``predict(X, network=None) → list[StepDistribution]`` — по строке X (``state``, ``elapsed``,
      признаки) закон шага, как :meth:`StepModel.predict <survpm.StepModel.predict>`; терминал —
      :class:`~survpm.steps.EmptyStep`; пропущенный признак — не ошибка;
    * ``log_likelihood(intervals, X=None) → float`` — логарифм правдоподобия с цензурой (для NLL);
      ``-inf``, если наблюдение невозможно по модели.

    Необязательно: ``describe(src, dst) → str`` (подпись ребра на графе), ``feature_columns``.
    ``supports_entry = True`` — модель обучается на кусках между замерами (``time_varying=True``):
    в ``intervals`` есть колонка ``entry`` (дни от входа в ``src`` до начала куска), ``duration`` —
    длина куска, и вклад куска условный — при условии, что до ``entry`` выхода не было.
    Проверка: :func:`survpm.testing.check_transition_model`.
    """
    supports_entry = False

    @abstractmethod
    def fit(self, intervals, network, X=None):
        """Обучение; возвращает обученную модель."""

    @abstractmethod
    def predict(self, X, network=None):
        """Список :class:`~survpm.StepDistribution` по строкам X."""

    @abstractmethod
    def log_likelihood(self, intervals, X=None):
        """Логарифм правдоподобия интервалов с цензурой."""


def _entry(intervals):
    """Отсечение слева (дни от входа в состояние) у кусков ``time_varying``; None — обычные интервалы."""
    if 'entry' not in intervals.columns:
        return None
    e = intervals['entry'].to_numpy(float)
    return e if (e > 0).any() else None


def _check_intervals(intervals, network, X):
    durations = intervals.duration.to_numpy(float)
    if len(intervals) == 0 or not np.isfinite(durations).all() or (durations <= 0).any():
        raise ValueError('Durations must be positive and finite')
    edges = set(network.edges[['src', 'dst']].itertuples(index=False, name=None))
    observed = intervals.loc[intervals.observed, ['src', 'dst']].itertuples(index=False, name=None)
    if any(edge not in edges for edge in observed):
        raise ValueError('An observed transition is not in the network')
    if X is not None and not X.index.equals(intervals.index):
        raise ValueError('X index must match the intervals index')


class PerEdge(TransitionModel):
    """Независимые конкурирующие времена: своя :class:`~survpm.EdgeModel` на каждое ребро.

    ``edge`` — модель по умолчанию для всех рёбер: имя (``"exponential"``, ``"weibull"``,
    ``"lognormal"``, ``"gamma"``, ``"loglogistic"``, ``"auto"`` — своё семейство на каждом ребре по AIC,
    см. :class:`~survpm.AutoEdge`; своё через :func:`~survpm.register_edge_model`),
    класс или объект EdgeModel (копируется на каждое ребро). После ``fit`` с ``"auto"`` таблица
    выбора всех рёбер — :attr:`selection` (``src, dst, family, k, loglik, aic, bic, chosen``). ``overrides`` — другие модели для
    отдельных рёбер: ``{("A", "B"): "lognormal"}``. ``clip`` и ``log_features`` передаются в
    :class:`~survpm.encoding.FeatureEncoder`. ``fit`` возвращает новую обученную модель; обученные рёбра —
    словарь :attr:`edges`, подпись ребра — :meth:`describe`.
    """

    supports_entry = True        # рёбра без supports_entry (и не экспоненциальные) — ошибка в fit

    def __init__(self, edge='exponential', overrides=None, clip=True, log_features=()):
        self.edge = edge
        self.overrides = dict(overrides or {})
        self.clip, self.log_features = clip, list(log_features)
        self.encoder = None
        self.network = None
        self.edges = {}
        self.selection = None
        self._cache = {}

    # --- обучение -------------------------------------------------------------------------
    def _blank(self):
        return PerEdge(self.edge, self.overrides, self.clip, self.log_features)

    def _template(self, src, dst):
        spec = self.overrides.get((src, dst), self.edge)
        model = edge_model(spec)
        return deepcopy(model) if isinstance(spec, EdgeModel) else model

    def fit(self, intervals, network, X=None):
        _check_intervals(intervals, network, X)
        result = self._blank()
        result.network = network
        result.training = intervals.copy()
        result.training_X = X.copy() if X is not None else None
        if X is not None:
            result.encoder = FeatureEncoder(clip=self.clip, log_features=self.log_features).fit(X)
            Z = result.encoder.transform(X)
        else:
            Z = np.empty((len(intervals), 0))
        durations = intervals.duration.to_numpy(float)
        src, dst = intervals.src.to_numpy(), intervals.dst.to_numpy()
        observed = intervals.observed.to_numpy(bool)
        entry = _entry(intervals)
        rows, selection = [], []
        for s, d in network.edges[['src', 'dst']].itertuples(index=False, name=None):
            mask = src == s
            events = observed[mask] & (dst[mask] == d)
            template = result._template(s, d)
            if entry is None:
                model = template.fit(durations[mask], events.astype(float), Z[mask])
            elif getattr(template, 'supports_entry', False):
                e = entry[mask]
                model = template.fit(e + durations[mask], events.astype(float), Z[mask], entry=e)
            elif getattr(template, 'exponential', False):
                model = template.fit(durations[mask], events.astype(float), Z[mask])   # без памяти
            else:
                raise NotImplementedError(
                    f'{type(template).__name__} on edge {s} -> {d} cannot be fitted on pieces between '
                    'measurements (time_varying=True): it needs left truncation. Declare '
                    'supports_entry = True and accept fit(..., entry=...), or use time_varying=False.')
            if isinstance(model, AutoEdge):          # "auto": в edges — сама выбранная модель
                selection.append(model.table.assign(src=s, dst=d))
                model = model.best
            result.edges[s, d] = model
            rows.append(dict(src=s, dst=d, model=model.describe(), n_completed=int(events.sum()),
                             n_visits=int(mask.sum()), success=True,
                             status='ok' if events.any() else 'no_events'))
        result.diagnostics = pd.DataFrame(rows)
        columns = ['src', 'dst', 'family', 'k', 'loglik', 'aic', 'bic', 'chosen']
        result.selection = (pd.concat(selection, ignore_index=True)[columns] if selection
                            else pd.DataFrame(columns=columns))
        return result

    def update(self, intervals, X=None):
        """Дообучить на новых интервалах: ``fit`` на старых и новых вместе."""
        if not hasattr(self, 'training'):
            raise ValueError('Call fit before update')
        if (self.training_X is None) != (X is None):
            raise ValueError('Pass the same features as in fit')
        if X is not None:
            if not X.index.equals(intervals.index):
                raise ValueError('X index must match the intervals index')
            if list(X.columns) != list(self.training_X.columns):
                raise ValueError('X columns must match the features used in fit')
        data = pd.concat([self.training, intervals], ignore_index=True)
        frame = pd.concat([self.training_X, X], ignore_index=True) if X is not None else None
        return self.fit(data, self.network, frame)

    # --- признаки ---------------------------------------------------------------------------
    def encode(self, X):
        """Закодированные признаки строк X (``n × k``). Признака нет в X — пропуск (медиана + индикатор)."""
        if self.encoder is None:
            return np.empty((len(X), 0))
        return self.encoder.transform(X.reindex(columns=self.encoder.columns_))

    def _out(self, state, network=None):
        network = network if network is not None else self.network
        dst = network.outgoing(state) if network is not None else \
            [d for s, d in self.edges if s == state]
        return [d for d in dst if (state, d) in self.edges]

    # --- закон шага -----------------------------------------------------------------------------
    def predict(self, X, network=None, **kw):
        """Закон шага для каждой строки X (``state``, ``elapsed``, признаки): список шагов."""
        from ..steps import CompetingStep, EmptyStep, ExponentialStep
        from ..streamdata import frame
        X = frame(X)
        network = network if network is not None else self.network
        terminals = set(network.terminals) if network is not None else set()
        Z = self.encode(X)
        steps = [None] * len(X)
        if len(self._cache) > 50_000:
            self._cache.clear()
        for state, rows in X.groupby('state', sort=False).indices.items():
            dst = [] if state in terminals else self._out(state, network)
            if not dst:
                for i in rows:
                    steps[i] = EmptyStep()
                continue
            models = [self.edges[state, d] for d in dst]
            if all(m.exponential for m in models):
                rates = np.column_stack([m.rate(Z[rows]) for m in models])
                for i, r in zip(rows, rates):
                    steps[i] = ExponentialStep(dict(zip(dst, r)))
                continue
            for i in rows:
                elapsed = float(X.elapsed.iloc[i])
                key = (state, Z[i].tobytes(), elapsed)
                if key not in self._cache:
                    self._cache[key] = CompetingStep(dst, models, Z[i:i + 1], elapsed)
                steps[i] = self._cache[key]
        return steps

    def baseline_step(self, state):
        """Шаг из ``state`` для «среднего» объекта (все закодированные признаки = 0), elapsed = 0."""
        k = len(self.encoder.names_) if self.encoder is not None else 0
        from ..steps import CompetingStep, EmptyStep, ExponentialStep
        dst = [] if self.network is not None and state in self.network.terminals else self._out(state)
        if not dst:
            return EmptyStep()
        models = [self.edges[state, d] for d in dst]
        Z = np.zeros((1, k))
        if all(m.exponential for m in models):
            return ExponentialStep({d: float(m.rate(Z)[0]) for d, m in zip(dst, models)})
        return CompetingStep(dst, models, Z, 0.)

    def next_transition(self, state, X, history, rng, elapsed=0):
        """Розыгрыш ``(dst, dt)`` из ``state`` при признаках ``X`` (словарь) и прошедших ``elapsed`` днях."""
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError('elapsed must be finite and non-negative')
        row = dict(X or {}, state=state, elapsed=float(elapsed))
        return self.predict(pd.DataFrame([row]))[0].sample(rng)

    # --- правдоподобие ----------------------------------------------------------------------------
    def log_likelihood(self, intervals, X=None):
        """log L интервалов с цензурой: Σ по рёбрам вкладов моделей рёбер."""
        if self.encoder is not None and (X is None or not X.index.equals(intervals.index)):
            raise ValueError('Pass X indexed like the intervals')
        sources = {s for s, _ in self.edges}
        unknown = set(intervals.src) - sources
        if unknown:
            raise ValueError(f'Unknown source state: {sorted(unknown, key=str)[0]}')
        observed = intervals.observed.to_numpy(bool)
        src, dst = intervals.src.to_numpy(), intervals.dst.to_numpy()
        if any((s, d) not in self.edges for s, d in zip(src[observed], dst[observed])):
            return -np.inf
        Z = self.encode(X) if X is not None else np.empty((len(intervals), 0))
        durations = intervals.duration.to_numpy(float)
        entry = _entry(intervals)
        value = 0.
        for (s, d), model in self.edges.items():
            mask = src == s
            if mask.any() and entry is None:
                times = durations[mask]
                if model.discrete:
                    # При равенстве времён побеждает первое ребро (CompetingStep.sample).
                    # Проигравшее более позднее ребро могло сработать в тот же момент.
                    exits = self._out(s)
                    earlier = observed[mask] & np.isin(dst[mask], exits[:exits.index(d)])
                    times[earlier] = np.nextafter(times[earlier], -np.inf)
                value += model.log_likelihood(times, observed[mask] & (dst[mask] == d), Z[mask])
            elif mask.any():                     # куски между замерами: условно на дожитие до entry
                e = entry[mask]
                value += truncated_loglik(model, e + durations[mask], observed[mask] & (dst[mask] == d),
                                          Z[mask], e)
            if value == -np.inf:
                return -np.inf
        return float(value)

    # --- описание -------------------------------------------------------------------------------
    def describe(self, src, dst):
        """Подпись ребра: ``edges[(src, dst)].describe()``."""
        return self.edges[src, dst].describe()

    @property
    def exponential(self):
        """Все рёбра экспоненциальные (закон шага — :class:`~survpm.steps.ExponentialStep`)."""
        return bool(self.edges) and all(m.exponential for m in self.edges.values())

    @property
    def rates(self):
        """Базовые интенсивности экспоненциальных рёбер ``{(src, dst): λ}`` (при z = 0)."""
        k = len(self.encoder.names_) if self.encoder is not None else 0
        return {e: float(m.rate(np.zeros((1, k)))[0]) for e, m in self.edges.items() if m.exponential}

    @property
    def coefficients(self):
        """Коэффициенты признаков ``{(src, dst): β}`` у рёбер, где они есть."""
        return {e: m.coef for e, m in self.edges.items() if hasattr(m, 'coef')}

    def feature_effects(self):
        """Влияние признаков по рёбрам (см. :meth:`survpm.ProcessModel.feature_effects`)."""
        columns = ['src', 'dst', 'family', 'feature', 'sd', 'coef', 'time_ratio', 'effect']
        if self.encoder is None:
            return pd.DataFrame(columns=columns)
        names, sd = self.encoder.names_, self.encoder.std_
        rows = []
        for (src, dst), model in self.edges.items():
            coef = np.asarray(getattr(model, 'coef', np.zeros(0)), float)
            if not len(coef) or getattr(model, 'never', False) or getattr(model, 'base', 1.) == 0:
                continue
            family = 'exponential' if model.exponential else getattr(model, 'family', type(model).__name__)
            for name, b in zip(names, coef):
                ratio = float(np.exp(-b if model.exponential else b))
                rows.append(dict(src=src, dst=dst, family=family, feature=name, sd=float(sd[name]),
                                 coef=float(b), time_ratio=ratio,
                                 effect='slower' if ratio > 1 else 'faster' if ratio < 1 else 'none'))
        return pd.DataFrame(rows, columns=columns)

    def transition_parameters(self, state, X=None, history=None):
        """Интенсивности выходов из ``state`` (только экспоненциальные рёбра): словарь;
        для таблицы X — список словарей по строкам."""
        batch = isinstance(X, pd.DataFrame)
        frame = X if batch else pd.DataFrame([{} if X is None else X])
        # Таблица проверяется строго (все признаки обучения); строка-словарь — как контекст объекта:
        # признака нет — пропуск (медиана + индикатор).
        Z = self.encoder.transform(frame) if batch and self.encoder is not None else self.encode(frame)
        dst = self._out(state)
        if any(not self.edges[state, d].exponential for d in dst):
            raise NotImplementedError('Rates exist only for exponential edges; use predict')
        rates = np.column_stack([self.edges[state, d].rate(Z) for d in dst]) if dst else np.zeros((len(frame), 0))
        result = [dict(zip(dst, map(float, r))) for r in rates]
        return result if batch else result[0]


class ExponentialTransitionModel(PerEdge):
    """Экспоненциальные рёбра: λ_sd(z) = λ₀·exp(β·z) (log-rate регрессия, штраф ``l2``).

    Без признаков λ_sd = (число переходов s → d) / (суммарное время в s). ``rates`` —
    готовые интенсивности ``{(src, dst): λ}`` для модели без обучения (заданная истина).
    """
    def __init__(self, rates=None, l2=1., clip=True, log_features=()):
        if l2 < 0:
            raise ValueError('l2 must be non-negative')
        rates = dict(rates or {})
        if any(not np.isfinite(v) or v < 0 for v in rates.values()):
            raise ValueError('Rates must be finite and non-negative')
        super().__init__(ExponentialEdge(l2=l2), clip=clip, log_features=log_features)
        self.l2 = l2
        self.edges = {edge: ExponentialEdge(l2=l2, rate=rate) for edge, rate in rates.items()}

    def _blank(self):
        return ExponentialTransitionModel(l2=self.l2, clip=self.clip, log_features=self.log_features)


def register_transition_model(name, factory):
    """Своя модель переходов целиком по имени (тот же реестр, что у :func:`~survpm.register_edge_model`)."""
    from .edges import register_edge_model
    register_edge_model(name, factory)


def create_transition_model(name, **kwargs):
    """Модель переходов по имени: имя модели ребра даёт :class:`PerEdge` с ней на всех рёбрах
    (``"exponential"`` — :class:`ExponentialTransitionModel`), имя модели переходов — её саму."""
    from .edges import _EDGE_MODELS
    if name == 'exponential':
        return ExponentialTransitionModel(**kwargs)
    if name == 'per_edge':
        return PerEdge(**kwargs)
    try:
        factory = _EDGE_MODELS[name]
    except KeyError:
        raise ValueError(f'Unknown model: {name}; available {sorted(_EDGE_MODELS)}') from None
    if isinstance(factory, type) and issubclass(factory, EdgeModel):
        return PerEdge(name) if not kwargs else PerEdge(factory(**kwargs))
    obj = factory(**kwargs)
    return PerEdge(obj) if isinstance(obj, EdgeModel) else obj
