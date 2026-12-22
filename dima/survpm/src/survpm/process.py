"""Композиция структуры и заменяемой модели переходов."""
from copy import copy, deepcopy
from inspect import signature

import numpy as np

import pandas as pd

from .eventlog import EventLog
from .log import prepare, intervals
from .models.edges import EdgeModel, ParametricEdge
from .models.transitions import ExponentialTransitionModel, PerEdge
from .models.features import DefaultHistoryFeatures
from .steps import StepModel


def entry_features(log, events, iv, builder, columns):
    """Признаки X на входе в src для каждого интервала (индекс как у ``iv``).

    Если у builder есть векторный ``transform_intervals`` (DefaultHistoryFeatures), признаки
    считаются одним проходом; иначе — ``transform`` по префиксу истории каждого интервала.
    """
    columns = list(columns)
    vectorized = getattr(builder, 'transform_intervals', None)
    if vectorized is not None:
        X = vectorized(log, events, iv)
        if X is not None:
            unknown = [c for c in columns if c not in X.columns]
            if unknown:
                raise KeyError(f'Features not in the log: {unknown}')
            return X[columns]
    # Один timestamp может соответствовать нескольким упорядоченным входам.
    groups = {case: group for case, group in events.groupby('case_id', sort=False)}
    measurements = {case: group for case, group in log.measurements.groupby('case_id', sort=False)}
    empty = log.measurements.iloc[:0]
    positions, rows = {}, []
    for row in iv.itertuples():
        pos = positions.get(row.case_id, 0)
        prefix = groups[row.case_id].iloc[:pos+1]
        positions[row.case_id] = pos+1
        case_measures = measurements.get(row.case_id, empty)
        measures = case_measures.loc[case_measures.timestamp <= row.enter]
        if '_order' in measures and '_order' in prefix:
            measures = measures.loc[(measures.timestamp < row.enter) |
                                    (measures['_order'].fillna(-1) <= prefix['_order'].iloc[-1])]
        view = EventLog(prefix, log.cases.reindex([row.case_id]), measures,
                        pd.Series({row.case_id: row.enter}))
        rows.append(builder.transform(view, row.case_id, row.enter)['X'])
    return pd.DataFrame(rows, index=iv.index)[columns]


def time_varying_pieces(log, iv, X):
    """Интервалы, разрезанные в моменты замеров (:func:`survpm.features.split`), и признаки кусков.

    Кусок ``(t0, t1]`` несёт замеры на свой начальный момент; статические признаки и признаки
    истории — как на входе в состояние. Только последний кусок наблюдаемого интервала —
    событие, остальные — цензура. Колонка ``interval`` — индекс исходного интервала.
    """
    from .features import split
    dynamic = list(log.dynamic)
    pieces = split(iv, log, dynamic or None)
    if X is None:
        X_pieces = None
    else:
        X_pieces = X.loc[pieces.interval].reset_index(drop=True)
        for column in X_pieces.columns:
            base = column.rsplit('_', 1)[0] if column.endswith(('_age', '_n')) else column
            if base in dynamic and column in pieces.columns:
                X_pieces[column] = pieces[column].to_numpy()
    min_duration = (log.rules or {}).get('min_duration', 1 / 1440)
    frame = pd.DataFrame(dict(case_id=pieces.case_id, src=pieces.src, dst=pieces.dst,
                              duration=(pieces.t1 - pieces.t0).astype(float).clip(lower=min_duration),
                              observed=pieces.observed.astype(bool), reason=pieces.reason,
                              enter=pieces.start, interval=pieces.interval,
                              entry=pieces.t0.astype(float).to_numpy()))
    return frame, X_pieces


def _defined_in(cls, name):
    return next((i for i, c in enumerate(cls.__mro__) if name in vars(c)), None)


def _uses_predict(transitions):
    """Закон шага из ``transitions.predict``; если подкласс переопределил только
    ``next_transition``, шаг — розыгрыш этого метода (:class:`~survpm.steps.SampledStep`)."""
    cls = type(transitions)
    own, draw = _defined_in(cls, 'predict'), _defined_in(cls, 'next_transition')
    return own is not None and (draw is None or own <= draw)


def _transitions(spec):
    """Модель переходов из ``ProcessModel(transitions=...)``: объект, имя модели ребра, класс или
    объект :class:`~survpm.EdgeModel` (тогда — :class:`~survpm.PerEdge` с этой моделью на всех рёбрах)."""
    if spec is None or spec == 'exponential':
        return ExponentialTransitionModel()
    if isinstance(spec, str):
        from .models.transitions import create_transition_model
        return create_transition_model(spec)
    if isinstance(spec, EdgeModel) or (isinstance(spec, type) and issubclass(spec, EdgeModel)):
        if spec is ParametricEdge:
            raise TypeError('ParametricEdge needs a family: ParametricEdge("weibull") or WeibullEdge')
        return PerEdge(spec)
    return spec


class ProcessModel(StepModel):
    """Сеть + модель переходов + признаки истории.

    ``network=None`` — сеть строится в :meth:`fit` как DFG по журналу (``starts``/``terminals``
    из ``log.rules``). ``transitions`` — модель переходов: по умолчанию экспоненциальные рёбра;
    имя (``"weibull"``), класс или объект :class:`~survpm.EdgeModel` — эта модель на всех рёбрах
    (:class:`~survpm.PerEdge`); или своя модель с ``fit/predict/log_likelihood``.

    После ``fit``: закон шага (:meth:`predict`), таблица рёбер (:meth:`edges_table`), NLL
    (:meth:`nll`), прогноз (:meth:`forecaster`), оценка (:meth:`evaluate`), сеть Петри (:meth:`to_pm4py`), рисунки
    (:meth:`plot`), сохранение (:meth:`save`/:meth:`load`).
    """
    def __init__(self, network=None, transitions=None, history_features=None):
        self.network = network
        self.transitions = _transitions(transitions)
        self.history_features = history_features if history_features is not None else DefaultHistoryFeatures()

    def fit(self, log, features=None, use_censoring=True, time_varying=False):
        """Обучение по журналу (``EventLog`` после ``prepare`` или таблица ``case_id, activity, timestamp``).

        ``features`` — признаки на входе в состояние (колонки журнала и истории);
        ``use_censoring=False`` — наивная оценка только по завершённым ожиданиям;
        ``time_varying=True`` — замеры меняются и внутри пребывания в состоянии: интервал режется
        в моменты замеров, у каждого куска свои признаки; вклад куска условный (отсечение слева: до
        начала куска выхода не было), поэтому годятся и неэкспоненциальные рёбра с
        ``supports_entry`` (все готовые семейства); прогноз и генерация тогда берут последние
        замеры на «сейчас».

        Контракт: исходная модель не меняется; ``transitions`` и ``history_features`` обучаются на
        глубоких копиях, поэтому повторные вызовы ``fit`` независимы.
        """
        if self.network is None:
            if not isinstance(log, EventLog):
                raise ValueError('Without a network pass an EventLog after prepare(rules): the network is discovered from it')
            from .discovery import discover
            self = copy(self)
            self.network = discover(log)
        if isinstance(log, EventLog):
            rules = dict(log.rules or {}, starts=self.network.starts, terminals=self.network.terminals)
            train_log = log.prepare(rules)
            events, iv = train_log.events, train_log.intervals()
        else:
            events, cases = prepare(log, self.network.starts, self.network.terminals)
            iv = intervals(events, cases)
            train_log = EventLog(events, pd.DataFrame(index=cases.case_id),
                                 pd.DataFrame(columns=['case_id', 'timestamp', 'feature', 'value']),
                                 observation=cases[['case_id', 'end', 'event', 'reason']],
                                 rules=dict(starts=self.network.starts, terminals=self.network.terminals))
        # Компоненты обучаются на независимых копиях: своя модель, которая меняет self в fit,
        # не переносит состояние между вызовами (например, между фолдами кросс-валидации).
        builder = deepcopy(self.history_features).fit(train_log)
        X = None
        if features:
            if not isinstance(log, EventLog):
                raise ValueError('Features require an EventLog')
            X = entry_features(train_log, events, iv, builder, features)
        if time_varying and not features:
            raise ValueError('time_varying=True requires features: pass features=[...]')
        if (time_varying and not getattr(self.transitions, 'supports_entry', False)
                and not getattr(self.transitions, 'exponential', False)):
            raise NotImplementedError(f'{type(self.transitions).__name__} does not support time_varying=True: '
                                      'it needs left-truncated pieces (supports_entry = True)')
        if not use_censoring:
            iv = iv.loc[iv.observed]
            X = X.loc[iv.index] if X is not None else None
        result = copy(self)
        result.train_log = deepcopy(train_log)
        result.rules = dict(train_log.rules or {})
        result.training_intervals = iv.copy()
        result.feature_columns = list(features or [])
        result.time_varying = bool(time_varying)
        result.features_at = 'now' if time_varying else 'entry'
        result.history_features = builder
        data, X_fit = (time_varying_pieces(train_log, iv, X) if time_varying else (iv, X))
        result.transitions = deepcopy(self.transitions).fit(data, self.network, X_fit)
        return result

    @property
    def fitted(self):
        return hasattr(self, 'train_log') or getattr(self, '_fitted', False)

    def __repr__(self):
        edges = len(self.network.edges) if self.network is not None else '?'
        states = len(self.network.states) if self.network is not None else '?'
        name = type(self.transitions).__name__
        edge = getattr(self.transitions, 'edge', None)
        if edge is not None and not isinstance(self.transitions, ExponentialTransitionModel):
            name += f'({edge if isinstance(edge, str) else getattr(edge, "__name__", type(edge).__name__)})'
        parts = [f'states={states}', f'edges={edges}', f'transitions={name}']
        if getattr(self, 'feature_columns', None):
            parts.append(f'features={self.feature_columns}' + (', time-varying'
                                                              if getattr(self, 'time_varying', False) else ''))
        parts.append('fitted' if self.fitted else 'not fitted')
        return f'ProcessModel({", ".join(parts)})'

    def summary(self):
        """Короткая сводка по рёбрам: ``src, dst, model, n_completed, p, mean_days`` (+ ``family``
        у ``transitions="auto"``), по убыванию p внутри состояния."""
        table = self.edges_table()
        selection = getattr(self.transitions, 'selection', None)
        if selection is not None and len(selection):
            chosen = selection.loc[selection.chosen, ['src', 'dst', 'family']]
            table = table.merge(chosen, on=['src', 'dst'], how='left')
        columns = [c for c in ['src', 'dst', 'family', 'model', 'n_completed', 'p', 'mean_days'] if c in table]
        return table[columns].sort_values(['src', 'p'], ascending=[True, False]).reset_index(drop=True)

    def feature_effects(self):
        """Влияние признаков по рёбрам: ``src, dst, feature, coef, time_ratio, effect``.

        ``time_ratio`` — во сколько раз меняется время по ребру при росте закодированного признака
        на 1 (одно стандартное отклонение train; для категории — 0 → 1): у экспоненты
        exp(−β) (λ = λ₀·exp(β·z)), у остальных семейств exp(β) (масштаб времени exp(b₀ + β·z)).
        ``effect`` — «дольше» (> 1) или «быстрее» (< 1). Рёбра без переходов не показываются.
        """
        return self.transitions.feature_effects()

    # --- закон шага -----------------------------------------------------------------------------
    def predict(self, X, **kw):
        """Закон одного шага для каждой строки X: список :class:`~survpm.steps.StepDistribution`.

        X — таблица (или словарь для одной строки) с колонками ``state``, ``elapsed`` (по
        умолчанию 0) и признаками. Шаг строит модель переходов (``transitions.predict``).
        Своя модель только с ``next_transition(state, X, history, rng, elapsed)`` даёт
        :class:`~survpm.steps.SampledStep` (только розыгрыш; ``history`` — входы объекта в
        состояния по журналу ``log``, если он передан).
        """
        from .steps import EmptyStep, SampledStep
        from .streamdata import frame, features_of
        X = frame(X)
        log = kw.pop('log', None)
        if kw.pop('check_features', True):
            self._check_features(X)
        if _uses_predict(self.transitions):
            return self.transitions.predict(X, network=self.network)
        steps = [None]*len(X)
        terminals = set(self.network.terminals)
        for i in range(len(X)):
            state = X.state.iloc[i]
            if state in terminals or not self.network.outgoing(state):
                steps[i] = EmptyStep()
                continue
            features, elapsed = features_of(X.loc[i]), float(X.loc[i, 'elapsed'])
            history = _visits(log, X.loc[i, 'case_id'], features) if log is not None and 'case_id' in X else []

            def draw(rng, state=state, features=features, elapsed=elapsed, history=history):
                dst, dt = self.next_transition(state, features, history, rng, elapsed=elapsed)
                return (None, np.inf) if dst is None else (dst, dt)
            steps[i] = SampledStep(draw, self.network.outgoing(state))
        return steps

    def _check_features(self, X):
        """Предупреждение, если признаки X не совпадают с признаками обучения."""
        import warnings
        from .streamdata import RESERVED
        given = [c for c in X.columns if c not in RESERVED]
        trained = list(getattr(self, 'feature_columns', []) or [])
        if not self.fitted:
            return
        if not trained and given:
            warnings.warn(f'Model was fitted without features: columns {given} are ignored. '
                          'To use them, fit(log, features=[...])', UserWarning, stacklevel=3)
        elif trained:
            missing = [c for c in trained if c not in X.columns]
            if missing:
                warnings.warn(f'Features {missing} missing in X: training median used', UserWarning,
                              stacklevel=3)

    def transition_parameters(self, state, X=None, history=None):
        return self.transitions.transition_parameters(state, X, history)

    def next_transition(self, state, X, history, rng, elapsed=0):
        """Розыгрыш ``(dst, dt)`` после ``elapsed`` дней в ``state``.

        Модель без поддержки ``elapsed`` работает только на входе (elapsed = 0).
        """
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError('elapsed must be finite and non-negative')
        method = self.transitions.next_transition
        if elapsed == 0:
            return method(state, X, history, rng)
        try:
            signature(method).bind(state, X, history, rng, elapsed=elapsed)
        except TypeError:
            raise NotImplementedError('Transition model does not support elapsed') from None
        return method(state, X, history, rng, elapsed=elapsed)

    def _baseline(self, state):
        if hasattr(self.transitions, 'baseline_step'):
            return self.transitions.baseline_step(state)
        return self.predict({'state': state}, check_features=False)[0]

    @property
    def exponential(self):
        """Все рёбра экспоненциальные: доступен точный :class:`~survpm.MarkovForecaster`."""
        return bool(getattr(self.transitions, 'exponential', False))

    @property
    def history_features_used(self):
        """Признаки модели, которые меняются после каждого перехода (их пересчитывают на входе в
        новое состояние): признаки истории (``history_visits``, ``history_elapsed_days``, свои
        построителя истории) и возраст замеров ``*_age``. Статические признаки и значения замеров
        сюда не входят: формульные прогнозы считают их неизменными после «сейчас»."""
        columns = list(getattr(self, 'feature_columns', None) or [])
        log = getattr(self, 'train_log', None)
        if log is None and '_history_features_used' in self.__dict__:
            return list(self._history_features_used)    # модель без данных (save(keep_data=False))
        static = set(log.static) if log is not None else set()
        dynamic = set(log.dynamic) if log is not None else set()
        fixed = static | dynamic | {f'{d}_n' for d in dynamic}
        if log is None:     # модель без обучающих данных: по именам
            return [c for c in columns if c.startswith('history_') or c.endswith('_age')]
        return [c for c in columns if c not in fixed]

    def forecaster(self, **kw):
        """Подходящий прогноз: Markov для экспоненциальных рёбер, иначе Grid.

        Если модель использует признаки, меняющиеся после переходов (:attr:`history_features_used`),
        формульные прогнозы их «замораживают» и ошибаются; тогда возвращается
        :class:`~survpm.SimulationForecaster` (``n_paths`` по умолчанию 200, ``seed`` 0), который
        пересчитывает признаки на каждом шаге пути.
        """
        from .forecasting import GridForecaster, MarkovForecaster, SimulationForecaster
        if self.history_features_used:
            kw.setdefault('n_paths', 200)
            kw.setdefault('seed', 0)
            return SimulationForecaster(self, **kw)
        return (MarkovForecaster if self.exponential else GridForecaster)(self, **kw)

    # --- таблицы --------------------------------------------------------------------------------
    def edges_table(self, selector=None):
        """Рёбра: модель (``model``), счётчики обучения, ``rate`` (у экспоненты), ``p`` и ``mean_days``.

        ``p`` — вероятность выхода по ребру, ``mean_days`` — среднее время ожидания при уходе по
        нему; обе для «среднего» объекта (закодированные признаки = 0), с конкуренцией рёбер.
        ``selector`` — правило выбора (:class:`~survpm.Selector`): ``p`` и ``mean_days`` с учётом
        правила и его запретов; у запрещённого ребра ``p = 0``.
        """
        training = getattr(self, 'training_intervals', None)
        diagnostics = getattr(self.transitions, 'diagnostics', None)
        counts = (diagnostics.set_index(['src', 'dst'])[['n_completed', 'n_visits']].to_dict('index')
                  if training is None and diagnostics is not None and len(diagnostics) else {})
        edges = getattr(self.transitions, 'edges', {})
        rows = []
        for src in self.network.edges.src.drop_duplicates():
            step = self._baseline(src)
            p = dict(zip(step.dst, step.p))
            if selector is not None:
                X = pd.DataFrame([dict(case_id=src, state=src, elapsed=0.)])
                step, = selector.transform(X, [step])
                p = dict(zip(step.dst, selector.weight_matrix(X, [step], model=self)[0]))
            group = training.loc[training.src == src] if training is not None else None
            for dst in self.network.outgoing(src):
                model = edges.get((src, dst))
                j = step.dst.index(dst) if dst in step.dst else None
                stored = counts.get((src, dst), {})
                completed = int((group.observed & (group.dst == dst)).sum()) if group is not None \
                    else int(stored.get('n_completed', 0))
                visits = len(group) if group is not None else int(stored.get('n_visits', 0))
                rows.append(dict(src=src, dst=dst, model=model.describe() if model is not None else '',
                                 n_completed=completed, n_visits=visits,
                                 rate=float(step.rates[j]) if step.rates is not None and j is not None else np.nan,
                                 p=float(p.get(dst, 0.)),
                                 mean_days=step.mean_time(j) if j is not None and p.get(dst, 0) > 0 else np.inf))
        return pd.DataFrame(rows, columns=['src', 'dst', 'model', 'n_completed', 'n_visits', 'rate', 'p', 'mean_days'])

    def repeat_table(self):
        """Вероятность повтора состояния (по вероятностям выходов p «среднего» объекта, без времени).

        ``p_immediate`` — следующее состояние то же (петля ``s → s``); ``p_return`` — состояние ещё
        встретится до терминала; ``expected_visits`` — среднее число заходов, ``1 / (1 − p_return)``.
        """
        states = list(self.network.states)
        terminals = set(self.network.terminals)
        index = {s: i for i, s in enumerate(states)}
        P = np.zeros((len(states), len(states)))
        for s in states:
            if s in terminals:
                continue
            step = self._baseline(s)
            for d, p in zip(step.dst, step.p):
                P[index[s], index[d]] += p
        rows = []
        for s in states:
            if s in terminals or not self.network.outgoing(s):
                continue
            i = index[s]
            free = [j for j in range(len(states)) if j != i and states[j] not in terminals]
            h = np.zeros(len(states))
            h[i] = 1.
            h[free] = np.linalg.lstsq(np.eye(len(free)) - P[np.ix_(free, free)], P[free, i], rcond=None)[0]
            p_return = float(P[i] @ h)
            rows.append(dict(state=s, p_immediate=P[i, i], p_return=p_return,
                             expected_visits=1 / (1 - p_return) if p_return < 1 else np.inf))
        return pd.DataFrame(rows, columns=['state', 'p_immediate', 'p_return', 'expected_visits'])

    # --- правдоподобие и метрики ----------------------------------------------------------------
    def _prepared(self, log, pieces=True):
        """Журнал по правилам модели и его интервалы (+ признаки на входе).

        У модели с ``time_varying`` при ``pieces=True`` интервалы разрезаны в моменты замеров.
        """
        if isinstance(log, EventLog):
            own = getattr(self, 'rules', None) or getattr(getattr(self, 'train_log', None), 'rules', None)
            rules = dict(own or log.rules or {},
                         starts=self.network.starts, terminals=self.network.terminals)
            log = log.prepare(rules)
            events, iv = log.events, log.intervals()
        else:
            events, cases = prepare(log, self.network.starts, self.network.terminals)
            iv = intervals(events, cases)
        X = None
        if getattr(self, 'feature_columns', None):
            if not isinstance(log, EventLog):
                raise ValueError('Features require an EventLog')
            X = entry_features(log, events, iv, self.history_features, self.feature_columns)
        if pieces and getattr(self, 'time_varying', False):
            iv, X = time_varying_pieces(log, iv, X)
        return log, iv, X

    def nll(self, log):
        """−log L журнала с цензурой: ``unseen_share``, ``nll_per_interval``, ``nll_per_trace``.

        Трассы с переходом или состоянием, которых нет в модели, исключаются; их доля — ``unseen_share``.
        """
        _, iv, X = self._prepared(log)
        if not len(iv):
            return dict(unseen_share=np.nan, nll_per_interval=np.nan, nll_per_trace=np.nan)
        edges = set(getattr(self.transitions, 'edges', {}) or
                    self.network.edges[['src', 'dst']].itertuples(index=False, name=None))
        sources = {s for s, _ in edges} - set(self.network.terminals)
        known = pd.Series([(s, d) in edges for s, d in zip(iv.src, iv.dst)], index=iv.index)
        unseen = (iv.observed & ~known) | ~iv.src.isin(sources)
        unseen_cases = set(iv.loc[unseen, 'case_id'])
        kept = iv.loc[~iv.case_id.isin(unseen_cases)]
        value = -self.transitions.log_likelihood(kept, X.loc[kept.index] if X is not None else None) \
            if len(kept) else np.nan
        n_intervals = kept['interval'].nunique() if 'interval' in kept else len(kept)
        return dict(unseen_share=len(unseen_cases) / iv.case_id.nunique(),
                    nll_per_interval=value / n_intervals if len(kept) else np.nan,
                    nll_per_trace=value / kept.case_id.nunique() if len(kept) else np.nan)

    # --- сеть Петри и автомат -------------------------------------------------------------------
    def _train_intervals(self, train=None):
        train = train if train is not None else getattr(self, 'train_log', None)
        if train is None:
            raise ValueError('No training log (model not fitted or saved with keep_data=False): '
                             'pass train= (the log for censoring frequencies)')
        return self._prepared(train, pieces=False)[1]

    def _single_bounds(self):
        if len(self.network.starts) != 1 or len(self.network.terminals) != 1:
            raise NotImplementedError('Petri net and automaton need a single start and a single terminal')
        return self.network.starts[0], self.network.terminals[0]

    def _estimates(self):
        """Рёбра с p > 0 у «среднего» объекта: ``src, dst, p, describe``."""
        edges = getattr(self.transitions, 'edges', {})
        rows = []
        for src in self.network.edges.src.drop_duplicates():
            if src in self.network.terminals:
                continue
            step = self._baseline(src)
            total = float(np.sum(step.p))
            for d, p in zip(step.dst, step.p):
                if p > 0:
                    model = edges.get((src, d))
                    rows.append(dict(src=src, dst=d, p=float(p / total),
                                     describe=model.describe() if model is not None else ''))
        return rows

    def to_pm4py(self, censoring=True, train=None):
        """``(net, initial_marking, final_marking)`` PM4Py: сеть состояний; ``censoring=True`` — с местом ``CENS``."""
        from .adapters import state_petri_net
        start, terminal = self._single_bounds()
        iv = self._train_intervals(train)
        if not censoring:
            iv = iv.loc[iv.observed]
        return state_petri_net(iv, start, terminal, self._estimates())

    def to_sdfa(self, censoring=False, digits=3, train=None):
        """Стохастический автомат для Ebi; ``censoring=True`` — остановка в состоянии с наблюдаемой
        в обучении долей цензуры."""
        from .adapters import to_sdfa
        from .log import censoring_summary
        start, _ = self._single_bounds()
        stop = None
        if censoring:
            stop = censoring_summary(self._train_intervals(train)).set_index('src')['q_censored'].to_dict()
        return to_sdfa(self._estimates(), start, stop, digits)

    # --- рисунки и сохранение ---------------------------------------------------------------------
    def plot(self, kind='network', visualizer=None, **kwargs):
        """Рисунок модели: ``kind="network"`` (сеть с p и моделью ребра) или ``"petri"`` (сеть Петри с CENS).

        ``plot(selector=rule)`` — сеть с правилом выбора: запрещённые переходы пунктиром, вероятности
        и средние времена пересчитаны (:meth:`edges_table`)."""
        if visualizer is None:
            from .viz import GraphvizVisualizer
            visualizer = GraphvizVisualizer()
        if kind == 'network':
            return visualizer.plot_network(self, **kwargs)
        if kind == 'petri':
            return visualizer.plot_petri(self, **kwargs)
        raise ValueError(f'kind: network or petri, got {kind!r}')

    def without_data(self):
        """Копия без обучающих данных (журнал, интервалы, признаки обучения): параметры, сеть и
        кодировщик остаются. Не работают ``update`` и то, что требует обучающий журнал без
        ``train=`` (сеть Петри с CENS, ``to_sdfa(censoring=True)``, IBS)."""
        model = copy(self)
        for name in ('train_log', 'training_intervals'):
            model.__dict__.pop(name, None)
        transitions = copy(self.transitions)
        for name in ('training', 'training_X'):
            transitions.__dict__.pop(name, None)
        if hasattr(transitions, '_cache'):
            transitions._cache = {}
        model.transitions = transitions
        model._fitted = self.fitted
        # что меняется после переходов, известно только по обучающему журналу: запомнить до удаления
        model._history_features_used = list(self.history_features_used)
        return model

    def save(self, path, keep_data=True):
        """Сохранить модель (pickle). ``keep_data=False`` — без обучающих данных (файл в разы меньше,
        см. :meth:`without_data`). Загружать только из доверенных файлов."""
        import pickle
        with open(path, 'wb') as file:
            pickle.dump(self if keep_data else self.without_data(), file)

    @classmethod
    def load(cls, path):
        """Загрузить модель, сохранённую :meth:`save` (pickle: только доверенные файлы)."""
        import pickle
        with open(path, 'rb') as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise TypeError(f'File does not contain a {cls.__name__}')
        return model


def _visits(log, case_id, features):
    """Входы объекта в состояния до его ``end``: ``[{activity, timestamp, X}]`` (X — у последнего)."""
    end = log.now.get(case_id)
    ev = log.events.loc[log.events.case_id == case_id]
    if end is not None:
        ev = ev.loc[ev.timestamp <= end]
    out = [dict(activity=a, timestamp=t, X={}) for a, t in zip(ev.activity, ev.timestamp)]
    if out:
        out[-1]['X'] = dict(features)
    return out
