"""Композиция структуры и заменяемой модели переходов."""
from copy import copy, deepcopy
from inspect import signature

import numpy as np

import pandas as pd

from .eventlog import EventLog
from .log import prepare, intervals
from .models.edges import EdgeModel
from .models.transitions import ExponentialTransitionModel, PerEdge
from .models.features import DefaultHistoryFeatures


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
                raise KeyError(f'Нет признаков в журнале: {unknown}')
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
        view = EventLog(prefix, log.cases.reindex([row.case_id]), measures,
                        pd.Series({row.case_id: row.enter}))
        rows.append(builder.transform(view, row.case_id, row.enter)['X'])
    return pd.DataFrame(rows, index=iv.index)[columns]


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
    if isinstance(spec, (str, EdgeModel)) or (isinstance(spec, type) and issubclass(spec, EdgeModel)):
        return PerEdge(spec)
    return spec


class ProcessModel:
    """Сеть + модель переходов + признаки истории.

    ``network=None`` — сеть строится в :meth:`fit` как DFG по журналу (``starts``/``terminals``
    из ``log.rules``). ``transitions`` — модель переходов: по умолчанию экспоненциальные рёбра;
    имя (``"weibull"``), класс или объект :class:`~survpm.EdgeModel` — эта модель на всех рёбрах
    (:class:`~survpm.PerEdge`); или своя модель с ``fit/predict/log_likelihood``.

    После ``fit``: закон шага (:meth:`predict`), таблица рёбер (:meth:`edges_table`), NLL
    (:meth:`nll`), метрики (:meth:`metrics`), сеть Петри (:meth:`to_pm4py`), рисунки
    (:meth:`plot`), сохранение (:meth:`save`/:meth:`load`).
    """
    def __init__(self, network=None, transitions=None, history_features=None):
        self.network = network
        self.transitions = _transitions(transitions)
        self.history_features = history_features if history_features is not None else DefaultHistoryFeatures()

    def fit(self, log, features=None, use_censoring=True):
        """Обучение по журналу (``EventLog`` после ``prepare`` или таблица ``case_id, activity, timestamp``).

        ``features`` — признаки на входе в состояние (колонки журнала и истории);
        ``use_censoring=False`` — наивная оценка только по завершённым ожиданиям.
        """
        if self.network is None:
            if not isinstance(log, EventLog):
                raise ValueError('Без сети передайте EventLog после prepare(rules): сеть строится по нему')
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
        builder = self.history_features.fit(train_log)
        X = None
        if features:
            if not isinstance(log, EventLog):
                raise ValueError('Для признаков передайте EventLog')
            X = entry_features(train_log, events, iv, builder, features)
        if not use_censoring:
            iv = iv.loc[iv.observed]
            X = X.loc[iv.index] if X is not None else None
        result = copy(self)
        result.train_log = deepcopy(train_log)
        result.training_intervals = iv.copy()
        result.feature_columns = list(features or [])
        result.history_features = builder
        result.transitions = self.transitions.fit(iv, self.network, X)
        return result

    @property
    def fitted(self):
        return hasattr(self, 'train_log')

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

    def transition_parameters(self, state, X=None, history=None):
        return self.transitions.transition_parameters(state, X, history)

    def next_transition(self, state, X, history, rng, elapsed=0):
        """Розыгрыш ``(dst, dt)`` после ``elapsed`` дней в ``state``.

        Модель без поддержки ``elapsed`` работает только на входе (elapsed = 0).
        """
        if not np.isfinite(elapsed) or elapsed < 0:
            raise ValueError('elapsed должен быть конечным и неотрицательным')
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
        return self.predict({'state': state})[0]

    @property
    def exponential(self):
        """Все рёбра экспоненциальные: доступен точный :class:`~survpm.MarkovForecaster`."""
        return bool(getattr(self.transitions, 'exponential', False))

    def default_forecaster(self, **kw):
        """Подходящий прогноз: Markov для экспоненциальных рёбер, иначе Grid."""
        from .forecasting import GridForecaster, MarkovForecaster
        return (MarkovForecaster if self.exponential else GridForecaster)(self, **kw)

    # --- таблицы --------------------------------------------------------------------------------
    def edges_table(self):
        """Рёбра: модель (``model``), счётчики обучения, ``rate`` (у экспоненты), ``p`` и ``mean_days``.

        ``p`` — вероятность выхода по ребру, ``mean_days`` — среднее время ожидания при уходе по
        нему; обе для «среднего» объекта (закодированные признаки = 0), с конкуренцией рёбер.
        """
        training = getattr(self, 'training_intervals', None)
        edges = getattr(self.transitions, 'edges', {})
        rows = []
        for src in self.network.edges.src.drop_duplicates():
            step = self._baseline(src)
            p = dict(zip(step.dst, step.p))
            group = training.loc[training.src == src] if training is not None else None
            for dst in self.network.outgoing(src):
                model = edges.get((src, dst))
                j = step.dst.index(dst) if dst in step.dst else None
                completed = int((group.observed & (group.dst == dst)).sum()) if group is not None else 0
                rows.append(dict(src=src, dst=dst, model=model.describe() if model is not None else '',
                                 n_completed=completed, n_visits=len(group) if group is not None else 0,
                                 rate=model.base if getattr(model, 'exponential', False) else np.nan,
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
    def _prepared(self, log):
        """Журнал по правилам модели и его интервалы (+ признаки на входе)."""
        if isinstance(log, EventLog):
            rules = dict(getattr(getattr(self, 'train_log', None), 'rules', None) or log.rules or {},
                         starts=self.network.starts, terminals=self.network.terminals)
            log = log.prepare(rules)
            events, iv = log.events, log.intervals()
        else:
            events, cases = prepare(log, self.network.starts, self.network.terminals)
            iv = intervals(events, cases)
        X = None
        if getattr(self, 'feature_columns', None):
            if not isinstance(log, EventLog):
                raise ValueError('Для признаков передайте EventLog')
            X = entry_features(log, events, iv, self.history_features, self.feature_columns)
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
        return dict(unseen_share=len(unseen_cases) / iv.case_id.nunique(),
                    nll_per_interval=value / len(kept) if len(kept) else np.nan,
                    nll_per_trace=value / kept.case_id.nunique() if len(kept) else np.nan)

    def metrics(self, test, metrics='all', **kw):
        """Метрики на журнале ``test``: длинная таблица ``level, model, metric, value``.

        ``metrics`` — ``"all"``, группа (``"survival"``, ``"net"``, ``"log"``) или имена;
        см. :func:`survpm.evaluate`.
        """
        from .metrics.api import evaluate
        return evaluate(self, test, metrics, **kw)

    # --- сеть Петри и автомат -------------------------------------------------------------------
    def _train_intervals(self, train=None):
        train = train if train is not None else getattr(self, 'train_log', None)
        if train is None:
            raise ValueError('Модель не обучена: передайте train= (журнал, по которому считать частоты цензуры)')
        return self._prepared(train)[1]

    def _single_bounds(self):
        if len(self.network.starts) != 1 or len(self.network.terminals) != 1:
            raise NotImplementedError('Сеть Петри и автомат — для одного начала и одного терминала')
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
        """Рисунок модели: ``kind="network"`` (сеть с p и моделью ребра) или ``"petri"`` (сеть Петри с CENS)."""
        if visualizer is None:
            from .viz import GraphvizVisualizer
            visualizer = GraphvizVisualizer()
        if kind == 'network':
            return visualizer.plot_network(self, **kwargs)
        if kind == 'petri':
            return visualizer.plot_petri(self, **kwargs)
        raise ValueError(f'kind: network или petri, получено {kind!r}')

    def save(self, path):
        """Сохранить модель целиком (pickle). Загружать только из доверенных файлов."""
        import pickle
        with open(path, 'wb') as file:
            pickle.dump(self, file)

    @classmethod
    def load(cls, path):
        """Загрузить модель, сохранённую :meth:`save` (pickle: только доверенные файлы)."""
        import pickle
        with open(path, 'rb') as file:
            model = pickle.load(file)
        if not isinstance(model, cls):
            raise TypeError(f'В файле не {cls.__name__}')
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
