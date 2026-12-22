"""Постановки задач прогноза отдельно от модели процесса: :class:`PredictionTask`.

Задача отвечает на вопросы «из каких точек прогнозируем», «что истина», «что прогнозируем» и «как
оцениваем»; модель — любая модель шага (:class:`~survpm.StepModel`, :class:`~survpm.ProcessModel`)
или прогноз (:class:`~survpm.Forecaster`). Одна и та же модель оценивается в разных постановках::

    task = survpm.tasks.NextEventTask()
    task.evaluate(model, test, train=train)        # level, model, subset, metric, value
    task.table(model, test)                         # прогноз и истина по каждой точке

Готовые постановки:

* :class:`NextEventTask` — после каждого события: время и тип следующего события;
* :class:`LandmarkTask` — в моменты «старт + L дней» у объектов, ещё не завершённых и наблюдаемых:
  время до терминала и его тип (конкурирующие риски); :class:`TimeToTerminalTask` — L = 0.

Каждая точка — префикс истории объекта до момента прогноза: у модели нет информации из будущего.
Точки одного объекта зависимы — для доверительных интервалов разбивайте по объектам
(:class:`~survpm.splitters.GroupKFoldSplitter`). Своя постановка — подкласс с ``points``, ``targets``,
``predict``, ``score``.
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ._markers import soft
from .eventlog import EventLog, MEASUREMENT_COLUMNS, process_bounds
from .metrics import time as tm
from .steps import CompetingStep
from .streamdata import DefaultStreamData

DAY = pd.Timedelta(1, unit='D')


def prefixes(log, points):
    """Журнал префиксов: каждая точка ``(point_id, case_id, time)`` — отдельный объект ``point_id`` с
    событиями и замерами своего объекта не позже ``time`` и ``end = time``. Если у точек есть колонка
    ``position`` (номер события объекта), в префикс попадают только события с номером не больше неё:
    одновременные более поздние события — будущее (иначе прогноз «после события k» видел бы k + 1)."""
    by_position = 'position' in points
    pts = points[['point_id', 'case_id', 'time'] + (['position'] if by_position else [])]

    if by_position and '_order' in log.events:
        orders = log.events[['case_id', '_order']].assign(
            position=log.events.groupby('case_id', sort=False).cumcount())
        pts = pts.merge(orders.rename(columns={'_order': '_limit'}), on=['case_id', 'position'], how='left')

    def rep(table, column='timestamp', position=None):
        merged = pts.merge(table, on='case_id', how='inner', sort=False)
        keep = merged[column] <= merged.time
        if position is not None:
            # точка после события № position: одновременные с ним более поздние события — уже будущее
            keep &= merged[position] <= merged.position.fillna(np.inf)
        elif '_limit' in merged and '_order' in merged:
            keep &= ((merged[column] < merged.time) |
                     (merged['_order'].fillna(-1) <= merged['_limit'].fillna(np.inf)))
        merged = merged.loc[keep]
        return merged.drop(columns=['case_id', 'time']).rename(columns={'point_id': 'case_id'})
    if by_position:
        ev = log.events.assign(_pos=log.events.groupby('case_id', sort=False).cumcount())
        events = rep(ev, position='_pos')[['case_id', 'activity', 'timestamp']]
    else:
        events = rep(log.events)[['case_id', 'activity', 'timestamp']]
    measurements = rep(log.measurements)[MEASUREMENT_COLUMNS] if len(log.measurements) else \
        pd.DataFrame(columns=MEASUREMENT_COLUMNS)
    cases = log.cases.reindex(pts.case_id)
    cases.index = pd.Index(pts.point_id, name='case_id')
    observation = pd.DataFrame(dict(case_id=pts.point_id, end=pts.time.to_numpy(), event=0, reason='cut'))
    return EventLog(events.reset_index(drop=True), cases, measurements.reset_index(drop=True),
                    pd.Series(pts.time.to_numpy(), index=pts.point_id.to_numpy()), observation, log.rules)


def _times(durations, events, times):
    if times is not None:
        from .metrics.data import check_grid
        return check_grid(times, 'task horizons (times)')
    d = np.asarray(durations, float)[np.asarray(events, bool)]
    if not len(d):
        return np.array([1.])
    grid = np.unique(np.quantile(d, np.linspace(.1, .9, 9)))
    return grid[grid > 0] if (grid > 0).any() else np.array([max(d.max(), 1e-3)])


def _soft(*names):
    return [soft(n) for n in names]


class PredictionTask(ABC):
    """Базовая постановка. Обязательно: :meth:`points`, :meth:`targets`, :meth:`predict`, :meth:`score`.

    ``times`` — горизонты (дни) для метрик времени; по умолчанию квантили наблюдённых времён.
    ``batch_size`` ограничивает число префиксов в одном вызове predict; метрики считаются по всей таблице.
    """
    name = 'task'

    #: метрики задачи по умолчанию (``soft`` — пропускаются с причиной, если неприменимы, например без train)
    default_metrics = tuple(_soft('c_index', 'ibs', 'td_auc', 'c_index_ipcw'))

    def __init__(self, times=None, max_points=None, seed=0, batch_size=None, metrics=None):
        if batch_size is not None and (not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        self.times, self.max_points, self.seed = times, max_points, seed
        self.metrics = list(self.default_metrics) if metrics is None else metrics
        self._skipped = []

    @abstractmethod
    def points(self, log):
        """Точки прогноза: ``point_id, case_id, time`` (+ свои колонки)."""

    @abstractmethod
    def targets(self, log, points):
        """Истина по точкам (индекс как у ``points``): ``duration`` (дни), ``event`` (1/0) и свои колонки."""

    @abstractmethod
    def predict(self, model, history, points, times, **kw):
        """Прогноз по журналу префиксов ``history`` (индекс как у ``points``)."""

    @abstractmethod
    def score(self, table, times, train_table=None):
        """Метрики по таблице :meth:`table`: ``{(subset, metric): значение}`` или ``{metric: значение}``."""

    def _points(self, log):
        pts = self.points(log).reset_index(drop=True)
        if self.max_points is not None and len(pts) > self.max_points:
            pts = pts.sample(self.max_points, random_state=self.seed).sort_index().reset_index(drop=True)
        return pts

    def table(self, model, log, times=None, **kw):
        """Точки, истина и прогноз одной таблицей (строка — точка)."""
        if log.rules is None:
            raise ValueError('Pass a log after prepare(rules)')
        pts = self._points(log)
        truth = self.targets(log, pts)
        times = _times(truth.duration, truth.event, times if times is not None else self.times)
        size = getattr(self, 'batch_size', None)
        if size and len(pts) > size:
            parts = []
            for start in range(0, len(pts), size):
                batch = pts.iloc[start:start + size].reset_index(drop=True)
                part = self.predict(model, prefixes(log, batch), batch, times, **kw)
                parts.append(part)
            pred = pd.concat(parts, ignore_index=True)
            if isinstance(self, NextEventTask):
                # В пакете может не встречаться ни одного выхода данного типа.
                probs = sorted(c for c in pred if c.startswith('p:'))
                pred[probs] = pred[probs].fillna(0.)
                pred = pred[probs + [c for c in pred if c not in probs]]
        else:
            pred = self.predict(model, prefixes(log, pts), pts, times, **kw)
        out = pd.concat([pts, truth.drop(columns=[c for c in truth.columns if c in pts]),
                         pred.drop(columns=[c for c in pred.columns if c in pts or c in truth])], axis=1)
        out.attrs['times'] = [float(t) for t in times]     # список: массив в attrs ломает pandas
        return out

    def evaluate(self, model, test, train=None, label='model', times=None, metrics=None, **kw):
        """Длинная таблица ``level, model, subset, metric, value`` (``level`` — имя задачи).

        Метрики — те же объекты, что в :func:`survpm.evaluate` (``metrics`` — имена, группы,
        :class:`~survpm.Metric` или функции; по умолчанию ``self.metrics``). Распределение цензуры
        для IPCW (IBS, td-AUC, IPCW C) оценивается только по ``train``; без него эти метрики
        пропускаются с причиной в ``table.attrs["skipped"]``."""
        saved = self.metrics
        if metrics is not None:
            self.metrics = metrics
        self._skipped = []
        try:
            return self._evaluate(model, test, train, label, times, **kw)
        finally:
            self.metrics = saved

    def _evaluate(self, model, test, train=None, label='model', times=None, **kw):
        train_table = None
        if train is not None:
            pts = self._points(train)
            train_table = self.targets(train, pts)
            extra = [c for c in pts.columns if c not in train_table and c not in ('point_id', 'case_id', 'time')]
            train_table = pd.concat([train_table, pts[extra]], axis=1)     # landmark и др. для своих G
        if times is None and self.times is None and train_table is not None:
            times = _times(train_table.duration, train_table.event, None)
        table = self.table(model, test, times, **kw)
        values = self.score(table, np.asarray(table.attrs['times'], float), train_table)
        rows = [(k if isinstance(k, tuple) else ('all', k), v) for k, v in values.items()]
        out = pd.DataFrame([dict(level=self.name, model=label, subset=s, metric=m, value=float(v))
                            for (s, m), v in rows], columns=['level', 'model', 'subset', 'metric', 'value'])
        from .metrics.results import _finish
        out.attrs['skipped'] = list({(r['metric'], r['reason']): r for r in self._skipped}.values())
        return _finish(out)

    def _scores(self, evaluator, *args, subset=None, **kw):
        """Значения метрик Evaluator'а как словарь (пропуски — в ``attrs["skipped"]`` результата)."""
        import warnings
        from .metrics.core import MetricsSkippedWarning
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', MetricsSkippedWarning)
            table = evaluator.evaluate(*args, **kw)
        self._skipped += table.attrs.get('skipped') or []
        return {(m if subset is None else (subset, m)): v for m, v in zip(table.metric, table.value)}

    def _groups(self, groups):
        """Часть ``self.metrics`` для групп ``groups``, с тем же смыслом: имя группы или ``"all"``
        допускает пропуск неприменимых метрик, явное имя или объект — нет."""
        from .metrics.core import GROUPS, REGISTRY, Metric
        items = [self.metrics] if isinstance(self.metrics, (str, Metric)) or callable(self.metrics) \
            else list(self.metrics)
        out = []
        for item in items:
            if isinstance(item, str) and (item == 'all' or item in GROUPS):
                wanted = set(groups) if item == 'all' else {item}
                out += [g for g in groups if g in wanted]
            elif isinstance(item, str):
                if REGISTRY.get(item).group in groups:
                    out.append(item)
            elif isinstance(item, Metric):
                if item.group is None or item.group in groups:
                    out.append(item)
            elif callable(item) and groups[0] == 'survival':      # функция без группы — метрика прогноза
                out.append(item)
        return out


def _features(model, history):
    data = DefaultStreamData(getattr(model, 'history_features', None), at=getattr(model, 'features_at', 'entry'),
                             features=getattr(model, 'feature_columns', None))
    X = data.at(history)
    return X


def _wants(items, name):
    """Входит ли метрика ``name`` в выбор (имя, объект или группа ``survival``)."""
    return any(x == name or x == 'survival' or getattr(x, 'name', None) == name for x in items)


def _survival_inputs(table, times, S, train_table, risk=None):
    """Прогноз и исходы точек задачи в общем формате метрик (строки — точки, без case_id)."""
    from .metrics.data import Outcomes, SurvivalPredictions
    preds = SurvivalPredictions(S, np.asarray(times, float), None, risk)
    train = None if train_table is None or not len(train_table) else \
        Outcomes(train_table.duration.to_numpy(float), train_table.event.to_numpy(int))
    return preds, train


class NextEventTask(PredictionTask):
    """После каждого события (кроме терминала): через сколько дней и какое следующее событие.

    Истина: ``duration`` — дни до следующего события, ``event`` = 1 и ``kind`` — его тип; если
    наблюдение кончилось раньше — ``event`` = 0, ``duration`` — дни до ``end``. Прогноз — закон шага
    модели на входе в состояние: ``p:<тип>``, ``pred_kind``, ``expected_days``, ``S:<t>`` (P(следующего
    события ещё нет к t)). Метрики: типа (только наблюдённые) — ``accuracy``, ``balanced_accuracy``,
    ``macro_f1``, ``log_loss``, ``brier_multiclass``; времени (с цензурой) — ``c_index`` (риск −E[T]),
    ``ibs``, ``td_auc``, ``c_index_ipcw`` (IPCW: только с ``train``), ``mae_observed_days`` (только
    наблюдённые — смещена цензурой);
    совместно — ``joint_nll`` (−log p_k f_k(t) или −log S(c)).
    """
    name = 'next_event'
    default_metrics = ('next_event',) + tuple(_soft('c_index', 'ibs', 'td_auc', 'c_index_ipcw'))

    def points(self, log):
        ev = log.events.reset_index(drop=True)
        terminals = set(process_bounds(log)[1])
        ev = ev.loc[~ev.activity.isin(terminals)]
        k = ev.groupby('case_id', sort=False).cumcount()
        return pd.DataFrame(dict(point_id=[f'{c}#{i}' for c, i in zip(ev.case_id, k)], case_id=ev.case_id.to_numpy(),
                                 time=ev.timestamp.to_numpy(), state=ev.activity.to_numpy(), position=k.to_numpy()))

    def targets(self, log, points):
        ev = log.events.reset_index(drop=True)
        ev = ev.assign(position=ev.groupby('case_id', sort=False).cumcount())
        nxt = ev.assign(position=ev.position - 1).rename(columns={'activity': 'kind', 'timestamp': 'next_time'})
        merged = points[['case_id', 'position', 'time']].merge(nxt[['case_id', 'position', 'kind', 'next_time']],
                                                                on=['case_id', 'position'], how='left')
        end = points.case_id.map(log.now).to_numpy()
        observed = merged.next_time.notna().to_numpy()
        stop = np.where(observed, merged.next_time.to_numpy(), end)
        duration = (pd.to_datetime(stop, utc=True) - pd.to_datetime(points.time.to_numpy(), utc=True)) / DAY
        return pd.DataFrame(dict(duration=np.maximum(np.asarray(duration, float), 0.), event=observed.astype(int),
                                 kind=np.where(observed, merged.kind.to_numpy(), None)), index=points.index)

    def predict(self, model, history, points, times, **kw):
        X = _features(model, history).set_index('case_id').loc[points.point_id].reset_index()
        steps = model.predict(X, log=history, check_features=False)
        kinds = sorted({d for s in steps for d in s.dst}, key=str)
        P = np.array([[dict(zip(s.dst, s.p)).get(k, 0.) for k in kinds] for s in steps]) if kinds \
            else np.zeros((len(steps), 0))
        S = np.ones((len(steps), len(times)))
        expected = np.full(len(steps), np.nan)
        for i, s in enumerate(steps):
            if s.empty:
                continue
            try:
                S[i] = s.survival(times) if isinstance(s, CompetingStep) else 1 - s.exit_cdf(times).sum(axis=0)
            except NotImplementedError:
                S[i] = np.nan
            try:
                expected[i] = float(sum(p * s.mean_time(j) for j, p in enumerate(s.p) if p > 0))
            except NotImplementedError:
                pass
        out = pd.DataFrame(P, columns=[f'p:{k}' for k in kinds], index=points.index)
        out['pred_kind'] = [kinds[int(np.argmax(r))] if len(r) and r.sum() > 0 else None for r in P]
        out['expected_days'] = expected
        for j, t in enumerate(times):
            out[f'S:{t:g}'] = S[:, j]
        out['step'] = steps
        return out

    def score(self, table, times, train_table=None):
        from .metrics.evaluators import NextEventEvaluator, SurvivalEvaluator
        res = {}
        own = self._groups(('next_event',))
        if own:
            res.update(self._scores(NextEventEvaluator(own), table, table))
        survival = self._groups(('survival',))
        S = table[[f'S:{t:g}' for t in times]].to_numpy(float)
        ok = np.isfinite(S).all(axis=1)
        if survival and ok.any():
            # риск для C-index: −E[T] (раньше ожидается — выше риск), иначе −RMST по кривой
            risk = -table.expected_days.to_numpy(float)[ok]
            risk = risk if np.isfinite(risk).all() else None
            part = table.loc[ok]
            preds, train = _survival_inputs(part, times, S[ok], train_table, risk)
            res.update(self._scores(SurvivalEvaluator(survival, times, train), preds,
                                    durations=part.duration.to_numpy(float), events=part.event.to_numpy(int)))
        res['n_points'] = float(len(table))
        return res


def _is_discrete(step):
    """Шаг со ступенчатым законом (ребро ``discrete = True``, например :class:`~survpm.models.SksurvEdge`)."""
    return bool(getattr(step, 'discrete', False)) or any(getattr(m, 'discrete', False)
                                                         for m in getattr(step, 'models', None) or ())


def _joint_nll(step, duration, event, kind):
    """−log p_k f_k(t) для наблюдённого перехода, −log S(c) для цензуры (численно по exit_cdf).

    У ступенчатого закона (:func:`_is_discrete`) плотности нет: вклад события — −log P(T = t, k)
    (скачок F_k в t), как в ``EdgeModel.log_likelihood`` при ``discrete = True``. Такой NLL — по
    вероятностям, его нельзя сравнивать с NLL непрерывных моделей.
    """
    try:
        if not event:
            if isinstance(step, CompetingStep):
                return float(-np.log(max(step.survival([duration])[0], 1e-300)))
            S = 1 - step.exit_cdf(np.array([duration])).sum() if not step.empty else 1.
            return float(-np.log(max(S, 1e-300)))
        if step.empty or kind not in list(step.dst):
            return float(-np.log(1e-300))
        j = list(step.dst).index(kind)
        models = getattr(step, 'models', None)
        discrete = getattr(models[j], 'discrete', False) if models else _is_discrete(step)
        if discrete:
            if isinstance(step, CompetingStep):
                mass = step.event_mass(j, duration)
                return float(-np.log(mass)) if mass > 0 else np.inf
            before = max(np.nextafter(duration, -np.inf), 0.)
            F = step.exit_cdf(np.array([before, duration]))[j]
            return float(-np.log(F[1] - F[0])) if F[1] > F[0] else np.inf
        eps = max(1e-4, duration * 1e-3)
        lo = max(duration - eps, 0.)
        F = step.exit_cdf(np.array([lo, duration + eps]))[j]
        return float(-np.log(max((F[1] - F[0]) / (duration + eps - lo), 1e-300)))
    except NotImplementedError:
        return np.nan


class LandmarkTask(PredictionTask):
    """Прогноз из промежуточной точки: в момент «первое событие + L дней» (``landmarks``) у объектов,
    которые ещё не завершены и наблюдаются, — время до терминала и его тип.

    Истина: ``duration`` (дни от точки до терминала или конца наблюдения), ``event``, ``outcome``.
    Прогноз: ``forecaster`` (по умолчанию ``model.forecaster()``, у модели шага без него —
    ``SimulationForecaster``) — ``S:<t>`` и
    ``F:<исход>:<t>``. Метрики по всем точкам (``subset="all"``) и по каждому L (``"L=7"``): ``c_index``
    (риск −RMST), ``ibs``, ``td_auc``, ``c_index_ipcw``; по исходам — cause-specific ``ibs:<исход>``.
    IPCW-метрики требуют ``train``: G оценивается по точкам train того же L.
    """
    name = 'landmark'

    def __init__(self, landmarks=(0., 7., 14.), times=None, max_points=None, seed=0, forecaster=None, batch_size=None,
                 metrics=None):
        super().__init__(times, max_points, seed, batch_size, metrics)
        self.landmarks = [float(x) for x in np.atleast_1d(landmarks)]
        self.forecaster = forecaster

    def points(self, log):
        start = log.events.groupby('case_id', sort=False).timestamp.min()
        obs = log.observation.set_index('case_id').reindex(start.index)
        rows = []
        first = log.events.groupby('case_id', sort=False).activity.first()
        for L in self.landmarks:
            t = start + L * DAY
            alive = obs.end > t
            if L == 0:
                alive |= (obs.end == t) & ~first.isin(process_bounds(log)[1])
            for c in start.index[alive.to_numpy()]:
                rows.append((f'{c}@{L:g}', c, t[c], L))
        points = pd.DataFrame(rows, columns=['point_id', 'case_id', 'time', 'landmark'])
        if (points.landmark == 0).any():
            points['position'] = np.where(points.landmark == 0, 0., np.nan)
        return points

    def targets(self, log, points):
        obs = log.observation.set_index('case_id')
        last = log.events.groupby('case_id').activity.last()
        end = points.case_id.map(obs.end)
        event = points.case_id.map(obs.event).astype(int).to_numpy()
        duration = np.asarray((pd.DatetimeIndex(pd.to_datetime(end.to_numpy(), utc=True))
                               - pd.DatetimeIndex(pd.to_datetime(points.time.to_numpy(), utc=True))) / DAY, float)
        outcome = np.where(event == 1, points.case_id.map(last).to_numpy(), None)
        return pd.DataFrame(dict(duration=np.maximum(np.asarray(duration, float), 0.), event=event, outcome=outcome),
                            index=points.index)

    def predict(self, model, history, points, times, forecaster=None, **kw):
        f = forecaster or self.forecaster
        if f is None:
            default = getattr(model, 'forecaster', None)
            if default is not None:
                f = default()
            else:                                    # модель шага без своего прогноза (StepModel)
                from .forecasting import SimulationForecaster
                f = SimulationForecaster(model, n_paths=200, seed=self.seed)
        F = f.terminal_probs(history, list(times))
        out = pd.DataFrame(index=points.index)
        pid = points.point_id
        wide = F.pivot_table(index='case_id', columns=['outcome', 'horizon'], values='probability', aggfunc='first')
        total = np.zeros((len(points), len(times)))
        for k in sorted(F.outcome.unique(), key=str):
            for j, t in enumerate(times):
                col = wide[(k, float(t))].reindex(pid).to_numpy(float) if (k, float(t)) in wide else np.zeros(len(pid))
                out[f'F:{k}:{t:g}'] = col
                total[:, j] += col
        for j, t in enumerate(times):
            out[f'S:{t:g}'] = 1 - total[:, j]
        return out

    def score(self, table, times, train_table=None):
        from .metrics.evaluators import SurvivalEvaluator
        res = {}
        subsets = [('all', table)] + [(f'L={L:g}', table.loc[table.landmark == L]) for L in self.landmarks]
        # имя исхода может содержать «:» (например «disk:failed»): горизонт — после последнего двоеточия
        outcomes = sorted({c[2:].rsplit(':', 1)[0] for c in table.columns if c.startswith('F:')}, key=str)
        survival = self._groups(('survival',))
        for name, part in subsets:
            if len(part) < 2:
                continue
            # цензура из точки L своя (кто дожил до L, наблюдается уже другое время): G — по точкам того же L
            ref = train_table
            if ref is not None and name != 'all' and 'landmark' in ref:
                ref = ref.loc[ref.landmark == part.landmark.iloc[0]]
            S = part[[f'S:{t:g}' for t in times]].to_numpy(float)
            preds, train = _survival_inputs(part, times, S, ref, None)
            if survival:
                res.update(self._scores(SurvivalEvaluator(survival, times, train), preds, subset=name,
                                        durations=part.duration.to_numpy(float), events=part.event.to_numpy(int)))
            if train is not None and _wants(survival, 'ibs'):
                # cause-specific IBS по F_k (та же IPCW-формула, G — по train)
                G = tm.censoring_survival(train.durations, train.events)
                hit_names = part.outcome.astype(str).to_numpy()
                for k in outcomes:
                    Fk = part[[f'F:{k}:{t:g}' for t in times]].to_numpy(float)
                    res[name, f'ibs:{k}'] = tm.integrated_brier(
                        part.duration, part.event, Fk, times, G,
                        outcome_hit=(hit_names == k) & (part.event == 1).to_numpy())
            res[name, 'n_points'] = float(len(part))
        return res


class TimeToTerminalTask(LandmarkTask):
    """Время до терминала и его тип от старта объекта (:class:`LandmarkTask` с L = 0)."""
    name = 'time_to_terminal'

    def __init__(self, times=None, max_points=None, seed=0, forecaster=None, batch_size=None, metrics=None):
        super().__init__((0.,), times, max_points, seed, forecaster, batch_size, metrics)
