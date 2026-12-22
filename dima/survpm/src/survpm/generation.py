"""Генерация журналов: базовый класс :class:`LogGenerator` и :class:`ModelGenerator`.

Вход и выход — :class:`~survpm.EventLog`. Генератор продолжает каждый объект входного журнала
от его ``end`` («сейчас»). Общий цикл записан в базовом классе и не меняется::

    while есть незавершённые объекты:
        X    = data.at(log)                    # StreamData: где объект и какие признаки
        move = self.step(X, rng)               # куда и через сколько (у ModelGenerator:
                                               #   selector.select(X, model.predict(X), rng))
        log  = log.append(move)                # новое событие, end += dt

Свой генератор — подкласс с одним методом :meth:`LogGenerator.step`::

    class Coin(survpm.LogGenerator):
        terminals = {"Done"}

        def step(self, X, rng, **kw):          # по строке на объект: case_id, dst, dt
            return pd.DataFrame(dict(case_id=X.case_id,
                                     dst=["Done" if r.random() < .5 else "Start" for r in rng],
                                     dt=[r.exponential(1.) for r in rng]))

    log = Coin(seed=1).generate(survpm.EventLog.start(200, "Start"), horizon=30)
    log = log.censor(survpm.StudyEnd(days=20))          # цензура — поверх готового журнала
    log.traces()                                        # трассы того же прогона
"""
from abc import ABC, abstractmethod
import hashlib
import json

import numpy as np
import pandas as pd

from .eventlog import EventLog, MEASUREMENT_COLUMNS
from .eventlog import concat_rows
from .experiment import TRUTH_COLUMNS, SimulationResult, describe_object, describe_start, environment
from .selection import SampleSelector
from .streamdata import DefaultStreamData, RESERVED
from .models.features import DefaultHistoryFeatures

DAY = pd.Timedelta(1, unit='D')
_MISSING = object()


def _same(a, b):
    """Равны ли значения истины (NaN равен NaN)."""
    if a is _MISSING:
        return False
    try:
        if pd.isna(a) and pd.isna(b):
            return True
    except (TypeError, ValueError):
        pass
    try:
        return bool(a == b)
    except Exception:       # noqa: BLE001 — массивы и прочее сравниваем по repr
        return repr(a) == repr(b)


def _check(latent, z):
    from .dynamics import _check_z
    return _check_z(latent, z)


def case_rng(seed, case_id):
    """Поток случайных чисел объекта: зависит только от ``seed`` и ``case_id``."""
    identity = json.dumps([type(case_id).__name__, case_id], default=str, ensure_ascii=False).encode('utf-8')
    words = np.frombuffer(hashlib.sha256(identity).digest(), dtype='<u4').tolist()
    entropy = np.random.SeedSequence(seed).entropy
    return np.random.default_rng(np.random.SeedSequence(entropy, spawn_key=words))


class LogGenerator(ABC):
    """Базовый генератор. Обязательный метод — :meth:`step`.

    ``data`` — :class:`~survpm.streamdata.StreamData` (по умолчанию :class:`~survpm.streamdata.DefaultStreamData`),
    ``terminals`` — завершающие состояния, ``seed`` — у каждого объекта свой поток случайных
    чисел по ``case_id``, поэтому результат не зависит от порядка объектов. ``latent`` —
    :class:`~survpm.dynamics.LatentModel` (скрытое состояние в X и в истине), ``measurements`` —
    :class:`~survpm.dynamics.MeasurementProcess` (замеры между событиями; после замера шаг разыгрывается заново
    при новых признаках и прошедшем ``elapsed``).
    """
    terminals = frozenset()

    def __init__(self, data=None, seed=None, terminals=None, latent=None, measurements=None, **kw):
        self.data = data if data is not None else DefaultStreamData()
        self.seed = seed
        self.latent, self.measurements = latent, measurements
        if terminals is not None:
            self.terminals = frozenset([terminals] if isinstance(terminals, str) else terminals)

    def start_log(self, n):
        """Вход для ``generate(n)``: ``n`` новых объектов. Генератор без известного старта требует журнал."""
        raise TypeError(f'{type(self).__name__}.generate(n) needs a known start state: pass an EventLog '
                        '(EventLog.start(n, state) or log.starts())')

    def rng_key(self, case_id):
        """Ключ потока случайных чисел объекта (по умолчанию сам ``case_id``)."""
        return case_id

    # --- обязательно -------------------------------------------------------------------------
    @abstractmethod
    def step(self, X, rng, **kw):
        """Следующий переход каждой строки X: таблица ``case_id, dst, dt`` (+ ``reason``).

        ``rng`` — список потоков случайных чисел, по одному на строку X. ``dst=None`` —
        выхода нет (``dead_end``) или наблюдение обрывается через ``dt`` (``reason="lost"``).
        """

    # --- общий цикл ----------------------------------------------------------------------------
    def evaluate(self, test, metrics='log', label='model'):
        """Сравнение журнала, сгенерированного «как тест» (те же старты; обрыв цензурированных объектов
        в момент конца их наблюдения), с самим ``test`` (группа ``log``)."""
        from .metrics.evaluation import ModelEvaluator, _only_groups
        evaluator = ModelEvaluator(metrics, label=label)
        _only_groups(evaluator, ('log',), 'a generator')
        return evaluator.evaluate(None, test, log=self)

    def generate(self, log, max_steps=1000, horizon=None, **kw):
        """Продолжить каждый объект ``log`` от его ``end``; результат — :class:`~survpm.EventLog`.

        ``log`` — журнал (``EventLog.start(n, state)``, ``log.starts()``, ``log.cut(t)``) или число ``n``:
        ``n`` новых объектов в старте модели (:meth:`start_log`; у :class:`ModelGenerator` — единственный
        старт её сети).

        Остановка объекта (``observation.reason``): ``""`` — дошёл до терминала, ``horizon`` —
        прошло ``horizon`` дней от входного ``end``, ``max_steps`` — сделано ``max_steps`` шагов
        (``None`` — без предела), ``dead_end`` — выхода нет, ``lost`` или своя причина из ``step``.
        Признаки, которые ``data.at`` вернул и которые отличаются от последних записанных,
        пишутся в журнал замерами на момент входа в состояние; скрытые (``data.hidden``, колонки
        :meth:`hidden`) и лишние колонки ``step`` — только в истину (см. :meth:`simulate`).
        """
        return self._run(log, max_steps, horizon, **kw)[0]

    def simulate(self, log, censoring=None, seed=None, max_steps=1000, horizon=None, **kw):
        """Синтетический эксперимент: :class:`SimulationResult` с ``complete`` (полные траектории),
        ``observed`` (после цензуры ``censoring`` с ``seed``; без неё — те же траектории), ``truth``
        (истина: скрытые признаки и атрибуты событий, таблица ``case_id, timestamp, name, value``) и
        ``config`` (seed, правила, версии — для воспроизведения). Истина не попадает в журнал."""
        if isinstance(log, (int, np.integer)) and not isinstance(log, bool):
            log = self.start_log(int(log))
        complete, truth = self._run(log, max_steps, horizon, **kw)
        observed = complete.censor(censoring, seed=seed) if censoring is not None else complete
        config = dict(generator=describe_object(self), seed=self.seed, censoring=describe_object(censoring),
                      censoring_seed=seed, max_steps=max_steps, horizon=horizon, n_cases=len(log.case_ids),
                      start=describe_start(log), extra_arguments={k: str(v) for k, v in kw.items()},
                      rules=complete.rules, **environment())
        return SimulationResult(observed=observed, complete=complete, truth=truth, config=config)

    def hidden(self, X, **kw):
        """Скрытые колонки X — истина, которую генератор пишет в ``truth``, а не в журнал. По умолчанию —
        колонки ``data.hidden`` (свой :class:`~survpm.streamdata.StreamData` объявляет их так же, как ``derived``)."""
        latent = tuple(getattr(getattr(self, 'latent', None), 'names', ()))
        names = [c for c in (*getattr(self.data, 'hidden', ()), *latent) if c in X.columns]
        return X[['case_id', *dict.fromkeys(names)]]

    def _run(self, log, max_steps=1000, horizon=None, **kw):
        """Общий цикл генерации: ``(EventLog, truth)``."""
        if isinstance(log, (int, np.integer)) and not isinstance(log, bool):
            log = self.start_log(int(log))
        if not isinstance(log, EventLog):
            raise TypeError('generate(log): an EventLog is required (e.g. EventLog.start(n, state) or log.cut(t))')
        if horizon is not None and (not np.isfinite(horizon) or horizon < 0):
            raise ValueError('horizon must be finite and non-negative')
        if max_steps is not None and (not isinstance(max_steps, (int, np.integer)) or max_steps < 1):
            raise ValueError('max_steps must be positive')
        if len(set(log.case_ids)) != len(log.case_ids):
            raise ValueError('case_id values must be unique')
        terminals = set(self.terminals)
        origin = log.now.to_dict()                 # «сейчас» на входе; время ведём в днях от него
        days = {c: 0. for c in origin}
        now = dict(origin)
        rngs = {c: case_rng(self.seed, self.rng_key(c)) for c in log.case_ids}
        latent, process = getattr(self, 'latent', None), getattr(self, 'measurements', None)
        side = {}                                   # свои потоки скрытого состояния и замеров

        def side_rng(kind, c):
            if (kind, c) not in side:
                side[kind, c] = case_rng(self.seed, [kind, self.rng_key(c)])
            return side[kind, c]
        z = {}                                      # скрытое состояние объектов
        arrived = set()                             # вошли в новое состояние на прошлом шаге
        n_steps = {c: 0 for c in log.case_ids}
        observation = log.observation.set_index('case_id')[['end', 'event', 'reason']].to_dict('index')
        events = log.events.loc[log.events.timestamp <= log.events.case_id.map(log.now)]
        static = set(log.cases.columns)
        recorded = (log.measurements.sort_values('timestamp', kind='stable')
                    .groupby(['case_id', 'feature']).value.last().to_dict())
        new_events, new_measures = [], []
        by_case = {'events': {}, 'measures': {}, 'truth': {}}   # новое по объектам: _view без полного прохода
        truth_rows, truth_last = [], {}
        state = DefaultStreamData.current(log).set_index('case_id').state.to_dict()
        active = [c for c in log.case_ids if c in state and state[c] not in terminals]
        step_no = 0
        view_cache = {}
        prior_truth = getattr(log, 'truth', None)
        while active:
            if max_steps is not None:
                done = [c for c in active if n_steps[c] >= max_steps]
                for c in done:
                    observation[c].update(event=0, reason='max_steps')
                active = [c for c in active if n_steps[c] < max_steps]
                if not active:
                    break
            view = self._view(log, events, by_case, active, now, view_cache)
            view.truth = pd.DataFrame([t for c in active for t in by_case['truth'].get(c, ())], columns=TRUTH_COLUMNS)
            X = self.data.at(view, rng=[rngs[c] for c in active], **kw)
            X = X.set_index('case_id').loc[active].reset_index()
            n_measures = len(new_measures)
            self._record(X, now, recorded, static, new_measures, entry=step_no > 0, only=arrived,
                         exclude=set(getattr(latent, 'names', ())))
            if latent is not None:
                X = self._latent(X, z, arrived, prior_truth, view, side_rng)
            if process is not None and getattr(process, 'at_entry', False) and arrived:
                rows = X.loc[X.case_id.isin(arrived)]
                for x in rows.to_dict('records'):
                    self._measure(process, x, now[x['case_id']], side_rng('measure', x['case_id']),
                                  recorded, new_measures)
                for m in new_measures[n_measures:]:
                    by_case['measures'].setdefault(m[0], []).append(m)
                n_measures = len(new_measures)
                if len(rows):                    # шаг должен видеть замер при входе
                    view = self._view(log, events, by_case, active, now, view_cache)
                    view.truth = pd.DataFrame([t for c in active for t in by_case['truth'].get(c, ())],
                                              columns=TRUTH_COLUMNS)
                    X = self.data.at(view, rng=[rngs[c] for c in active], **kw)
                    X = X.set_index('case_id').loc[active].reset_index()
                    if latent is not None:
                        X = X.assign(**{n: [z[c][n] for c in X.case_id] for n in latent.names})
            arrived = set()
            H = pd.DataFrame(self.hidden(X, log=view, **kw))
            for row in H.itertuples(index=False):
                c = row[0]
                for name, value in zip(H.columns[1:], row[1:]):
                    if not _same(truth_last.get((c, name), _MISSING), value):
                        truth_last[c, name] = value
                        item = (c, now[c], name, value)
                        truth_rows.append(item)
                        by_case['truth'].setdefault(c, []).append(item)
            for m in new_measures[n_measures:]:
                by_case['measures'].setdefault(m[0], []).append(m)
            n_measures = len(new_measures)
            moves = pd.DataFrame(self.step(X, [rngs[c] for c in X.case_id], log=view, **kw))
            if not {'case_id', 'dst', 'dt'} <= set(moves.columns):
                raise ValueError('step must return columns case_id, dst, dt')
            moves = moves.set_index('case_id').reindex(active)
            attributes = [m for m in moves.columns if m not in ('dst', 'dt', 'reason')]
            rows_x = X.set_index('case_id', drop=False).to_dict('index') if (process or latent) else {}
            still = []
            for c, move in moves.iterrows():
                dst, dt = move['dst'], float(move['dt'])
                reason = move.get('reason') if 'reason' in moves else None
                dst = None if dst is None or (isinstance(dst, float) and np.isnan(dst)) else dst
                if dst is None and not np.isfinite(dt):
                    observation[c].update(end=now[c], event=0, reason=reason or 'dead_end')
                    continue
                if process is not None:          # замер раньше перехода: время идёт до замера, шаг — заново
                    x = rows_x[c]
                    tau = float(process.next_time(x, side_rng('measure', c)))
                    if not tau > 0:
                        raise ValueError('MeasurementProcess.next_time must be positive (inf: no more measurements)')
                    if tau < dt:
                        elapsed = days[c] + tau
                        if horizon is not None and elapsed > horizon:
                            now[c] = origin[c] + horizon*DAY
                            observation[c].update(end=now[c], event=0, reason='horizon')
                            continue
                        days[c] = elapsed
                        now[c] = origin[c] + elapsed*DAY
                        if latent is not None:
                            z[c] = _check(latent, latent.evolve(z[c], x, tau, side_rng('latent', c)))
                        x = dict(x, elapsed=float(x['elapsed']) + tau, time=now[c], **z.get(c, {}))
                        self._measure(process, x, now[c], side_rng('measure', c), recorded, new_measures)
                        for m in new_measures[n_measures:]:
                            by_case['measures'].setdefault(m[0], []).append(m)
                        n_measures = len(new_measures)
                        observation[c].update(end=now[c])
                        still.append(c)
                        continue
                if latent is not None and np.isfinite(dt):
                    z[c] = _check(latent, latent.evolve(z[c], rows_x[c], dt, side_rng('latent', c)))
                if not np.isfinite(dt) or dt < 0:
                    raise ValueError('Generator returned an invalid duration')
                if max_steps is None and dt <= 0 and dst is not None:
                    raise ValueError('Unlimited steps require strictly advancing time')
                elapsed = days[c] + dt
                if horizon is not None and elapsed > horizon:
                    now[c] = origin[c] + horizon*DAY
                    observation[c].update(end=now[c], event=0, reason='horizon')
                    continue
                days[c] = elapsed
                arrival = now[c] = origin[c] + elapsed*DAY
                if dst is None:
                    observation[c].update(end=arrival, event=0, reason=reason or 'lost')
                    continue
                new_events.append((c, dst, arrival))
                n_steps[c] += 1
                arrived.add(c)
                for name in attributes:          # атрибуты события из step — в истину
                    item = (c, arrival, name, move[name])
                    truth_rows.append(item)
                    by_case['truth'].setdefault(c, []).append(item)
                by_case['events'].setdefault(c, []).append((c, dst, arrival))
                if dst in terminals:
                    observation[c].update(end=arrival, event=1, reason='')
                else:
                    observation[c].update(end=arrival, event=0, reason='')
                    still.append(c)
            active = still
            step_no += 1
        added = pd.DataFrame(new_events, columns=['case_id', 'activity', 'timestamp'])
        all_events = concat_rows([events, added]) if len(added) else events.reset_index(drop=True)
        all_events = all_events.sort_values(['timestamp'], kind='stable')
        present = set(all_events.case_id)
        all_events = all_events.set_index('case_id').loc[[c for c in log.case_ids if c in present]].reset_index()
        measures = pd.DataFrame(new_measures, columns=MEASUREMENT_COLUMNS)
        measurements = concat_rows([log.measurements, measures]) if len(measures) else log.measurements.copy()
        obs = pd.DataFrame([dict(case_id=c, **observation[c]) for c in log.case_ids],
                           columns=['case_id', 'end', 'event', 'reason'])
        obs['event'] = obs.event.astype(int)
        result = EventLog(all_events[['case_id', 'activity', 'timestamp']], log.cases.copy(), measurements,
                          pd.Series(obs.set_index('case_id').end), obs, self.output_rules(log))
        prior = getattr(log, 'truth', None)
        truth = pd.DataFrame(truth_rows, columns=TRUTH_COLUMNS)
        if prior is not None and len(prior):
            truth = pd.concat([prior[TRUTH_COLUMNS], truth], ignore_index=True)
        return result, truth

    def output_rules(self, log):
        """Правила трассы (``rules``) у сгенерированного журнала: по умолчанию — правила входного."""
        return None if log.rules is None else dict(log.rules)

    def _latent(self, X, z, arrived, prior_truth, view, side_rng):
        """Добавить скрытое состояние в X: ``init`` у новых объектов, ``update`` у вошедших в состояние."""
        from .dynamics import latent_start
        latent = self.latent
        new = X.loc[~X.case_id.isin(list(z))]
        if len(new):
            z.update(latent_start(latent, new, prior_truth, lambda c: side_rng('latent', c), log=view))
        for x in X.loc[X.case_id.isin(arrived)].to_dict('records'):
            c = x['case_id']
            z[c] = _check(latent, latent.update(z[c], dict(x, **z[c]), side_rng('latent', c)))
        return X.assign(**{n: [z[c][n] for c in X.case_id] for n in latent.names})

    def _measure(self, process, x, t, rng, recorded, out):
        """Замер ``process.sample(x)`` в момент ``t``: значения (без NaN) — в журнал."""
        c = x['case_id']
        for name, value in dict(process.sample(x, rng) or {}).items():
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            recorded[c, name] = value
            out.append((c, t, name, value))

    def _view(self, log, events, by_case, active, now, cache=None):
        ids = set(active)
        # Активных объектов со временем только меньше: таблицы журнала сужаются один раз при
        # изменении набора, а не фильтруются целиком на каждом шаге. Встроенному StreamData с
        # заданными признаками нужны только их замеры.
        cache = {} if cache is None else cache
        if not cache:
            ms = log.measurements
            builder = getattr(self.data, 'history_features', None)
            if (type(self.data) is DefaultStreamData and self.data.features is not None
                    and (builder is None or type(builder) is DefaultHistoryFeatures)):
                ms = ms.loc[ms.feature.isin(self.data._log_features(log) or ())]
            cache.update(ids=None, ev=events, ms=ms)
        if cache['ids'] != ids:
            cache['ev'] = cache['ev'].loc[cache['ev'].case_id.isin(ids)]
            cache['ms'] = cache['ms'].loc[cache['ms'].case_id.isin(ids)]
            cache['ids'] = ids
        base = cache['ev']
        added = pd.DataFrame([e for c in active for e in by_case['events'].get(c, ())],
                             columns=['case_id', 'activity', 'timestamp'])
        ev = concat_rows([base, added]) if len(added) else base
        ms = cache['ms']
        extra = pd.DataFrame([m for c in active for m in by_case['measures'].get(c, ())], columns=MEASUREMENT_COLUMNS)
        ms = concat_rows([ms, extra]) if len(extra) else ms
        ends = pd.Series({c: now[c] for c in active})
        obs = pd.DataFrame(dict(case_id=active, end=[now[c] for c in active], event=0, reason=''))
        view = EventLog.__new__(EventLog)        # без пересчёта last_seen: «сейчас» задаём явно
        view.events, view.cases, view.measurements = ev, log.cases.loc[log.cases.index.isin(ids)], ms
        view.last_seen, view.observation, view.rules = ends, obs, log.rules
        return view

    def _record(self, X, now, recorded, static, out, entry, only=None, exclude=()):
        """Признаки X, отличные от записанных, — замерами на момент входа в состояние (только у
        объектов ``only``, вошедших на прошлом шаге: после замера между событиями X не пишется)."""
        if not entry:          # на старте признаки взяты из журнала: писать нечего
            return
        derived = (set(getattr(self.data, 'derived', ())) | set(getattr(self.data, 'hidden', ())) | set(RESERVED)
                   | static | set(exclude))
        names = [c for c in X.columns if c not in derived
                 and not (c.endswith('_age') or c.endswith('_n')) and not c.startswith('history_')]
        for row in X[['case_id', *names]].itertuples(index=False):
            c = row[0]
            if only is not None and c not in only:
                continue
            for name, value in zip(names, row[1:]):
                if value is None or (isinstance(value, float) and np.isnan(value)):
                    continue
                if recorded.get((c, name)) != value:
                    recorded[c, name] = value
                    out.append((c, now[c], name, value))


class ModelGenerator(LogGenerator):
    """Генерация по модели: ``step = selector.select(X, model.predict(X), rng)``.

    ``model`` — :class:`~survpm.ProcessModel` или любая модель с ``predict(X)`` и ``network``
    (например :class:`~survpm.ChoiceThenTimeModel`). ``selector`` — правило выбора
    (по умолчанию :class:`~survpm.SampleSelector`), ``data`` — признаки (по умолчанию
    :class:`~survpm.streamdata.DefaultStreamData` с построителем истории модели).
    """
    def __init__(self, model, selector=None, data=None, seed=None, **kw):
        selector = selector if selector is not None else SampleSelector()
        if data is None:
            from .selection import selector_features
            data = DefaultStreamData(getattr(model, 'history_features', None),
                                     at=getattr(model, 'features_at', 'entry'),
                                     features=selector_features(selector, getattr(model, 'feature_columns', None)))
        super().__init__(data, seed, model.network.terminals, **kw)
        self.model = model
        self.selector = selector

    def start_log(self, n, t="2025-01-01"):
        """``generate(n)``: ``n`` новых объектов в единственном старте сети модели в момент ``t``."""
        starts = list(self.model.network.starts)
        if len(starts) != 1:
            raise ValueError(f'The model network has {len(starts)} start states {starts}: '
                             'pass EventLog.start(n, state) to choose one')
        return EventLog.start(n, starts[0], t)

    def output_rules(self, log):
        """Правила входного журнала; если их нет (``EventLog.start`` без ``rules``) — правила обучающего
        журнала модели, иначе старты и терминалы её сети. Тогда ``discover``, метрики и ``fit`` работают
        с синтетикой без ``prepare``."""
        if log.rules:
            return dict(log.rules)
        train = getattr(self.model, 'train_log', None)
        if train is not None and train.rules:
            return dict(train.rules)
        net = self.model.network
        return {'starts': list(net.starts), 'terminals': list(net.terminals)}

    def step(self, X, rng, log=None, **kw):
        return self.selector.select(X, self.model.predict(X, log=log, check_features=False), rng, model=self.model)


class MixtureGenerator(LogGenerator):
    """Смесь моделей: у каждого объекта свой профиль, по нему — своя модель шага.

    ``models`` — словарь ``{профиль: модель}`` (у моделей могут быть разные сети и параметры).
    Профиль выбирается один раз на объект: по ``weights`` (доли профилей, по умолчанию поровну)
    из потока этого объекта, или функцией ``assign(x) → профиль`` от строки X на старте (статические
    признаки). Профиль пишется в истину под именем ``truth_name`` (``SimulationResult.truth``,
    ``result.case_truth("profile")``) и не попадает в журнал и признаки обучаемой модели; модели шага
    его видят в X. ``selector`` — общий для всех профилей.
    """
    def __init__(self, models, weights=None, assign=None, selector=None, data=None, seed=None,
                 truth_name='profile', **kw):
        if not models:
            raise ValueError('At least one model is required')
        self.models = dict(models)
        self.profiles = list(self.models)
        w = pd.Series(weights if weights is not None else {p: 1. for p in self.profiles}, dtype=float)
        w = w.reindex(self.profiles).fillna(0.)
        if (w < 0).any() or w.sum() <= 0:
            raise ValueError('Profile weights must be non-negative with a positive sum')
        self.weights = (w / w.sum()).to_numpy()
        self.assign = assign
        self.truth_name = truth_name
        first = self.models[self.profiles[0]]
        if data is None:
            data = DefaultStreamData(getattr(first, 'history_features', None),
                                     at=getattr(first, 'features_at', 'entry'))
        terminals = set().union(*(m.network.terminals for m in self.models.values()))
        super().__init__(data, seed, terminals, **kw)
        self.selector = selector if selector is not None else SampleSelector()

    def profile(self, case_id, x):
        """Профиль объекта: ``assign(x)`` или розыгрыш по ``weights`` из отдельного потока объекта."""
        if self.assign is not None:
            p = self.assign(x)
            if p not in self.models:
                raise ValueError(f'assign returned unknown profile {p!r}; profiles: {self.profiles}')
            return p
        rng = case_rng(self.seed, ['profile', self.rng_key(case_id)])
        return self.profiles[int(rng.choice(len(self.profiles), p=self.weights))]

    def _profiles(self, X, log=None):
        known = {}
        truth = getattr(log, 'truth', None)
        if truth is not None and len(truth):
            rows = truth.loc[truth.name == self.truth_name]
            known = dict(zip(rows.case_id, rows.value))
        return [known[c] if c in known else self.profile(c, row)
                for c, row in zip(X.case_id, X.to_dict('records'))]

    def hidden(self, X, log=None, **kw):
        H = super().hidden(X, log=log, **kw)
        return H.assign(**{self.truth_name: self._profiles(X, log)})

    def step(self, X, rng, log=None, **kw):
        X = X.assign(**{self.truth_name: self._profiles(X, log)})
        parts = []
        for p, rows in X.groupby(self.truth_name, sort=False).groups.items():
            idx = list(rows)
            sub = X.loc[idx].reset_index(drop=True)
            model = self.models[p]
            steps = model.predict(sub, log=log, check_features=False)
            parts.append(self.selector.select(sub, steps, [rng[i] for i in idx], model=model))
        moves = pd.concat(parts, ignore_index=True)
        return moves.set_index('case_id').loc[list(X.case_id)].reset_index()
