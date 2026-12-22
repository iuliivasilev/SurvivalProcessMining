"""Несколько одновременно работающих компонентов одной системы: :class:`CompositeProcess`.

Отдельно от :class:`~survpm.ProcessModel`: у каждого компонента (диск, память, процессор) своя модель
шага (:class:`~survpm.StepModel`: ``ChoiceThenTimeModel``, обученная ``ProcessModel`` или своя) и своё
состояние, время — общее для системы. Схема одного шага системы::

    для каждого живого компонента: X = его состояние, elapsed, признаки системы,
                                    state_<другой компонент>, общие признаки, скрытое z
                                    → model.predict(X) → кандидат (куда, через сколько)
    происходит самый ранний кандидат; остальные разыгрываются заново на следующем шаге
    (условно на прошедшее elapsed — как после замера между событиями)

Так интенсивность компонента может зависеть от состояний других (колонки ``state_<имя>``) и от общих
ресурсов (``shared``: признаки по состояниям всех компонентов; ``capacity``: не больше n компонентов
одновременно в состоянии). Система останавливается по правилу ``stop`` (первый отказ, все, своё).
Журнал системы — события всех компонентов вперемешку; источник события — в истине (``name="source"``),
в журнале его можно скрыть (``label="state"``) для экспериментов по атрибуции::

    disk = survpm.ChoiceThenTimeModel([dict(src="ok", dst="worn", p=1., dist=("exponential", {"mean": 30.})),
                                       dict(src="worn", dst="failed", p=1., dist=("exponential", {"mean": 10.}))])
    cpu = survpm.ChoiceThenTimeModel([dict(src="ok", dst="failed", p=1.,
                                           dist=("exponential", {"mean": lambda x: 20. if x["state_disk"] == "ok" else 5.}))])
    system = survpm.composite.CompositeProcess({"disk": disk, "cpu": cpu}, stop="any", noise_rate=.5, seed=1)
    res = system.simulate(500, censoring=survpm.StudyEnd(days=60))
    res.observed                         # события disk:worn, cpu:failed, … и шум
    survpm.composite.event_sources(res)            # каждое событие с истинным источником
    system.component_log(res, "cpu")     # журнал одного компонента (+ state_disk замерами) для обучения
    system.forecast([10, 30])            # P(первый отказ компонента k к t) симуляцией
"""
import numpy as np
import pandas as pd

from .eventlog import EventLog, MEASUREMENT_COLUMNS
from .experiment import TRUTH_COLUMNS, SimulationResult, describe_object, environment
from .generation import case_rng
from .streamdata import frame

DAY = pd.Timedelta(1, unit='D')


class CompositeProcess:
    """Система из нескольких компонентов, работающих одновременно.

    * ``components`` — ``{имя: модель шага}``; у модели ``network`` (старт — первый из ``starts``,
      терминалы — отказ компонента) и ``predict(X)``. ``start`` — ``{имя: состояние}`` вместо стартов сетей.
    * X компонента: ``case_id`` (система), ``state``, ``elapsed`` (дни в состоянии), ``time``, статические
      признаки системы, ``system_elapsed`` (дни от старта системы), ``state_<другой>`` — состояния
      остальных компонентов, признаки ``shared(states, x) → dict`` (общие ресурсы: нагрузка, число
      занятых), скрытое ``z`` системы (``latent`` — :class:`~survpm.dynamics.LatentModel`; ``update`` вызывается
      после каждого события системы с ``x = {component, state, state_<имя>…}``, ``evolve`` — перед ним).
    * ``capacity`` — ``{состояние: n}``: в состояние нельзя войти, если в нём уже n компонентов (выход
      получает вес 0, остальные нормируются; если выходов нет — компонент ждёт следующего события системы).
    * ``stop`` — ``"any"`` (первый компонент в терминале: исход ``"<имя>:<состояние>"``), ``"all"`` (все
      компоненты в терминалах; исход — последний) или функция ``states → исход | None``.
    * ``noise_rate`` — фоновые события в день (пуассоновский поток, не меняют состояния), ``noise_activities``
      — их названия ``{название: вероятность}`` или список; источник — ``"noise"``.
    * ``label`` — название события в журнале: ``"prefixed"`` (``"disk:worn"``) или ``"state"`` (``"worn"``,
      источник скрыт: его восстанавливают по журналу, проверка — :func:`survpm.metrics.source_recovery`).
    * ``seed`` — у каждой пары (система, компонент) свой поток случайных чисел.
    """

    def __init__(self, components, start=None, shared=None, capacity=None, stop='any', latent=None,
                 noise_rate=0., noise_activities=None, label='prefixed', seed=None):
        if not components:
            raise ValueError('At least one component is required')
        if label not in ('prefixed', 'state'):
            raise ValueError('label: "prefixed" or "state"')
        if not (stop in ('any', 'all') or callable(stop)):
            raise ValueError('stop: "any", "all" or a function states -> outcome | None')
        self.components = dict(components)
        self.names = list(self.components)
        start = dict(start or {})
        self.start = {c: start.get(c, m.network.starts[0]) for c, m in self.components.items()}
        self.terminals = {c: set(m.network.terminals) for c, m in self.components.items()}
        self.shared, self.capacity, self.stop, self.latent = shared, dict(capacity or {}), stop, latent
        self.noise_rate = float(noise_rate)
        acts = noise_activities if noise_activities is not None else {'noise': 1.}
        self.noise_activities = dict(acts) if isinstance(acts, dict) else {a: 1. for a in acts}
        self.label, self.seed = label, seed
        self._validate()

    def _validate(self):
        """Совместимость компонентов (вызывается при создании): ошибки — сразу, а не в середине симуляции."""
        for c, m in self.components.items():
            if not callable(getattr(m, 'predict', None)) or getattr(m, 'network', None) is None:
                raise TypeError(f'Component {c!r}: needs predict(X) and network (a StepModel or a fitted ProcessModel)')
            if self.label == 'prefixed' and ':' in str(c):
                raise ValueError(f'Component name {c!r} contains ":" (event labels are "<component>:<state>")')
        unknown = set(self.start) - set(self.components)
        if unknown:
            raise ValueError(f'start names unknown components {sorted(unknown)}; components: {self.names}')
        states = {}
        for c, m in self.components.items():
            states[c] = set(m.network.states)
            if self.start[c] not in states[c]:
                raise ValueError(f'Component {c!r}: start state {self.start[c]!r} is not in its network {sorted(states[c])}')
            if not self.terminals[c]:
                raise ValueError(f'Component {c!r} has no terminal states')
        everything = set().union(*states.values())
        for st, cap in self.capacity.items():
            if st not in everything:
                raise ValueError(f'capacity: state {st!r} is not a state of any component')
            if not isinstance(cap, (int, np.integer)) or cap < 1:
                raise ValueError(f'capacity[{st!r}] must be a positive integer, got {cap!r}')
        labels = {self.event_label(c, x) for c in self.names for x in states[c]}
        clash = labels & set(self.noise_activities)
        if clash:
            raise ValueError(f'noise_activities {sorted(clash)} coincide with component events: sources would be ambiguous')
        if self.latent is not None:
            for method in ('init', 'update', 'evolve'):
                if not callable(getattr(self.latent, method, None)):
                    raise TypeError(f'latent must be a LatentModel (missing {method})')

    def check(self, n=5, x=None):
        """Короткая пробная симуляция ``n`` систем: ``shared`` возвращает словарь, шаги компонентов
        считаются на X системы, исход определяется. Таблица ``check, status, message`` (как
        :mod:`survpm.testing`); AssertionError при ошибке."""
        rows = []
        if self.shared is not None:
            probe = self.shared(dict(self.start), dict(x or {}, system_elapsed=0.))
            ok = isinstance(probe, dict)
            rows.append(dict(check='shared', status='ok' if ok else 'failed',
                             message='returns a dict' if ok else f'shared must return a dict, got {type(probe).__name__}'))
            if not ok:
                raise AssertionError(rows[-1]['message'])
            collide = {k for k in probe if k in ('case_id', 'state', 'elapsed', 'time', 'system_elapsed')
                       or k in {f'state_{c}' for c in self.names}}
            if collide:
                raise AssertionError(f'shared overwrites reserved columns {sorted(collide)}')
        systems = pd.DataFrame([dict(x or {})] * n, index=pd.Index([f'check{i}' for i in range(n)], name='case_id'))
        result = self.simulate(systems=systems, horizon=365., max_events=200)
        reasons = result.complete.observation.reason.value_counts().to_dict()
        rows.append(dict(check='simulate', status='ok', message=f'{n} systems: stop reasons {reasons}'))
        return pd.DataFrame(rows, columns=['check', 'status', 'message'])

    def __repr__(self):
        return f'CompositeProcess(components={self.names}, stop={self.stop!r}, label={self.label!r})'

    # --- названия событий ---------------------------------------------------------------------
    def event_label(self, component, state):
        """Название события в журнале."""
        return f'{component}:{state}' if self.label == 'prefixed' else state

    def state_of(self, component, label):
        """Состояние компонента по названию события."""
        prefix = f'{component}:'
        return label[len(prefix):] if self.label == 'prefixed' and str(label).startswith(prefix) else label

    # --- генерация -------------------------------------------------------------------------------
    def simulate(self, n=None, systems=None, t0='2025-01-01', censoring=None, censoring_seed=None,
                 horizon=None, max_events=10_000, prefix='sys-'):
        """Синтетический эксперимент: :class:`~survpm.experiment.SimulationResult`.

        ``n`` систем или ``systems`` — таблица статических признаков (индекс — ``case_id``); ``t0`` —
        старт; ``censoring`` — правило цензуры поверх полных траекторий; ``horizon`` — дни;
        ``max_events`` — предел событий компонентов на систему. В ``complete``/``observed`` — события всех
        компонентов и шум, ``observation.event = 1`` — система остановилась по ``stop``. Истина:
        ``source`` каждого события, ``outcome`` системы, скрытое ``z``.
        """
        if systems is None:
            if n is None:
                raise ValueError('Pass n or systems')
            systems = pd.DataFrame(index=pd.Index([f'{prefix}{i}' for i in range(n)], name='case_id'))
        systems = systems.copy()
        systems.index.name = 'case_id'
        t0 = pd.Timestamp(t0)
        t0 = t0.tz_localize('UTC') if t0.tzinfo is None else t0.tz_convert('UTC')
        complete, truth, obs = self._run(systems, t0, horizon, max_events)
        log = EventLog(complete[['case_id', 'activity', 'timestamp']], systems,
                       pd.DataFrame(columns=MEASUREMENT_COLUMNS), None, obs, None)
        observed = log.censor(censoring, seed=censoring_seed) if censoring is not None else log
        config = dict(generator=describe_object(self), components={c: describe_object(m) for c, m in self.components.items()},
                      seed=self.seed, censoring=describe_object(censoring), censoring_seed=censoring_seed,
                      horizon=horizon, max_events=max_events, n_cases=len(systems), t0=str(t0),
                      start=dict(self.start), capacity=dict(self.capacity or {}), stop=self.stop if isinstance(self.stop, str)
                      else f'<function {getattr(self.stop, "__qualname__", "stop")}>',
                      noise_rate=self.noise_rate, noise_activities=dict(self.noise_activities or {}), label=self.label,
                      shared=None if self.shared is None else f'<function {getattr(self.shared, "__qualname__", "shared")}>',
                      latent=describe_object(self.latent), **environment())
        return SimulationResult(observed=observed, complete=log, truth=truth, config=config)

    def _sample(self, step, rng, forbidden):
        if step.empty:
            return None, np.inf
        if not forbidden:
            dst, dt = step.sample(rng)
            return dst, float(dt)
        p = np.asarray(step.p, float).copy()
        for j, d in enumerate(step.dst):
            if d in forbidden:
                p[j] = 0.
        if p.sum() <= 0:
            return None, np.inf                  # все выходы заняты: ждать события системы
        j = int(rng.choice(len(p), p=p / p.sum()))
        return step.dst[j], float(step.sample_time(j, rng))

    def _outcome(self, states, alive, last):
        if callable(self.stop):
            return self.stop(dict(states))
        if self.stop == 'any':
            return f'{last[0]}:{last[1]}' if last is not None and last[1] in self.terminals[last[0]] else None
        return f'{last[0]}:{last[1]}' if not alive else None

    def _run(self, systems, t0, horizon, max_events):
        names, ids = self.names, list(systems.index)
        static = systems.to_dict('index')
        rng = {(s, c): case_rng(self.seed, [c, s]) for s in ids for c in names}
        state = {s: dict(self.start) for s in ids}
        entered = {s: {c: 0. for c in names} for s in ids}
        alive = {s: {c for c in names if self.start[c] not in self.terminals[c]} for s in ids}
        now = {s: 0. for s in ids}
        count = {s: 0 for s in ids}
        rows = [(s, self.event_label(c, self.start[c]), 0., c) for s in ids for c in names]
        truth = []
        obs = {s: dict(end=0., event=0, reason='') for s in ids}
        z = {}
        latent = self.latent
        if latent is not None:
            from .dynamics import _check_z
            for s in ids:
                x0 = dict(static[s], case_id=s, **{f'state_{c}': state[s][c] for c in names})
                z[s] = _check_z(latent, latent.init(x0, case_rng(self.seed, ['latent', s])))
                truth += [(s, 0., k, v) for k, v in z[s].items()]
        active = [s for s in ids if alive[s]]
        for s in ids:
            if not alive[s]:
                obs[s].update(event=1, reason='')
        while active:
            best = {s: (np.inf, None, None) for s in active}
            for c in names:
                part = [s for s in active if c in alive[s]]
                if not part:
                    continue
                X = frame(pd.DataFrame([self._x(s, c, state, entered, now, static, z, t0) for s in part]))
                steps = self.components[c].predict(X, check_features=False)
                for s, step in zip(part, steps):
                    forbidden = self._forbidden(state[s], c)
                    dst, dt = self._sample(step, rng[s, c], forbidden)
                    if dst is not None and dt < best[s][0]:
                        best[s] = (dt, c, dst)
            still = []
            for s in active:
                dt, c, dst = best[s]
                if c is None:
                    obs[s].update(end=now[s], event=0, reason='dead_end')
                    continue
                if horizon is not None and now[s] + dt > horizon:
                    obs[s].update(end=float(horizon), event=0, reason='horizon')
                    continue
                if latent is not None:
                    from .dynamics import _check_z
                    before = dict(z[s])
                    lrng = case_rng(self.seed, ['latent', s, count[s]])
                    x = dict(static[s], case_id=s, **{f'state_{k}': v for k, v in state[s].items()})
                    z[s] = _check_z(latent, latent.evolve(z[s], x, dt, lrng))
                now[s] += dt
                state[s][c], entered[s][c] = dst, now[s]
                count[s] += 1
                rows.append((s, self.event_label(c, dst), now[s], c))
                if latent is not None:
                    x = dict(static[s], case_id=s, component=c, state=dst,
                             **{f'state_{k}': v for k, v in state[s].items()})
                    new = _check_z(latent, latent.update(z[s], x, lrng))
                    truth += [(s, now[s], k, v) for k, v in new.items() if before.get(k) != v]
                    z[s] = new
                if dst in self.terminals[c]:
                    alive[s].discard(c)
                outcome = self._outcome(state[s], alive[s], (c, dst))
                if outcome is not None:
                    obs[s].update(end=now[s], event=1, reason='')
                    truth.append((s, now[s], 'outcome', outcome))
                    continue
                if not alive[s]:
                    obs[s].update(end=now[s], event=0, reason='all_stopped')
                    continue
                if count[s] >= max_events:
                    obs[s].update(end=now[s], event=0, reason='max_steps')
                    continue
                obs[s]['end'] = now[s]
                still.append(s)
            active = still
        for s in ids:                             # фон: события в [старт, конец], состояния не меняют
            if self.noise_rate > 0 and obs[s]['end'] > 0:
                r = case_rng(self.seed, ['noise', s])
                k = r.poisson(self.noise_rate * obs[s]['end'])
                acts, p = list(self.noise_activities), np.asarray(list(self.noise_activities.values()), float)
                for t in np.sort(r.uniform(0, obs[s]['end'], k)):
                    rows.append((s, acts[int(r.choice(len(acts), p=p / p.sum()))], float(t), 'noise'))
        events = pd.DataFrame(rows, columns=['case_id', 'activity', 'days', 'source'])
        events['timestamp'] = t0 + pd.to_timedelta(events.days, unit='D')
        order = {s: i for i, s in enumerate(ids)}
        events = (events.assign(_o=events.case_id.map(order)).sort_values(['_o', 'days'], kind='stable')
                  .drop(columns=['_o', 'days']).reset_index(drop=True))
        source = pd.DataFrame(dict(case_id=events.case_id, timestamp=events.timestamp, name='source',
                                   value=events.source))
        extra = pd.DataFrame(truth, columns=['case_id', 'days', 'name', 'value'])
        extra['timestamp'] = t0 + pd.to_timedelta(extra.days.astype(float), unit='D')
        truth = pd.concat([source, extra[TRUTH_COLUMNS]], ignore_index=True)
        # конец наблюдения переводится в дату тем же способом, что и времена событий: иначе округление
        # до наносекунд у них разное и терминальное событие может оказаться позже end
        ends = t0 + pd.to_timedelta(np.array([float(obs[s]['end']) for s in ids]), unit='D')
        observation = pd.DataFrame(dict(case_id=ids, end=ends, event=[int(obs[s]['event']) for s in ids],
                                        reason=[obs[s]['reason'] for s in ids]))
        return events, truth, observation

    def _x(self, s, c, state, entered, now, static, z, t0):
        x = dict(static[s])
        x.update(case_id=s, state=state[s][c], elapsed=now[s] - entered[s][c], time=t0 + now[s] * DAY,
                 system_elapsed=now[s])
        x.update({f'state_{k}': v for k, v in state[s].items() if k != c})
        if self.shared is not None:
            x.update(self.shared(dict(state[s]), dict(x)))
        if z:
            x.update(z[s])
        return x

    def _forbidden(self, states, c):
        if not self.capacity:
            return set()
        occupied = pd.Series([v for k, v in states.items() if k != c]).value_counts()
        return {st for st, cap in self.capacity.items() if occupied.get(st, 0) >= cap}

    # --- журналы компонентов и прогноз ----------------------------------------------------------
    def component_log(self, result, component, observed=True, context=True):
        """Журнал одного компонента: его события (``activity`` — состояние компонента), конец наблюдения
        — конец наблюдения системы, ``event = 1``, если компонент дошёл до своего терминала. С ``context``
        состояния остальных компонентов — замеры ``state_<имя>`` в моменты их смены: так обучают модель
        компонента с зависимостью от других (``fit(..., features=["state_disk"], time_varying=True)``).
        Источник событий берётся из истины (по журналу со скрытым источником — сначала восстановите его).
        """
        if component not in self.components:
            raise ValueError(f'Unknown component {component!r}; components: {self.names}')
        events = event_sources(result, observed)
        events = events.loc[events.source != 'noise']
        events = events.assign(state=[self.state_of(c, a) for c, a in zip(events.source, events.activity)])
        own = events.loc[events.source == component, ['case_id', 'state', 'timestamp']].rename(columns={'state': 'activity'})
        log = result.observed if observed else result.complete
        obs = log.observation.set_index('case_id')
        last = own.groupby('case_id').activity.last()
        done = last.isin(self.terminals[component])
        present = set(own.case_id)
        ids = [c for c in log.case_ids if c in present]
        observation = pd.DataFrame(dict(case_id=ids, end=obs.end.reindex(ids).to_numpy(),
                                        event=done.reindex(ids).fillna(False).astype(int).to_numpy(),
                                        reason=np.where(done.reindex(ids).fillna(False), '', 'system_end')))
        measures = pd.DataFrame(columns=MEASUREMENT_COLUMNS)
        if context:
            other = events.loc[events.source != component]
            measures = pd.DataFrame(dict(case_id=other.case_id, timestamp=other.timestamp,
                                         feature='state_' + other.source.astype(str), value=other.state))
        terminals = sorted(self.terminals[component], key=str)
        rules = {'starts': [self.start[component]], 'terminals': terminals}
        out = EventLog(own.reset_index(drop=True), log.cases.reindex(ids), measures.reset_index(drop=True),
                       None, observation, rules)
        return out.prepare(rules)

    def forecast(self, times, n_paths=1000, x=None, seed=None):
        """Первый отказ системы из старта симуляцией ``n_paths`` систем со статическими признаками ``x``:
        таблица ``horizon, outcome, cdf, se`` (F_k(t) = P(остановиться с исходом k к t)) и строки
        ``outcome = "survival"`` (S(t) = 1 − Σ F_k). Шум не нужен и не генерируется."""
        times = np.sort(np.asarray(times, float))
        systems = pd.DataFrame([dict(x or {})] * n_paths, index=pd.Index([f'p{i}' for i in range(n_paths)], name='case_id'))
        twin = CompositeProcess(self.components, self.start, self.shared, self.capacity, self.stop, self.latent,
                                0., None, self.label, self.seed if seed is None else seed)
        _, truth, obs = twin._run(systems, pd.Timestamp('2025-01-01', tz='UTC'), float(times[-1]), 10_000)
        outcome = truth.loc[truth.name == 'outcome'].set_index('case_id').value.reindex(obs.case_id)
        duration = ((obs.end - pd.Timestamp('2025-01-01', tz='UTC')) / DAY).to_numpy(float)
        ended = obs.event.to_numpy() == 1
        rows = []
        for k in sorted(outcome.dropna().unique(), key=str):
            hit = ended & (outcome.to_numpy() == k)
            for t in times:
                F = float((hit & (duration <= t)).mean())
                rows.append(dict(horizon=t, outcome=k, cdf=F, se=float(np.sqrt(F * (1 - F) / n_paths))))
        for t in times:
            S = 1 - float((ended & (duration <= t)).mean())
            rows.append(dict(horizon=t, outcome='survival', cdf=S, se=float(np.sqrt(S * (1 - S) / n_paths))))
        return pd.DataFrame(rows, columns=['horizon', 'outcome', 'cdf', 'se'])


def event_sources(result, observed=True):
    """События журнала (``observed`` или ``complete``) с истинным источником: ``case_id, activity,
    timestamp, source`` (``"noise"`` — фон). Сопоставление по объекту, моменту и названию события."""
    log = result.observed if observed else result.complete
    src = result.truth.loc[result.truth.name == 'source', ['case_id', 'timestamp', 'value']]
    full = result.complete.events[['case_id', 'activity', 'timestamp']].reset_index(drop=True)
    if len(full) != len(src):
        raise ValueError('truth has no source for every event (not a CompositeProcess result?)')
    full = full.assign(source=src.value.to_numpy())
    key = ['case_id', 'timestamp', 'activity']
    full['_k'] = full.groupby(key, sort=False).cumcount()
    ev = log.events[key].reset_index(drop=True)
    ev['_k'] = ev.groupby(key, sort=False).cumcount()
    out = ev.merge(full, on=key + ['_k'], how='left', validate='one_to_one')
    return out.drop(columns='_k')[['case_id', 'activity', 'timestamp', 'source']]


__all__ = ['CompositeProcess', 'event_sources']
