"""Проверка своих реализаций базовых классов одной командой.

Каждая функция ``check_*`` прогоняет реализацию через контракт базового класса и через ту
инфраструктуру, где она используется (обучение, генерация, прогноз, метрики), на небольшом
синтетическом журнале A–D или на вашем журнале. Ответ — таблица ``check, status, message``
(``status``: ``ok``, ``failed``, ``skipped``); при ``raise_errors=True`` (по умолчанию) провал
любой проверки поднимает ``AssertionError`` со списком провалов::

    from survpm.testing import check_edge_model
    check_edge_model(MyEdge)            # класс, объект или имя из реестра

Функции: :func:`check_edge_model`, :func:`check_transition_model`, :func:`check_step_distribution`,
:func:`check_step_model`, :func:`check_history_features`, :func:`check_stream_data`,
:func:`check_selector`, :func:`check_forecaster`, :func:`check_generator`, :func:`check_censoring`,
:func:`check_metric`. Сообщения — на английском, как все выводы библиотеки.
"""
import pickle
import warnings
from copy import deepcopy

import numpy as np
import pandas as pd

__all__ = ['example_log', 'check_edge_model', 'check_transition_model', 'check_step_distribution',
           'check_step_model', 'check_history_features', 'check_stream_data', 'check_selector',
           'check_forecaster', 'check_generator', 'check_censoring', 'check_metric']

TOL = 1e-8


class Skip(Exception):
    """Проверка неприменима к этой реализации (например, нет формулы ``time_cdf``)."""


def example_log(n=200, seed=1):
    """Синтетика A–D после ``prepare`` (цензура, повторы, два выхода из B): журнал для проверок."""
    from .datasets import generate_ad_log
    return generate_ad_log(n, seed)


def _run(checks, raise_errors, title):
    rows = []
    for name, fn in checks:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                fn()
            rows.append((name, 'ok', ''))
        except Skip as e:
            rows.append((name, 'skipped', str(e)))
        except Exception as e:      # noqa: BLE001 — любая ошибка реализации = провал проверки
            rows.append((name, 'failed', f'{type(e).__name__}: {e}'))
    report = pd.DataFrame(rows, columns=['check', 'status', 'message'])
    failed = report.loc[report.status == 'failed']
    if raise_errors and len(failed):
        lines = '\n'.join(f'  - {r.check}: {r.message}' for r in failed.itertuples())
        raise AssertionError(f'{title}: {len(failed)} of {len(report)} checks failed\n{lines}')
    return report


def _expect(condition, message):
    if not condition:
        raise AssertionError(message)


def _state(obj):
    """Снимок состояния объекта для проверки «fit не меняет self»."""
    try:
        return pickle.dumps(obj.__dict__, protocol=4)
    except Exception:       # noqa: BLE001 — несериализуемое состояние не проверяем
        return None


def _small_log(log, n=60):
    return log if len(log.case_ids) <= n else log.select(log.case_ids[:n])


def _midpoint_cut(log):
    """Журнал на момент «сейчас» в середине наблюдения: часть объектов в пути, часть завершена."""
    t = log.events.timestamp.quantile(.5)
    started = log.events.groupby('case_id').timestamp.min()
    return log.cut(t).select(list(started.index[started <= t]))


# --- шаги ---------------------------------------------------------------------------------------

def _step_checks(step, times, rng_seed, prefix=''):
    from .steps import StepDistribution
    checks = []

    def kind():
        _expect(isinstance(step, StepDistribution), f'expected StepDistribution, got {type(step).__name__}')

    def shape():
        _expect(len(step.p) == len(step.dst), f'len(p)={len(step.p)} != len(dst)={len(step.dst)}')
        p = np.asarray(step.p, float)
        if np.isnan(p).all() and len(p):
            raise Skip('probabilities are unknown (sampling-only step)')
        _expect((p >= -TOL).all(), f'negative probabilities {p}')
        _expect(p.sum() <= 1 + 1e-6, f'probabilities sum to {p.sum():.6f} > 1')
        if not step.empty:
            _expect(p.sum() > 0, 'non-empty step with zero total probability')

    def sample():
        rng = np.random.default_rng(rng_seed)
        if step.empty:
            dst, dt = step.sample(rng)
            _expect(dst is None and not np.isfinite(dt), 'empty step must sample (None, inf)')
            return
        for _ in range(20):
            dst, dt = step.sample(rng)
            _expect(dst in list(step.dst) or not len(step.dst), f'sampled exit {dst!r} not in dst {list(step.dst)}')
            _expect(np.isfinite(dt) and dt >= 0, f'sampled time {dt} must be finite and >= 0')

    def reproducible():
        if step.empty:
            raise Skip('empty step')
        a = [step.sample(np.random.default_rng(rng_seed)) for _ in range(2)]
        _expect(a[0] == a[1], f'same seed gave different draws {a}')

    def cdf():
        if step.empty:
            raise Skip('empty step')
        try:
            F = np.asarray(step.time_cdf(times), float)
        except NotImplementedError as e:
            raise Skip(f'time_cdf not implemented ({e}); formula forecasts unavailable') from None
        _expect(F.shape == (len(step.dst), len(times)), f'time_cdf shape {F.shape}, expected {(len(step.dst), len(times))}')
        _expect(((F >= -TOL) & (F <= 1 + TOL)).all(), 'time_cdf outside [0, 1]')
        _expect((np.diff(F, axis=1) >= -1e-9).all(), 'time_cdf decreases in t')
        _expect(np.allclose(F[:, 0], 0, atol=1e-6) if times[0] == 0 else True, 'time_cdf(0) must be 0')

    def mean():
        if step.empty:
            raise Skip('empty step')
        try:
            m = step.mean_time(0)
        except NotImplementedError as e:
            raise Skip(f'mean_time not implemented ({e})') from None
        _expect(np.isfinite(m) and m >= 0, f'mean_time(0)={m} must be finite and >= 0')

    return [(f'{prefix}is a StepDistribution', kind), (f'{prefix}dst/p shape and probabilities', shape),
            (f'{prefix}sample returns (dst, dt >= 0)', sample), (f'{prefix}sample reproducible with a seed', reproducible),
            (f'{prefix}time_cdf shape, range, monotone', cdf), (f'{prefix}mean_time finite', mean)]


def check_step_distribution(step, times=(0., .5, 1., 2., 5., 10.), seed=0, raise_errors=True):
    """Закон шага (:class:`~survpm.StepDistribution`): ``dst``/``p``, ``sample``, ``time_cdf``, ``mean_time``."""
    times = np.asarray(times, float)
    return _run(_step_checks(step, times, seed), raise_errors, f'check_step_distribution({type(step).__name__})')


def check_step_model(model, log=None, n=40, seed=0, raise_errors=True):
    """Модель шага (:class:`~survpm.StepModel`, :class:`~survpm.ProcessModel` или своя с ``predict``):
    ``predict`` по X, шаги, генерация с воспроизводимостью, прогноз. ``log`` — журнал «сейчас» для X
    (по умолчанию объекты генерируются из стартов сети модели)."""
    from .eventlog import EventLog
    from .generation import ModelGenerator
    from .streamdata import DefaultStreamData
    ctx = {}

    def network():
        net = getattr(model, 'network', None)
        _expect(net is not None, 'model.network is required')
        _expect(len(net.starts) > 0 and len(net.terminals) > 0, 'network needs starts and terminals')

    def generate():
        start = EventLog.start(n, model.network.starts[0])
        out = ModelGenerator(model, seed=seed).generate(start, max_steps=200)
        _expect(isinstance(out, EventLog) and len(out.case_ids) == n, 'generate must return all objects')
        again = ModelGenerator(deepcopy(model), seed=seed).generate(start, max_steps=200)
        _expect(out.events.reset_index(drop=True).equals(again.events.reset_index(drop=True)),
                'generation is not reproducible with the same seed')
        ctx['generated'] = out

    def predict():
        source = log if log is not None else ctx.get('generated')
        if source is None:
            raise Skip('no log: generation failed')
        now = _midpoint_cut(source) if log is None else source
        data = DefaultStreamData(getattr(model, 'history_features', None), at=getattr(model, 'features_at', 'entry'))
        X = data.at(now)
        steps = model.predict(X, log=now, check_features=False)
        _expect(len(steps) == len(X), f'predict returned {len(steps)} steps for {len(X)} rows')
        for state, step in zip(X.state, steps):
            if state in model.network.terminals:
                _expect(step.empty, f'terminal state {state!r} must give an empty step')
        X2 = X.copy()
        model.predict(X2, check_features=False)
        _expect(X2.equals(X), 'predict must not change X')
        ctx['steps'] = [s for s in steps if not s.empty][:5]

    def steps():
        if not ctx.get('steps'):
            raise Skip('no non-empty steps')
        for i, step in enumerate(ctx['steps']):
            _run(_step_checks(step, np.array([0., 1., 5.]), seed, f'step {i}: '), True, 'step')

    def forecast():
        source = ctx.get('generated')
        if source is None:
            raise Skip('no log: generation failed')
        from .forecasting import SimulationForecaster
        now = _midpoint_cut(source)
        S = SimulationForecaster(model, n_paths=20, seed=seed).survival(now.select(now.case_ids[:5]), [0., 1., 10.])
        _expect(((S.survival >= 0) & (S.survival <= 1)).all(), 'survival outside [0, 1]')

    return _run([('network with starts and terminals', network), ('generation, reproducible with a seed', generate),
                 ('predict: one step per row, empty at terminals, X unchanged', predict),
                 ('step distributions', steps), ('SimulationForecaster runs', forecast)],
                raise_errors, f'check_step_model({type(model).__name__})')


# --- рёбра и модели переходов -----------------------------------------------------------------

def _edge_instance(edge):
    from .models.edges import EdgeModel, edge_model
    if isinstance(edge, str):
        return edge_model(edge)
    if isinstance(edge, type):
        return edge()
    _expect(isinstance(edge, EdgeModel), f'expected an EdgeModel, its class or name, got {type(edge).__name__}')
    return deepcopy(edge)


def check_edge_model(edge, log=None, seed=0, raise_errors=True):
    """Модель времени ребра (:class:`~survpm.EdgeModel`): ``fit``/``survival`` с признаками и без,
    правдоподобие, ``sample``, ``rate`` для экспоненты, независимость ``fit``; затем то же ребро на всех
    рёбрах :class:`~survpm.ProcessModel`: обучение, ``summary``, генерация, прогноз, NLL."""
    rng = np.random.default_rng(seed)
    n = 300
    d = rng.weibull(1.3, n) * 3 + 1e-3
    e = (rng.random(n) < .7).astype(float)
    Z = rng.normal(size=(n, 2))
    t = np.array([0., .5, 1., 3., 10.])
    ctx = {}

    def make():
        ctx['edge'] = _edge_instance(edge)

    def fit_plain():
        proto = ctx['edge']
        before = _state(proto)
        fitted = proto.fit(d, e)
        _expect(fitted is not None, 'fit must return the fitted model (return self is fine)')
        if before is not None and fitted is not proto:
            _expect(_state(proto) == before, 'fit returned a new object but also changed self')
        ctx['plain'] = fitted

    def survival_plain():
        S = np.asarray(ctx['plain'].survival(t), float)
        _expect(S.shape == (1, len(t)), f'survival(t) without Z must have shape (1, {len(t)}), got {S.shape}')
        _expect(((S >= -TOL) & (S <= 1 + TOL)).all(), 'survival outside [0, 1]')
        _expect((np.diff(S, axis=1) <= 1e-9).all(), 'survival increases in t')
        _expect(abs(S[0, 0] - 1) < 1e-6, f'S(0) must be 1, got {S[0, 0]}')

    def with_features():
        fitted = deepcopy(ctx['edge']).fit(d, e, Z)
        S = np.asarray(fitted.survival(t, Z[:7]), float)
        _expect(S.shape == (7, len(t)), f'survival(t, Z) must have shape (len(Z), len(t)) = (7, {len(t)}), got {S.shape}')
        _expect(((S >= -TOL) & (S <= 1 + TOL)).all(), 'survival with Z outside [0, 1]')

    def likelihood():
        ll = ctx['plain'].log_likelihood(d, e)
        _expect(np.isfinite(ll), f'log_likelihood on training data is {ll} (step S(t)? set discrete = True)')

    def sampling():
        m = ctx['plain']
        a = m.sample(np.random.default_rng(1), None, 0.)
        b = m.sample(np.random.default_rng(1), None, 0.)
        _expect(a == b, 'sample is not reproducible with the same rng seed')
        _expect(np.isfinite(a) and a >= 0, f'sample gave {a}')
        c = m.sample(np.random.default_rng(1), None, 2.)
        _expect(np.isfinite(c) and c >= 0, f'sample with elapsed=2 gave {c}')

    def rate():
        m = ctx['plain']
        if not getattr(m, 'exponential', False):
            raise Skip('not exponential')
        r = np.atleast_1d(np.asarray(m.rate(None), float))
        _expect((r > 0).all() and np.isfinite(r).all(), f'rate must be positive, got {r}')

    def describe():
        _expect(isinstance(ctx['plain'].describe(), str), 'describe() must return a string')

    def refit():
        model = deepcopy(ctx['edge'])
        first = np.asarray(model.fit(d[:150], e[:150]).survival(t), float).copy()
        model.fit(d[150:], e[150:])
        again = np.asarray(model.fit(d[:150], e[:150]).survival(t), float)
        _expect(np.allclose(first, again), 'fitting the same object again on the same data gives a different '
                                           'model: fit keeps state between calls')

    def in_process():
        from .process import ProcessModel
        train = log if log is not None else example_log(150, seed + 1)
        model = ProcessModel(transitions=deepcopy(ctx['edge'])).fit(train)
        model.summary()
        model.edges_table()
        check_step_model(model, n=15, seed=seed, raise_errors=True)
        model.nll(train)
        model.forecaster().survival(_midpoint_cut(_small_log(train, 30)), [1., 10.])

    return _run([('accepted as EdgeModel', make), ('fit without features', fit_plain),
                 ('survival shape, range, monotone, S(0)=1', survival_plain), ('fit and survival with features Z', with_features),
                 ('finite log_likelihood on training data', likelihood), ('sample reproducible, elapsed > 0', sampling),
                 ('rate() for exponential edges', rate), ('describe() is a string', describe),
                 ('refit independence', refit), ('works on every edge of ProcessModel', in_process)],
                raise_errors, f'check_edge_model({getattr(edge, "__name__", type(edge).__name__)})')


def check_transition_model(transitions, log=None, seed=0, raise_errors=True):
    """Модель переходов (:class:`~survpm.TransitionModel`): обучение в :class:`~survpm.ProcessModel`
    с признаками и без, ``predict``, правдоподобие, независимость ``fit``, генерация и прогноз."""
    from .process import ProcessModel
    train = log if log is not None else example_log(200, seed + 1)
    ctx = {}

    def fit():
        before = _state(transitions)
        ctx['model'] = ProcessModel(transitions=deepcopy(transitions)).fit(train)
        _expect(_state(transitions) == before or before is None, 'the prototype changed')

    def with_features():
        ProcessModel(transitions=deepcopy(transitions)).fit(train, features=['history_visits'])

    def likelihood():
        if 'model' not in ctx:
            raise Skip('fit failed')
        nll = ctx['model'].nll(train)['nll_per_interval']
        _expect(np.isfinite(nll), f'NLL on training data is {nll}')

    def refit():
        a, b = train.split(seed=seed)
        one = ProcessModel(transitions=transitions).fit(a)
        ProcessModel(transitions=transitions).fit(b)
        again = ProcessModel(transitions=transitions).fit(a)
        _expect(np.isclose(one.nll(a)['nll_per_interval'], again.nll(a)['nll_per_interval']),
                'refitting gives a different model: fit keeps state between calls')

    def step_model():
        if 'model' not in ctx:
            raise Skip('fit failed')
        check_step_model(ctx['model'], n=20, seed=seed, raise_errors=True)

    return _run([('fit inside ProcessModel', fit), ('fit with features', with_features),
                 ('finite NLL on training data', likelihood), ('refit independence', refit),
                 ('fitted model passes check_step_model', step_model)],
                raise_errors, f'check_transition_model({type(transitions).__name__})')


# --- признаки ------------------------------------------------------------------------------------

def check_history_features(builder, log=None, seed=0, raise_errors=True):
    """Построитель признаков истории (:class:`~survpm.HistoryFeatures`): ``fit`` не меняет себя,
    ``transform`` даёт словарь ``X``, нет утечки будущего, режимы ``entry``/``now``, обучение модели
    на его признаках."""
    from .process import ProcessModel
    from .streamdata import DefaultStreamData
    train = _small_log(log if log is not None else example_log(120, seed + 1), 80)
    ctx = {}

    def fit():
        before = _state(builder)
        fitted = builder.fit(train)
        _expect(fitted is not None, 'fit must return the fitted builder')
        if before is not None:
            _expect(_state(builder) == before or fitted is builder, 'fit returned a new object but changed self')
        ctx['fitted'] = fitted

    def transform():
        case = train.case_ids[0]
        t = train.events.loc[train.events.case_id == case, 'timestamp'].iloc[0]
        out = ctx['fitted'].transform(train.cut(t).select([case]), case, t)
        _expect(isinstance(out, dict) and isinstance(out.get('X'), dict), 'transform must return a dict with a dict "X"')
        ctx['columns'] = [c for c in out['X'] if c not in ('case_id', 'state', 'elapsed', 'time')]

    def no_future():
        now = _midpoint_cut(train)
        X_cut = DefaultStreamData(ctx['fitted']).at(now)
        later = train.select(now.case_ids)
        # те же объекты с будущими событиями, «сейчас» тот же: признаки не должны измениться
        future = later.cut(now.observation.set_index('case_id').end)
        X_full = DefaultStreamData(ctx['fitted']).at(future)
        pd.testing.assert_frame_equal(X_cut, X_full, check_dtype=False)

    def modes():
        now = _midpoint_cut(train)
        for at in ('entry', 'now'):
            X = DefaultStreamData(ctx['fitted'], at=at).at(now)
            _expect(len(X) == len(now.case_ids), f'at="{at}": {len(X)} rows for {len(now.case_ids)} objects')

    def in_model():
        cols = [c for c in ctx.get('columns', []) if c not in set(train.static) | set(train.dynamic)][:3]
        if not cols:
            raise Skip('the builder adds no own features')
        ProcessModel(history_features=builder).fit(train, features=cols)

    return _run([('fit returns a builder, self unchanged', fit), ('transform returns {"X": {...}}', transform),
                 ('no information from the future', no_future), ('works with at="entry" and at="now"', modes),
                 ('ProcessModel trains on its features', in_model)],
                raise_errors, f'check_history_features({type(builder).__name__})')


def check_stream_data(data, log=None, raise_errors=True):
    """Признаки к «сейчас» (:class:`~survpm.streamdata.StreamData`): колонки, одна строка на объект, нет будущего."""
    from .streamdata import RESERVED
    train = _small_log(log if log is not None else example_log(80, 2), 60)
    now = _midpoint_cut(train)
    ctx = {}

    def columns():
        X = data.at(now)
        _expect(set(RESERVED) <= set(X.columns), f'X needs columns {list(RESERVED)}')
        _expect(sorted(X.case_id) == sorted(now.case_ids), 'one row per object of the log')
        ctx['X'] = X

    def no_future():
        future = train.select(now.case_ids).cut(now.observation.set_index('case_id').end)
        pd.testing.assert_frame_equal(ctx['X'], data.at(future), check_dtype=False)

    return _run([('columns and one row per object', columns), ('no information from the future', no_future)],
                raise_errors, f'check_stream_data({type(data).__name__})')


# --- выбор, прогноз, генерация, цензура ------------------------------------------------------

def _fitted_example(seed=1):
    from .process import ProcessModel
    log = example_log(200, seed)
    return ProcessModel().fit(log), log


def check_selector(selector, model=None, log=None, seed=0, raise_errors=True):
    """Правило выбора (:class:`~survpm.Selector`): ``weights`` (колонки, неотрицательность, выходы из
    шага), ``select``, генерация и прогноз с ним."""
    from .eventlog import EventLog
    from .forecasting import SimulationForecaster
    from .generation import ModelGenerator
    from .streamdata import DefaultStreamData
    if model is None:
        model, example = _fitted_example(seed + 1)
        log = log if log is not None else example
    now = _midpoint_cut(_small_log(log, 60))
    X = DefaultStreamData().at(now)
    steps = model.predict(X, check_features=False)

    def weights():
        W = pd.DataFrame(selector.weights(X, steps, model=model))
        _expect({'case_id', 'dst', 'weight'} <= set(W.columns), 'weights must return columns case_id, dst, weight')
        _expect((W.weight >= 0).all() and np.isfinite(W.weight).all(), 'weights must be finite and non-negative')
        exits = {(c, d) for c, s in zip(X.case_id, steps) for d in s.dst}
        extra = [(c, d) for c, d in zip(W.case_id, W.dst) if (c, d) not in exits]
        _expect(not extra, f'weights name exits that the step does not have: {extra[:3]}')

    def select():
        moves = selector.select(X, steps, [np.random.default_rng(i) for i in range(len(X))], model=model)
        _expect(list(moves.columns[:3]) == ['case_id', 'dst', 'dt'], 'select must return case_id, dst, dt')
        _expect(len(moves) == len(X), 'select must return one row per X row')

    def generate():
        ModelGenerator(model, selector=selector, seed=seed).generate(EventLog.start(10, model.network.starts[0]),
                                                                     max_steps=100)

    def forecast():
        SimulationForecaster(model, selector=selector, n_paths=10, seed=seed).survival(now.select(now.case_ids[:3]), [1.])

    return _run([('weights: columns, values, exits', weights), ('select: one move per row', select),
                 ('generation with the selector', generate), ('forecast with the selector', forecast)],
                raise_errors, f'check_selector({type(selector).__name__})')


def check_forecaster(forecaster, log=None, times=(0., 1., 5., 20.), raise_errors=True):
    """Прогноз (:class:`~survpm.Forecaster`): ``cumulative_incidence``, S в [0, 1] и не растёт,
    S + Σ F_k = 1, завершённые объекты S = 0, прогноз внутри метрик равен прямому."""
    times = list(times)
    if log is None:
        log = example_log(80, 3)
    now = _midpoint_cut(_small_log(log, 40))
    ctx = {}

    def survival():
        S = forecaster.survival(now, times)
        _expect({'case_id', 'horizon', 'survival'} <= set(S.columns), 'survival must have case_id, horizon, survival')
        _expect(((S.survival >= -TOL) & (S.survival <= 1 + TOL)).all(), 'survival outside [0, 1]')
        wide = S.pivot(index='case_id', columns='horizon', values='survival')
        _expect((np.diff(wide.to_numpy(), axis=1) <= 1e-9).all(), 'survival increases with the horizon')
        ctx['S'] = S

    def identity():
        F = forecaster.terminal_probs(now, times)
        total = F.groupby(['case_id', 'horizon']).probability.sum()
        S = ctx['S'].set_index(['case_id', 'horizon']).survival
        _expect(np.allclose((total.reindex(S.index).fillna(0) + S).to_numpy(), 1, atol=1e-6),
                'survival + sum of terminal probabilities must be 1')

    def finished():
        done = now.observation.loc[now.observation.event == 1, 'case_id']
        if done.empty:
            raise Skip('no finished objects in the example')
        S = forecaster.survival(now.select(done.tolist()[:3]), [0., 1.])
        _expect(np.allclose(S.survival, 0), f'objects already in a terminal must have S = 0, got {S.survival.tolist()}')

    def in_metrics():
        from .metrics.common import outcomes
        from .metrics.survival import predicted_survival
        test = _small_log(log, 10)
        oc = outcomes(test)
        start = test.cut(pd.Series(oc.entry.to_numpy(), index=oc.case_id))
        direct = forecaster.survival(start, [1., 5.]).pivot(index='case_id', columns='horizon', values='survival')
        model = forecaster.model
        if model is None:
            raise Skip('forecaster has no model')
        inside = predicted_survival(model, test, np.array([1., 5.]), forecaster)
        _expect(np.allclose(direct.reindex(oc.case_id).to_numpy(), inside, atol=1e-6),
                'forecast inside metrics differs from the direct forecast (set uses_only_X = False)')

    return _run([('survival: columns, range, monotone', survival), ('S + sum F_k = 1', identity),
                 ('finished objects: S = 0', finished), ('same forecast inside metrics', in_metrics)],
                raise_errors, f'check_forecaster({type(forecaster).__name__})')


def check_generator(generator, log=None, raise_errors=True):
    """Генератор (:class:`~survpm.LogGenerator`): журнал на выходе, время не убывает, завершённые —
    в терминале, ``horizon`` соблюдён, воспроизводимость при том же ``seed``."""
    from .eventlog import EventLog
    if log is None:
        model = getattr(generator, 'model', None)
        if model is None or getattr(model, 'network', None) is None:
            raise ValueError('Pass log= (e.g. EventLog.start(n, state)) for a generator without a model')
        log = EventLog.start(20, model.network.starts[0])
    ctx = {}

    def generate():
        out = generator.generate(log, max_steps=200, horizon=100)
        _expect(isinstance(out, EventLog), 'generate must return an EventLog')
        _expect(sorted(out.case_ids) == sorted(log.case_ids), 'every input object must be in the output')
        ctx['out'] = out

    def times():
        ev = ctx['out'].events
        _expect((ev.groupby('case_id').timestamp.diff().dropna() >= pd.Timedelta(0, unit='s')).all(), 'event times decrease')
        start = log.now
        end = ctx['out'].observation.set_index('case_id').end
        _expect(((end - start.reindex(end.index)) / pd.Timedelta(1, unit='D') <= 100 + 1e-6).all(), 'horizon exceeded')

    def terminals():
        out = ctx['out']
        last = out.events.groupby('case_id').activity.last()
        done = out.observation.set_index('case_id').event == 1
        terms = set(generator.terminals)
        _expect(all(last[c] in terms for c in done.index[done]), 'event=1 objects must end in a terminal')

    def reproducible():
        if getattr(generator, 'seed', None) is None:
            raise Skip('seed is None')
        again = deepcopy(generator).generate(log, max_steps=200, horizon=100)
        _expect(again.events.reset_index(drop=True).equals(ctx['out'].events.reset_index(drop=True)),
                'not reproducible with the same seed')

    return _run([('returns an EventLog with all objects', generate), ('times increase, horizon kept', times),
                 ('finished objects end in a terminal', terminals), ('reproducible with a seed', reproducible)],
                raise_errors, f'check_generator({type(generator).__name__})')


def check_censoring(censoring, log=None, raise_errors=True):
    """Правило цензуры (:class:`~survpm.Censoring`): ``times`` по всем объектам, не раньше начала,
    ``log.censor`` воспроизводим при том же ``seed``."""
    if log is None:
        log = example_log(80, 4)
    ctx = {}

    def times():
        T = pd.Series(censoring.times(log, np.random.default_rng(0)))
        _expect(set(T.index) == set(log.case_ids), 'times must return one moment per case_id')
        start = log.events.groupby('case_id').timestamp.min()
        _expect((T.reindex(start.index) >= start).all(), 'censoring before the first event')

    def apply():
        a = log.censor(censoring, seed=1)
        b = log.censor(censoring, seed=1)
        _expect(a.observation.equals(b.observation), 'log.censor is not reproducible with the same seed')
        ctx['out'] = a

    return _run([('times: one moment per object, after its start', times), ('log.censor reproducible', apply)],
                raise_errors, f'check_censoring({type(censoring).__name__})')


def check_metric(metric, model=None, test=None, raise_errors=True):
    """Своя метрика: имя из :func:`~survpm.register_metric`, объект :class:`~survpm.Metric` или функция
    ``(model, test) → число | dict``; считается через :func:`survpm.evaluate`, значения числовые."""
    from . import metrics as M
    if model is None:
        model, log = _fitted_example(5)
        test = test if test is not None else _small_log(log, 50)

    def value():
        if isinstance(metric, (str, M.Metric)):
            table = M.evaluate(model, test, [metric])
        else:
            table = M.evaluate(model, test, [M.FunctionMetric(metric, 'custom_check', 'custom')])
        _expect(len(table) > 0, 'evaluate returned no rows')
        _expect(pd.to_numeric(table.value, errors='coerce').notna().all(), f'non-numeric values: {table.value.tolist()}')

    return _run([('evaluate returns numeric values', value)], raise_errors,
                f'check_metric({metric if isinstance(metric, str) else getattr(metric, "__name__", "func")})')
