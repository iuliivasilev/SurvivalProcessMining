"""Правило выбора перехода: базовый класс :class:`Selector`.

Правило задаётся весами выходов — :meth:`Selector.weights` (единственный обязательный метод).
По этим весам генератор разыгрывает один переход (:meth:`Selector.select`, готов в базе), а
прогноз суммирует все продолжения. Время берётся из закона модели для выбранного выхода::

    class NoSurgery(survpm.Selector):
        def weights(self, X, steps, **kw):
            table = survpm.SampleSelector().weights(X, steps)
            table.loc[table.dst == "Surgery", "weight"] = 0     # запретить переход
            return table                                        # база нормирует веса

Запрет переходов есть у любого правила: ``SampleSelector(forbid=["Surgery"])`` — не входить в
состояние, ``forbid=[("A", "Surgery")]`` — не идти по ребру. Смысл запрета — ``forbid_mode``:

* ``"renormalize"`` (по умолчанию) — выбор среди оставшихся: запрещённые выходы получают вес 0,
  остальные нормируются, время до выхода по каждому ребру — как в модели;
* ``"remove"`` — ребро исчезает из конкуренции: его «часы» больше не тикают, общий риск выхода
  падает, объект ждёт дольше (для конкурирующих рёбер — :class:`~survpm.PerEdge`; у модели
  «сначала выбор, потом время» это то же, что ``"renormalize"``). Шаг меняет :meth:`Selector.transform`.

Готовые правила: :class:`SampleSelector` (по закону, по умолчанию), :class:`MostLikelySelector`,
:class:`BestSelector`, :class:`WorstSelector`.
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

WEIGHT_COLUMNS = ["case_id", "dst", "weight"]
MOVE_COLUMNS = ["case_id", "dst", "dt"]


def law_weights(X, steps):
    """Веса по закону модели: p_d каждого шага (таблица ``case_id, dst, weight``)."""
    rows = [(cid, d, float(p)) for cid, step in zip(X.case_id, steps) for d, p in zip(step.dst, step.p)]
    if any(np.isnan(w) for _, _, w in rows):
        raise NotImplementedError("Model gives no probabilities p_d (it can only sample a step): "
                                  "use ModelGenerator or SimulationForecaster")
    return pd.DataFrame(rows, columns=WEIGHT_COLUMNS)


def _forbidden(forbid):
    """``forbid`` → (запрещённые состояния, запрещённые рёбра)."""
    if isinstance(forbid, str):
        forbid = [forbid]
    states, edges = set(), set()
    for item in forbid or ():
        if isinstance(item, str):
            states.add(item)
        elif isinstance(item, tuple) and len(item) == 2:
            edges.add(item)
        else:
            raise ValueError(f"forbid: a state or a (src, dst) pair, got {item!r}")
    return frozenset(states), frozenset(edges)


FORBID_MODES = ("renormalize", "remove")


def restrict(step, keep):
    """Шаг только с выходами ``keep`` (индексы ``step.dst``): запрещённые рёбра убраны из конкуренции."""
    from .models.choice import ChoiceEdgeStep
    from .steps import ChoiceThenTimeStep, CompetingStep, EmptyStep, ExponentialStep
    if len(keep) == len(step.dst):
        return step
    if not keep:
        return EmptyStep()
    if isinstance(step, ExponentialStep):
        return ExponentialStep({step.dst[j]: step.rates[j] for j in keep})
    if isinstance(step, CompetingStep):
        return CompetingStep([step.dst[j] for j in keep], [step.models[j] for j in keep], step.Z,
                             step.elapsed, step.n_grid)
    if isinstance(step, ChoiceThenTimeStep):
        return ChoiceThenTimeStep([step.dst[j] for j in keep], [step.prior[j] for j in keep],
                                  [step.dists[j] for j in keep], step.elapsed)
    if isinstance(step, ChoiceEdgeStep):
        return ChoiceEdgeStep([step.dst[j] for j in keep], step.prior[keep], [step.models[j] for j in keep],
                              step.z, step.elapsed)
    raise NotImplementedError(f'forbid_mode="remove" does not support step {type(step).__name__}')


class Selector(ABC):
    """Правило выбора.

    ``time="sample"`` — время разыгрывается из закона, ``"mean"`` — среднее.
    ``forbid`` — запрещённые выходы: состояния (``"Admission"``) и рёбра (``("Examination", "Admission")``).
    ``forbid_mode`` — ``"renormalize"`` (выбор среди оставшихся, время как в модели) или
    ``"remove"`` (ребро убрано из конкуренции, объект ждёт дольше); см. описание модуля.
    ``features`` — колонки X, которые нужны своему правилу кроме признаков модели (например
    ``["Age"]``). Встроенные прогнозы и генератор считают только признаки модели и эти колонки; у своего
    правила без ``features`` считаются все признаки журнала.
    """

    # Значения по умолчанию на уровне класса: подкласс со своим __init__ без super().__init__() работает.
    features = None
    time = "sample"
    forbid = ()
    forbid_mode = "renormalize"
    _states = frozenset()
    _edges = frozenset()

    def __init__(self, time="sample", forbid=(), forbid_mode="renormalize"):
        if time not in ("sample", "mean"):
            raise ValueError('time: "sample" or "mean"')
        if forbid_mode not in FORBID_MODES:
            raise ValueError(f'forbid_mode: one of {FORBID_MODES}')
        self.time = time
        self.forbid = forbid
        self.forbid_mode = forbid_mode
        self._states, self._edges = _forbidden(forbid)

    def transform(self, X, steps):
        """Шаги, которые видит правило. По умолчанию без изменений; при ``forbid_mode="remove"``
        запрещённые рёбра убираются из закона шага (:func:`restrict`). Свой подкласс может так же
        менять время или вероятности; прогнозы и генерация используют результат."""
        if getattr(self, "forbid_mode", "renormalize") != "remove" or not self.forbid:
            return steps
        return [step if step.empty else
                restrict(step, [j for j, d in enumerate(step.dst) if self.allows(state, d)])
                for state, step in zip(X.state, steps)]

    def allows(self, src, dst):
        """Разрешён ли переход ``src → dst`` (не попал в ``forbid``)."""
        forbidden_states, forbidden_edges = getattr(self, "_states", ()), getattr(self, "_edges", ())
        return dst not in forbidden_states and (src, dst) not in forbidden_edges

    @abstractmethod
    def weights(self, X, steps, **kw):
        """Веса выходов: таблица ``case_id, dst, weight`` (по строкам X; нормировать не обязательно)."""

    def weight_matrix(self, X, steps, **kw):
        """Веса в порядке ``step.dst`` для каждой строки X (нормированные; нули, если выбирать нечего)."""
        table = pd.DataFrame(self.weights(X, steps, **kw))
        if list(table.columns[:3]) != WEIGHT_COLUMNS and not set(WEIGHT_COLUMNS) <= set(table.columns):
            raise ValueError(f"weights must return columns {WEIGHT_COLUMNS}")
        lookup = {(c, d): w for c, d, w in table[WEIGHT_COLUMNS].itertuples(index=False)}
        result = []
        for cid, state, step in zip(X.case_id, X.state, steps):
            w = np.array([lookup.get((cid, d), 0.) if self.allows(state, d) else 0. for d in step.dst], float)
            if (w < 0).any() or not np.isfinite(w).all():
                raise ValueError("Weights must be finite and non-negative")
            result.append(w / w.sum() if w.sum() > 0 else w)
        return result

    def select(self, X, steps, rng, **kw):
        """Один переход на строку: таблица ``case_id, dst, dt``; ``dst=None`` — выхода нет.

        ``rng`` — поток случайных чисел каждой строки (список той же длины, что X).
        """
        steps = self.transform(X, steps)
        W = self.weight_matrix(X, steps, **kw)
        rows = []
        for cid, step, w, r in zip(X.case_id, steps, W, rng):
            if step.empty or w.sum() <= 0:
                rows.append((cid, None, np.inf))
                continue
            j = int(np.argmax(w)) if w.max() >= 1 - 1e-12 else int(r.choice(len(w), p=w))
            dt = step.mean_time(j) if self.time == "mean" else step.sample_time(j, r)
            rows.append((cid, step.dst[j], float(dt)))
        return pd.DataFrame(rows, columns=MOVE_COLUMNS)


class SampleSelector(Selector):
    """Розыгрыш по закону модели: веса — p_d. С ``time="sample"`` шаг разыгрывается
    :meth:`~survpm.steps.StepDistribution.sample` целиком (прежние числа при том же seed)."""

    def weights(self, X, steps, **kw):
        return law_weights(X, steps)

    def select(self, X, steps, rng, **kw):
        # Розыгрыш шага целиком — только если веса не переопределены (иначе выбор идёт по весам).
        steps = self.transform(X, steps)       # forbid_mode="remove": запрещённых выходов в шаге уже нет
        renormalize = self.forbid and getattr(self, "forbid_mode", "renormalize") == "renormalize"
        if self.time != "sample" or renormalize or type(self).weights is not SampleSelector.weights:
            return super().select(X, steps, rng, **kw)
        rows = []
        for cid, step, r in zip(X.case_id, steps, rng):
            dst, dt = (None, np.inf) if step.empty else step.sample(r)
            rows.append((cid, dst, float(dt)))
        return pd.DataFrame(rows, columns=MOVE_COLUMNS)


def _one_hot(X, steps, score, best, target=None, selector=None):
    """Вес 1 у выхода с наибольшим (``best``) или наименьшим значением ``score``.

    При равных значениях: для лучшего — сам ``target``, затем переход в другое состояние, затем
    больший p; для худшего — не ``target``, затем переход в другое состояние, затем больший p.
    Петля s → s при равенстве не выбирается: иначе объект мог бы остаться в s навсегда.
    """
    rows = []
    for (_, row), step in zip(X.iterrows(), steps):
        allowed = [j for j, p in enumerate(step.p)
                   if p > 0 and (selector is None or selector.allows(row.state, step.dst[j]))]
        if not allowed:
            continue
        values = np.round(np.asarray(score(row, step, allowed), float), 12)

        def key(i):
            j, d = allowed[i], step.dst[allowed[i]]
            hit = (d == target) if best else (d != target)
            return (values[i] if best else -values[i], hit, d != row.state, step.p[j])
        chosen = allowed[max(range(len(allowed)), key=key)]
        rows.extend((row.case_id, d, float(j == chosen)) for j, d in enumerate(step.dst))
    return pd.DataFrame(rows, columns=WEIGHT_COLUMNS)


class MostLikelySelector(Selector):
    """Выход с наибольшим p_d; время по умолчанию — среднее."""

    def __init__(self, time="mean", forbid=(), forbid_mode="renormalize"):
        super().__init__(time, forbid, forbid_mode)

    def weights(self, X, steps, **kw):
        return _one_hot(X, steps, lambda row, step, allowed: step.p[allowed], True, selector=self)


def absorption(model, row, target):
    """P(когда-нибудь дойти до ``target``) из каждого состояния при признаках строки ``row``.

    Считается по вероятностям выходов p_d (время не важно): h = P h, h[target] = 1,
    h[другой терминал] = 0. Признаки после «сейчас» считаются неизменными.
    """
    from .streamdata import features_of
    states = list(model.network.states)
    terminals = set(model.network.terminals)
    inner = [s for s in states if s not in terminals]
    X = pd.DataFrame([dict(features_of(row), case_id=s, state=s, elapsed=0.) for s in inner])
    steps = model.predict(X, check_features=False) if inner else []
    index = {s: i for i, s in enumerate(inner)}
    A, b = np.eye(len(inner)), np.zeros(len(inner))
    for s, step in zip(inner, steps):
        for d, p in zip(step.dst, step.p):
            if d in index:
                A[index[s], index[d]] -= p
            elif d == target:
                b[index[s]] += p
    h = np.linalg.lstsq(A, b, rcond=None)[0] if inner else b
    result = {s: float(h[index[s]]) for s in inner}
    result.update({k: float(k == target) for k in terminals})
    return result


class _TargetSelector(Selector):
    best = True

    def __init__(self, target, model=None, time="sample", forbid=(), forbid_mode="renormalize"):
        super().__init__(time, forbid, forbid_mode)
        self.target, self.model, self._cache = target, model, {}

    def weights(self, X, steps, model=None, **kw):
        model = model or self.model
        if model is None:
            raise ValueError(f"{type(self).__name__}: a model is required (model=...)")
        from .streamdata import features_of

        def score(row, step, allowed):
            key = (id(model), tuple(sorted((k, str(v)) for k, v in features_of(row).items())))
            if key not in self._cache:
                self._cache[key] = absorption(model, row, self.target)
            h = self._cache[key]
            return np.array([h.get(step.dst[j], 0.) for j in allowed])
        return _one_hot(X, steps, score, self.best, self.target, selector=self)


class BestSelector(_TargetSelector):
    """Выход с наибольшей вероятностью когда-нибудь дойти до ``target`` (дальше — по закону).

    Если терминал один, эта вероятность обычно равна 1 у всех выходов; тогда при равенстве
    выбирается сам ``target``, затем переход в другое состояние (см. :func:`_one_hot`)."""
    best = True


class WorstSelector(_TargetSelector):
    """Выход с наименьшей вероятностью исхода ``target`` (дальше — по закону)."""
    best = False


def builtin_rule(selector):
    """Готовое правило: веса зависят только от закона шага модели (а он — от признаков модели)."""
    weights = type(selector).weights
    return weights in (SampleSelector.weights, MostLikelySelector.weights, _TargetSelector.weights) and \
        type(selector).weight_matrix is Selector.weight_matrix


def selector_features(selector, model_features):
    """Какие признаки журнала считать для модели и правила выбора: признаки модели, у своего правила —
    плюс его ``features``; если своё правило их не объявило — все (``None``)."""
    if model_features is None:
        return None
    if selector is None or builtin_rule(selector):
        return list(model_features)
    extra = getattr(selector, 'features', None)
    if extra is None:
        return None
    return list(dict.fromkeys([*model_features, *extra]))
