"""Общий контракт метрик: :class:`Metric`, её описание :class:`MetricSpec` и реестр имён.

Метрика — объект с ``compute(predictions, test, **context)``. Что такое ``predictions`` и ``test``,
задаёт её группа (см. :data:`GROUPS`): например, для ``survival`` это выровненные кривые
:class:`~survpm.metrics.data.SurvivalPredictions` и исходы :class:`~survpm.metrics.data.Outcomes`.
Свойства метрики (направление, нужен ли train, зависимости) записаны один раз — атрибутами
класса; :class:`MetricSpec` строится из них, а не хранится отдельно.

Своя метрика::

    def my_metric(predictions, test, **context):          # обычная функция
        return 0.95

    class MyMetric(survpm.SurvivalMetric):                 # или класс
        name = "my_metric"
        greater_is_better = True
        def compute(self, predictions, test, **context):
            ...

Регистрация (:func:`register_metric`) нужна только для вызова по имени. Временная регистрация —
``with survpm.metrics.metric_scope(): ...``.
"""
from __future__ import annotations

import importlib.util
import inspect
import numbers
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
import pandas as pd

from .._markers import soft


# --- ошибки ------------------------------------------------------------------------------------

class MetricUnavailable(ValueError):
    """Метрику нельзя посчитать на этих данных. ``reason`` — вид причины (см. подклассы)."""
    reason = 'unavailable'


class IncompatibleInput(MetricUnavailable):
    """Не тот вид входных данных (например, NLL по одним кривым выживания)."""
    reason = 'input'


class MissingDependency(MetricUnavailable):
    """Не установлена дополнительная зависимость."""
    reason = 'dependency'


class MissingTrain(MetricUnavailable):
    """Нужна обучающая выборка (например, для распределения цензуры в IPCW)."""
    reason = 'train'


class UndefinedMetric(MetricUnavailable):
    """Метрика математически не определена на этих данных (нет событий, одна трасса и т. п.)."""
    reason = 'undefined'


class MetricContractError(TypeError):
    """Своя метрика нарушила контракт (вернула не число, не словарь чисел)."""


# --- группы ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GroupInfo:
    name: str
    predictions: str
    test: str
    description: str


GROUPS: dict[str, GroupInfo] = {g.name: g for g in [
    GroupInfo('survival', 'SurvivalPredictions: curves S(t) and/or risk scores',
              'Outcomes: durations, events (from an EventLog or arrays)',
              'time to the terminal event from the start of each object'),
    GroupInfo('likelihood', 'probabilistic model with nll(log)', 'EventLog after prepare',
              'negative log-likelihood of the observed intervals with censoring'),
    GroupInfo('petri', 'Petri net (net, im, fm), PM4Py', 'EventLog after prepare',
              'conformance of a Petri net to the observed traces (censored traces are prefixes)'),
    GroupInfo('stochastic', 'stochastic automaton (ProcessModel or StochasticModel)', 'EventLog after prepare',
              'conformance of a stochastic language model (Ebi)'),
    GroupInfo('log', 'candidate EventLog (synthetic, generated, another sample)', 'reference EventLog',
              'distance of the candidate log from the reference log'),
    GroupInfo('next_event', 'NextEventTask table (type probabilities, expected time, step law)',
              'the same table (true next event)', 'type and time of the next event'),
    GroupInfo('structure', 'estimated Network', 'reference Network', 'edges of two state networks'),
    GroupInfo('recovery', 'fitted step model', 'true step model and an EventLog',
              'recovery of the generating model on synthetic data'),
    GroupInfo('custom', 'model', 'EventLog', 'user functions f(model, test)'),
]}

# --- описание метрики --------------------------------------------------------------------------

# Модуль импорта → имя пакета в pip (для сообщения об отсутствующей зависимости).
PIP_NAMES = {'sksurv': 'scikit-survival', 'ot': 'POT', 'ebi': 'ebi-pm', 'log_distance_measures': 'log-distance-measures'}


@dataclass(frozen=True)
class MetricSpec:
    """Свойства метрики. ``greater_is_better=None`` — нет общего направления; ``bounds`` — только
    доказанные границы значения (иначе ``None``)."""
    name: str
    group: str
    description: str
    greater_is_better: bool | None
    requires_train: bool
    requires_times: bool
    input_type: str
    bounds: tuple | None
    dependencies: tuple
    builtin: bool = False


def _is_number(value):
    return isinstance(value, (numbers.Real, np.number)) and not isinstance(value, (bool, np.bool_))


class Metric:
    """Метрика. Подкласс задаёт атрибуты класса и :meth:`compute`.

    ``compute(predictions, test, **context)`` возвращает число или словарь ``{ключ: число}``
    (несколько значений — строки ``имя:ключ``). ``context`` зависит от группы: для ``survival`` —
    ``train`` (исходы обучения или ``None``), ``times`` (горизонты), ``censoring`` (G(t) по train).
    Параметры метрики — аргументы конструктора, доступны как ``self.params``.
    Нельзя посчитать — бросить :class:`MetricUnavailable` (или подкласс) с понятной причиной.
    """
    name: str | None = None
    group: str | None = None
    description: str = ''
    greater_is_better: bool | None = None
    requires_train: bool = False
    requires_times: bool = False
    bounds: tuple | None = None
    dependencies: tuple = ()
    builtin: bool = False

    def __init__(self, **params):
        self.params = params

    def compute(self, predictions, test, **context):
        raise NotImplementedError(f'{type(self).__name__}.compute is not implemented')

    @property
    def spec(self) -> MetricSpec:
        info = GROUPS.get(self.group)
        return MetricSpec(self.name, self.group, self.description or (type(self).__doc__ or '').strip().split('\n')[0],
                          self.greater_is_better, self.requires_train, self.requires_times,
                          info.predictions if info else '', self.bounds, tuple(self.dependencies), self.builtin)

    def clone(self) -> 'Metric':
        """Копия метрики для одного вызова оценки (одна модель в одном фолде).

        Контракт состояния: всё, что метрика запоминает при расчёте (счётчики, распределение цензуры,
        параметры нормировки), живёт только в пределах одного вызова — :func:`survpm.evaluate`,
        ``compare`` и :class:`~survpm.CrossValidator` берут ``clone()`` перед каждой моделью и фолдом.
        По умолчанию — глубокая копия. Объект, который нужно намеренно разделить между вызовами
        (например, сборщик значений), держите в атрибуте класса или переопределите ``clone``."""
        import copy
        return copy.deepcopy(self)

    def check_dependencies(self):
        missing = [d for d in self.dependencies if importlib.util.find_spec(d) is None]
        if missing:
            packages = ' '.join(PIP_NAMES.get(d, d) for d in missing)
            raise MissingDependency(f'{self.name!r} requires {", ".join(missing)} (pip install {packages})')

    def values(self, predictions, test, **context):
        """Проверенный результат: ``{имя метрики: число}``."""
        value = self.compute(predictions, test, **context)
        if isinstance(value, Mapping):
            out = {}
            for key, item in value.items():
                if not _is_number(item):
                    raise MetricContractError(f'Metric {self.name!r} returned {type(item).__name__} for {key!r}; '
                                              'expected a number')
                out[f'{self.name}:{key}'] = float(item)
            return out
        if not _is_number(value):
            raise MetricContractError(f'Metric {self.name!r} returned {type(value).__name__}; expected a number '
                                      'or a dict of numbers')
        return {self.name: float(value)}

    def __repr__(self):
        params = ', '.join(f'{k}={v!r}' for k, v in self.params.items())
        return f'{type(self).__name__}({params})'


class SurvivalMetric(Metric):
    """Метрика прогноза времени: ``compute(predictions: SurvivalPredictions, test: Outcomes, train=,
    times=, censoring=)``. Строки ``predictions`` уже выровнены по ``test``."""
    group = 'survival'
    #: что нужно от прогноза: ``"curves"`` (S(t)), ``"risk"`` (скаляр) или ``"any"``
    needs = 'curves'


class LikelihoodMetric(Metric):
    """Метрика вероятностной модели: ``compute(model, test: EventLog)``."""
    group = 'likelihood'


class PetriMetric(Metric):
    """Метрика сети Петри: ``compute(net: PetriNet, test: EventLog)``."""
    group = 'petri'


class StochasticMetric(Metric):
    """Метрика стохастического автомата: ``compute(model: StochasticModel, test: EventLog)``."""
    group = 'stochastic'


class LogMetric(Metric):
    """Сравнение журналов: ``compute(candidate: EventLog, reference: EventLog)``."""
    group = 'log'


class NextEventMetric(Metric):
    """Метрика следующего события: ``compute(table, table)`` — таблица :class:`~survpm.tasks.NextEventTask`."""
    group = 'next_event'


class StructureMetric(Metric):
    """Сравнение сетей: ``compute(estimated: Network, reference: Network, state_mapping=)``."""
    group = 'structure'


class RecoveryMetric(Metric):
    """Восстановление истины: ``compute(fitted, truth, log=)``."""
    group = 'recovery'


# --- функции-метрики: передать только те аргументы, которые функция принимает ----------------------

def _call(func, *args, **context):
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return func(*args, **context)
    if any(p.kind is p.VAR_KEYWORD for p in params.values()):
        return func(*args, **context)
    return func(*args, **{k: v for k, v in context.items() if k in params})


class FunctionMetric(Metric):
    """Обычная функция ``func(predictions, test, **context)`` как метрика группы ``group``.
    Лишние именованные аргументы конструктора передаются в функцию при каждом вызове."""

    def __init__(self, func: Callable, name: str | None = None, group: str | None = None,
                 greater_is_better: bool | None = None, requires_train: bool = False,
                 requires_times: bool = False, description: str = '', bounds=None, dependencies=(), **params):
        if not callable(func):
            raise TypeError('A metric function must be callable')
        super().__init__(**params)
        self.func = func
        self.name = name or getattr(func, '__name__', None)
        if not self.name or self.name == '<lambda>':
            raise ValueError('Give the metric a name: FunctionMetric(func, name="...")')
        self.group = group
        self.greater_is_better, self.requires_train, self.requires_times = \
            greater_is_better, requires_train, requires_times
        self.description = description or (getattr(func, '__doc__', None) or '').strip().split('\n')[0]
        self.bounds, self.dependencies = bounds, tuple(dependencies)
        self.needs = 'any'

    def compute(self, predictions, test, **context):
        if self.group == 'custom':                      # f(model, test)
            return _call(self.func, predictions, test, **self.params)
        return _call(self.func, predictions, test, **{**context, **self.params})

    def values(self, predictions, test, **context):
        if self.group == 'custom':                      # словарь и таблица — имена метрик как есть
            value = self.compute(predictions, test, **context)
            if isinstance(value, pd.DataFrame):
                if not {'metric', 'value'} <= set(value.columns):
                    raise MetricContractError('Metric tables must contain metric/value columns')
                return dict(zip(value.metric, value.value.astype(float)))
            if isinstance(value, Mapping):
                return {k: float(v) for k, v in value.items()}
            return {self.name: float(value)}
        return Metric.values(self, predictions, test, **context)

    def __repr__(self):
        return f'FunctionMetric({self.name!r}, group={self.group!r})'


def metric(func_or_name, **params) -> Metric:
    """Метрика с параметрами: ``metric("c_index", horizon=30)`` или ``metric(функция, name=..., group=...)``."""
    if isinstance(func_or_name, str):
        base = REGISTRY.get(func_or_name)
        if isinstance(base, FunctionMetric):
            return FunctionMetric(base.func, base.name, base.group, base.greater_is_better, base.requires_train,
                                  base.requires_times, base.description, base.bounds, base.dependencies,
                                  **{**base.params, **params})
        return type(base)(**{**base.params, **params})
    return FunctionMetric(func_or_name, **params)


# --- реестр ------------------------------------------------------------------------------------

class MetricRegistry:
    """Имена метрик → объекты :class:`Metric`. Встроенные нельзя заменить или удалить."""

    def __init__(self):
        self._metrics: dict[str, Metric] = {}
        self._sets: dict[str, tuple] = {}         # свои именованные наборы метрик

    def register_set(self, name: str, metrics, overwrite: bool = False):
        """Набор метрик под своим именем: ``metrics="my_set"`` раскрывается в них."""
        if not isinstance(name, str) or not name or ':' in name:
            raise ValueError(f'Bad group name {name!r}: a non-empty string without ":" is required')
        if name in GROUPS or name in ('all', 'nll') or name in self._metrics:
            raise ValueError(f'{name!r} is already a group or metric name')
        if name in self._sets and not overwrite:
            raise ValueError(f'Group already registered: {name} (pass overwrite=True to replace it)')
        items = tuple([metrics] if isinstance(metrics, (str, Metric)) else metrics)
        if not items:
            raise ValueError('A metric group needs at least one metric')
        for item in items:
            if isinstance(item, str):
                if item not in GROUPS and item not in self._sets and item != 'nll':
                    self.get(item)                 # неизвестное имя — ошибка сразу
            elif not isinstance(item, Metric):
                raise TypeError(f'A metric group holds metric names or Metric objects, got {type(item).__name__}')
        self._sets[name] = items
        return items

    def unregister_set(self, name: str):
        if name not in self._sets:
            raise KeyError(f'Group not registered: {name}')
        del self._sets[name]

    def get_set(self, name: str):
        return self._sets.get(name)

    def register(self, item: Metric, overwrite: bool = False):
        if not isinstance(item, Metric):
            raise TypeError('register expects a Metric instance')
        name = item.name
        if not isinstance(name, str) or not name or ':' in name:
            raise ValueError(f'Bad metric name {name!r}: a non-empty string without ":" is required')
        if item.group not in GROUPS:
            raise ValueError(f'Unknown group {item.group!r}; groups: {list(GROUPS)}')
        if name in GROUPS or name in ('all', 'nll') or name in self._sets:
            raise ValueError(f'{name!r} is a group name and cannot be a metric name')
        old = self._metrics.get(name)
        if old is not None and (old.builtin or not overwrite):
            raise ValueError(f'Metric already registered: {name}' +
                             ('' if old.builtin else ' (pass overwrite=True to replace it)'))
        self._metrics[name] = item
        return item

    def unregister(self, name: str):
        item = self._metrics.get(name)
        if item is None:
            raise KeyError(f'Metric not registered: {name}')
        if item.builtin:
            raise ValueError(f'Built-in metric {name!r} cannot be removed')
        del self._metrics[name]

    def get(self, name: str) -> Metric:
        try:
            return self._metrics[name]
        except KeyError:
            raise ValueError(f'Unknown metric: {name}; see survpm.available_metrics()') from None

    def __contains__(self, name):
        return name in self._metrics

    def names(self, group: str | None = None) -> list[str]:
        groups = _expand_group(group) if group else None
        return [n for n, m in self._metrics.items() if groups is None or m.group in groups]

    @contextmanager
    def scope(self):
        """Регистрации внутри блока ``with`` удаляются при выходе."""
        saved, sets = dict(self._metrics), dict(self._sets)
        try:
            yield self
        finally:
            self._metrics, self._sets = saved, sets


REGISTRY = MetricRegistry()


def _expand_group(name):
    if name in GROUPS:
        return {name}
    raise ValueError(f'Unknown group {name!r}; groups: {list(GROUPS)}')


def register_metric(name: str | Metric, func: Callable | None = None, group: str | None = None,
                    greater_is_better: bool | None = None, requires_train: bool = False,
                    requires_times: bool = False, description: str = '', overwrite: bool = False,
                    **params) -> Metric:
    """Зарегистрировать метрику под именем (нужно только для вызова по имени).

    ``register_metric("my", f, group="survival", greater_is_better=True)`` — функция
    ``f(predictions, test, **context)`` группы ``survival``; ``register_metric(MyMetric())`` — объект.
    ``group`` обязателен для функции.
    Конфликт имён — ``ValueError`` (своё можно заменить ``overwrite=True``, встроенное — нельзя).
    """
    if isinstance(name, Metric):
        return REGISTRY.register(name, overwrite)
    if not isinstance(name, str) or not name:
        raise ValueError('A non-empty name and a function are required')
    if func is None or not callable(func):
        raise ValueError('A non-empty name and a function are required')
    if group is None:
        raise ValueError(f'register_metric({name!r}, f): pass group= ("survival", "likelihood", "log", ...)')
    return REGISTRY.register(FunctionMetric(func, name, group, greater_is_better, requires_train, requires_times,
                                            description, **params), overwrite)


def register_metric_group(name: str, metrics, overwrite: bool = False):
    """Свой набор метрик под именем: ``register_metric_group("calibration", ["ibs", my_metric])``,
    затем ``evaluate(..., metrics="calibration")``. Как и у встроенных групп, неприменимые к входу
    метрики набора пропускаются с причиной."""
    return REGISTRY.register_set(name, metrics, overwrite)


def unregister_metric_group(name: str):
    """Удалить набор метрик, зарегистрированный :func:`register_metric_group`."""
    REGISTRY.unregister_set(name)


def unregister_metric(name: str):
    """Удалить свою метрику из реестра."""
    REGISTRY.unregister(name)


def metric_scope():
    """``with survpm.metrics.metric_scope(): survpm.register_metric(...)`` — регистрации живут только в блоке."""
    return REGISTRY.scope()


def metric_info(name: str) -> MetricSpec:
    """Свойства метрики по имени."""
    return REGISTRY.get(name).spec


def available_metrics(group: str | None = None):
    """Таблица метрик: ``level`` (группа), ``metric`` и свойства :class:`MetricSpec`."""
    import pandas as pd
    rows = []
    for name in REGISTRY.names(group):
        spec = REGISTRY.get(name).spec
        rows.append(dict(level=spec.group, metric=name, description=spec.description,
                         greater_is_better=spec.greater_is_better, requires_train=spec.requires_train,
                         requires_times=spec.requires_times, bounds=spec.bounds,
                         dependencies=', '.join(spec.dependencies), builtin=spec.builtin))
    return pd.DataFrame(rows, columns=['level', 'metric', 'description', 'greater_is_better', 'requires_train',
                                       'requires_times', 'bounds', 'dependencies', 'builtin'])


# --- разбор аргумента metrics --------------------------------------------------------------------

@dataclass
class Selected:
    metric: Metric
    explicit: bool       # названа по имени или передана объектом: ошибка вместо пропуска
    from_all: bool = False   # пришла из "all": пропуск по отсутствию входа ожидаем, без предупреждения


def resolve(metrics, groups=None, default_group=None) -> list[Selected]:
    """``metrics`` → список метрик. ``groups`` — какие группы допустимы (``None`` — все);
    функции без группы получают ``default_group``. ``"all"`` и имена групп раскрываются в метрики
    этих групп (пропуск неприменимых допустим), имена и объекты — явный выбор."""
    if metrics is None:
        metrics = 'all'
    items = [metrics] if isinstance(metrics, (str, Metric)) or callable(metrics) else list(metrics)
    allowed = None if groups is None else set(groups)
    out: dict[str, Selected] = {}

    def add(item, explicit, from_all=False):
        key = item.name
        if key in out and out[key].metric is not item and not (out[key].metric.builtin and item.builtin):
            raise ValueError(f'Two different metrics are named {key!r}')
        if key not in out or explicit:
            out[key] = Selected(item, explicit or (key in out and out[key].explicit),
                                from_all and (key not in out or out[key].from_all))
        elif not from_all:
            out[key].from_all = False

    for item in items:
        if isinstance(item, str):
            if item == 'all':
                for name in REGISTRY.names():
                    m = REGISTRY.get(name)
                    if m.group != 'custom' and (allowed is None or m.group in allowed):
                        add(m, False, from_all=True)
            elif item in GROUPS:
                wanted = _expand_group(item)
                if allowed is not None and not wanted & allowed:
                    raise IncompatibleInput(f'Group {item!r} does not apply here; allowed: {sorted(allowed)}')
                for name in REGISTRY.names(item):
                    add(REGISTRY.get(name), False)
            elif REGISTRY.get_set(item) is not None:
                for sub in resolve(list(REGISTRY.get_set(item)), None, default_group):
                    add(sub.metric, False)           # неприменимые к входу отбрасываются ниже, как у групп
            elif item == 'nll':
                if allowed is not None and 'likelihood' not in allowed:
                    raise IncompatibleInput(_incompatible_message(['nll'], allowed))
                for name in REGISTRY.names('likelihood'):
                    m = REGISTRY.get(name)
                    if m.builtin:
                        add(m, True)
            else:
                add(REGISTRY.get(item), not isinstance(item, soft))
        elif isinstance(item, Metric):
            if item.group is None:
                item.group = default_group
            add(item, True)
        elif callable(item):
            add(FunctionMetric(item, group=default_group), True)
        else:
            raise TypeError(f'metrics: expected names, Metric objects or functions, got {type(item).__name__}')
    selected = list(out.values())
    if allowed is not None:
        wrong = [s.metric.name for s in selected if s.metric.group not in allowed and s.explicit]
        if wrong:
            raise IncompatibleInput(_incompatible_message(wrong, allowed))
        selected = [s for s in selected if s.metric.group in allowed]
    return selected


def _incompatible_message(names, allowed):
    groups = {'likelihood' if n == 'nll' else REGISTRY.get(n).group if n in REGISTRY else '?' for n in names}
    if 'likelihood' in groups and 'survival' in allowed:
        return (f'{names[0]!r} requires a fitted probabilistic model.\nSurvival predictions alone are '
                f'insufficient.\nUse evaluate(model, test, metrics="nll").')
    return (f'{", ".join(map(repr, names))} belong to {sorted(groups)}, which cannot be computed from this input '
            f'({sorted(allowed)}); use survpm.evaluate with the matching input')


def warn_skipped(skipped):
    if skipped:
        text = '; '.join(f'{s["metric"]} ({s["reason"]}: {s["message"]})' for s in skipped)
        warnings.warn(f'Metrics not computed: {text}', MetricsSkippedWarning, stacklevel=3)


class MetricsSkippedWarning(UserWarning):
    """Часть метрик из ``"all"`` или группы неприменима к этим данным (причины — в ``table.attrs["skipped"]``)."""


__all__ = ['Metric', 'MetricSpec', 'SurvivalMetric', 'LikelihoodMetric', 'PetriMetric', 'StochasticMetric',
           'LogMetric', 'NextEventMetric', 'StructureMetric', 'RecoveryMetric', 'FunctionMetric', 'metric',
           'MetricRegistry', 'REGISTRY', 'register_metric', 'unregister_metric', 'register_metric_group', 'unregister_metric_group', 'metric_scope', 'metric_info',
           'available_metrics', 'MetricUnavailable', 'IncompatibleInput', 'MissingDependency', 'MissingTrain',
           'UndefinedMetric', 'MetricContractError', 'MetricsSkippedWarning', 'GROUPS', 'resolve', 'soft']
