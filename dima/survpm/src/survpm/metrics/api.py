"""Одна точка входа для метрик: :func:`evaluate` → длинная таблица ``level, model, metric, value``.

Метрики разложены по трём группам (каждая — класс с ``compute(model, test) → {имя: значение}``)::

    survival  SurvivalMetrics   прогноз времени: NLL, Каплан–Майер, log-rank, IBS
    net       NetMetrics        сеть Петри: fitness, precision, generalization, simplicity, ER, uEMSC
    log       LogMetrics        синтетика против теста: EMD, CFLD, n-gram, KS по рёбрам, temporal profile

``metrics`` в :func:`evaluate` — ``"all"``, имя группы, ``"nll"`` (три метрики NLL) или имена
отдельных метрик; список — :func:`available_metrics`. Своя метрика — :func:`register_metric`.
"""
from collections.abc import Mapping

import pandas as pd

from .logs import LogMetrics
from .net import NetMetrics
from .survival import NLL, SurvivalMetrics

COLUMNS = ['level', 'model', 'metric', 'value']
GROUPS = {'survival': SurvivalMetrics, 'net': NetMetrics, 'log': LogMetrics}
ALIASES = {'nll': list(NLL)}
_CUSTOM = {}


def _owner(name):
    for level, group in GROUPS.items():
        if name in group.names:
            return level
    return None


def register_metric(name, func):
    """Своя метрика ``func(model, test) → число | dict | таблица metric/value`` (уровень ``custom``)."""
    if not isinstance(name, str) or not name or not callable(func):
        raise ValueError('A non-empty name and a function are required')
    if name in _CUSTOM or name in GROUPS or name in ALIASES or name == 'all' or _owner(name):
        raise ValueError(f'Metric already registered: {name}')
    _CUSTOM[name] = func


def register_group(name, group):
    """Своя группа метрик (подкласс :class:`~survpm.metrics.common.MetricGroup`) под именем ``name``."""
    if name in GROUPS or name in _CUSTOM or name == 'all':
        raise ValueError(f'Group already registered: {name}')
    GROUPS[name] = group


def available_metrics():
    """Все имена для :func:`evaluate`: ``level, metric`` (группы ``survival``, ``net``, ``log`` и свои)."""
    rows = [dict(level=level, metric=n) for level, group in GROUPS.items() for n in group.names]
    rows += [dict(level='custom', metric=n) for n in _CUSTOM]
    return pd.DataFrame(rows, columns=['level', 'metric'])


def resolve(metrics, custom=None):
    """``metrics`` → ``({группа: [имена]}, {своё имя: функция})``."""
    custom = {**_CUSTOM, **(custom or {})}
    names = [metrics] if isinstance(metrics, str) else list(metrics)
    groups, own = {}, {}
    for name in names:
        if name == 'all':
            for level, group in GROUPS.items():
                groups.setdefault(level, []).extend(group.names)
        elif name in GROUPS:
            groups.setdefault(name, []).extend(GROUPS[name].names)
        elif name in ALIASES:
            groups.setdefault('survival', []).extend(ALIASES[name])
        elif _owner(name):
            groups.setdefault(_owner(name), []).append(name)
        elif name in custom:
            own[name] = custom[name]
        else:
            raise ValueError(f'Unknown metric: {name}; see survpm.metrics.available_metrics()')
    return {level: list(dict.fromkeys(n)) for level, n in groups.items()}, own


def _custom_rows(name, value):
    if isinstance(value, pd.DataFrame):
        if not {'metric', 'value'} <= set(value.columns):
            raise ValueError('Metric tables must contain metric/value columns')
        return value[['metric', 'value']].to_dict('records')
    if isinstance(value, Mapping):
        return [dict(metric=k, value=v) for k, v in value.items()]
    return [dict(metric=name, value=value)]


def evaluate(model, test, metrics='all', *, forecaster=None, synthetic=None, train=None, seed=0,
             label='model', custom=None):
    """Метрики обученной модели на журнале ``test``; модель не переобучается.

    ``forecaster`` — прогноз для метрик выживания (по умолчанию ``model.default_forecaster()``);
    ``synthetic`` — свой синтетический журнал для метрик журналов (по умолчанию генерация моделью
    «как тест», ``seed``); ``train`` — обучающий журнал для IBS и сети Петри, если модель обучена
    не через ``fit``. ``label`` — имя модели в колонке ``model``.
    Возвращает длинную таблицу ``level, model, metric, value``.
    """
    groups, own = resolve(metrics, custom)
    context = dict(forecaster=forecaster, synthetic=synthetic, train=train, seed=seed)
    tables = [GROUPS[level](names).table(model, test, label, **context) for level, names in groups.items()]
    rows = [dict(level='custom', model=label, **row)
            for name, func in own.items() for row in _custom_rows(name, func(model, test))]
    if rows:
        tables.append(pd.DataFrame(rows))
    if not tables:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(tables, ignore_index=True)[COLUMNS]


def compare(models, test, metrics='all', **kw):
    """Одна таблица ``level, model, metric, value`` для словаря ``{имя: модель}`` или списка
    (имена ``model_0``, ``model_1``, …)."""
    models = models.items() if isinstance(models, Mapping) else ((f'model_{i}', m) for i, m in enumerate(models))
    tables = [evaluate(model, test, metrics, label=name, **kw) for name, model in models]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=COLUMNS)


def wide(table):
    """Длинная таблица → строки ``level, metric``, колонки — модели (и фолды, если есть)."""
    columns = ['model'] + (['fold'] if 'fold' in table.columns else [])
    return table.pivot_table(index=['level', 'metric'], columns=columns, values='value', sort=False)


def compare_networks(reference, estimated, state_mapping=None):
    """Сравнение рёбер двух сетей (``Network`` или ``ProcessModel``): precision, recall, f1, пропущенные и лишние.

    ``state_mapping`` переводит имена оценённой сети в имена эталона. Вероятности и время не сравниваются.
    """
    mapping = state_mapping or {}
    ref = getattr(reference, 'network', reference)
    est = getattr(estimated, 'network', estimated)
    expected = set(ref.edges[['src', 'dst']].itertuples(index=False, name=None))
    found = {(mapping.get(src, src), mapping.get(dst, dst))
             for src, dst in est.edges[['src', 'dst']].itertuples(index=False, name=None)}
    common = len(expected & found)
    precision = common/len(found) if found else 1.
    recall = common/len(expected) if expected else 1.

    def edges(values):
        return pd.DataFrame(sorted(values, key=repr), columns=['src', 'dst'])
    return dict(precision=precision, recall=recall,
                f1=2*precision*recall/(precision+recall) if precision+recall else 0.,
                missing=edges(expected-found), extra=edges(found-expected))


__all__ = ['evaluate', 'compare', 'wide', 'available_metrics', 'register_metric', 'register_group',
           'compare_networks', 'SurvivalMetrics', 'NetMetrics', 'LogMetrics']
