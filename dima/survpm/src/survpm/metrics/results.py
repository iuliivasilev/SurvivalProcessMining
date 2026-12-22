"""Формат результата оценки: длинная таблица ``level, model, metric, value``, причины пропусков
(``table.attrs["skipped"]``), параметры расчёта (``table.attrs["evaluation_config"]``), склейка
таблиц нескольких моделей и фолдов, проверка сопоставимости, широкая таблица и лучшая модель."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

from .core import REGISTRY, MetricsSkippedWarning


COLUMNS = ['level', 'model', 'metric', 'value']


#: дополнительные колонки, которые различают строки результата (не усредняются в :func:`wide`)
KEYS = ['fold', 'subset', 'horizon', 'target', 'state']


SKIPPED = ['metric', 'level', 'reason', 'message', 'status']


class ComparabilityWarning(UserWarning):
    """Модели сравнения оценены в разных условиях (объекты, горизонты, train, способ риска)."""


def _versions():
    import sys
    from importlib import metadata
    out = {}
    for name, module in [('survpm', 'survpm'), ('numpy', 'numpy'), ('pandas', 'pandas'), ('scipy', 'scipy'),
                         ('scikit-survival', 'sksurv'), ('pm4py', 'pm4py'), ('ebi-pm', 'ebi'), ('POT', 'ot'),
                         ('jellyfish', 'jellyfish')]:
        if module in ('survpm', 'numpy', 'pandas') or module in sys.modules:
            try:
                out[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                out[name] = getattr(sys.modules.get(module), '__version__', None)
    return out


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def evaluation_config(table, as_json=False):
    """Параметры, с которыми посчитана таблица метрик: список записей (по одной на модель и фолд) с
    посчитанными метриками, горизонтами, сеткой прогноза, способом риска, оценкой цензуры, числом
    объектов/событий/цензур, исключёнными горизонтами, алгоритмами, seed и версиями пакетов.
    ``as_json=True`` — строка JSON."""
    config = table.attrs.get('evaluation_config') or []
    if as_json:
        import json
        return json.dumps(config, ensure_ascii=False, indent=1)
    return config


def _text(error):
    return str(error).replace('\n', ' ')


def _finish(table):
    skipped = [r for r in table.attrs.get('skipped') or [] if r.get('status') != 'not_applicable']
    if skipped:
        by_message = {}
        for r in skipped:                       # одна строка на причину: «p_mae, p_tvd … [input]: pass truth=»
            message = re.sub(rf"^'{re.escape(str(r['metric']))}' ", '', str(r['message']))   # «x requires pm4py» → общее
            names = by_message.setdefault((r['reason'], message), [])
            if r['metric'] not in names:
                names.append(r['metric'])
        text = '; '.join(f'{", ".join(n)} [{reason}]: {message}' for (reason, message), n in by_message.items())
        warnings.warn(f'Some metrics were not computed or are undefined: {text}. '
                      'Details: survpm.skipped(table)', MetricsSkippedWarning,
                      stacklevel=3)
    return table


def _concat(tables, labels=None, extra=None):
    """Склейка таблиц с сохранением пропусков и конфигураций (не перезаписывают друг друга);
    ``extra`` — по словарю на таблицу (например ``{"fold": 2}``), добавляется к её записям."""
    keep = [i for i, t in enumerate(tables) if t is not None]
    skipped, configs = [], []
    for i in keep:
        t = tables[i]
        label = labels[i] if labels is not None else None
        more = extra[i] if extra is not None else {}
        skipped += [{**r, **({'model': label} if label is not None else {}), **more}
                    for r in t.attrs.get('skipped') or []]
        configs += [{**c, **({'model': label} if label is not None else {}), **more}
                    for c in t.attrs.get('evaluation_config') or []]
    tables = [tables[i] for i in keep]
    for t in tables:
        t.attrs = {}
    out = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=COLUMNS)
    out.attrs = {'skipped': skipped, 'evaluation_config': configs}
    return out


#: что должно совпадать у моделей одного сравнения (ключи конфигурации группы survival)
_COMPARABLE = ('n_objects', 'n_events', 'horizons', 'train_objects', 'rmst_horizon', 'risk_horizon', 'km_horizon')


def _check_comparable(table, by=()):
    """Предупреждение, если модели одного сравнения (внутри ``by``, например фолда) оценены в разных
    условиях: разные объекты, горизонты, train для IPCW, способ получения риска."""
    groups = {}
    for c in table.attrs.get('evaluation_config') or []:
        key = tuple(c.get(k) for k in by)
        groups.setdefault(key, []).append(c)
    problems = []
    for key, configs in groups.items():
        for group in ('survival',):
            seen = {}
            for c in configs:
                g = (c.get('groups') or {}).get(group)
                if not g:
                    continue
                for k in _COMPARABLE:
                    seen.setdefault(k, {})[c.get('model')] = repr(g.get(k))
            for k, by_model in seen.items():
                if len(set(by_model.values())) > 1:
                    where = f' ({", ".join(f"{b}={v}" for b, v in zip(by, key))})' if by else ''
                    problems.append(f'{group}.{k}{where}: ' + ', '.join(f'{m}={v}' for m, v in by_model.items()))
    if problems:
        warnings.warn('Models are evaluated under different conditions: ' + '; '.join(problems[:6]),
                      ComparabilityWarning, stacklevel=3)
    return problems


def skipped(table):
    """Почему метрики из ``"all"``/группы не посчитаны или равны NaN: таблица
    ``metric, level, reason, message, status`` (``reason``: input, dependency, train, undefined;
    ``status``: skipped, nan, not_applicable — группа из ``"all"`` без своего входа, без предупреждения)."""
    rows = list(table.attrs.get('skipped') or [])
    columns = SKIPPED + (['model'] if any('model' in r for r in rows) else [])
    return pd.DataFrame(rows, columns=columns)


def wide(table):
    """Длинная таблица → строки ``level, metric`` (и ``subset``/``horizon``/``target``/``state``),
    колонки — модели (и фолды). Повторы одной ячейки — ошибка, а не молчаливое среднее."""
    keys = [c for c in KEYS if c in table.columns and c != 'fold']
    index = ['level', 'metric'] + keys
    columns = ['model'] + (['fold'] if 'fold' in table.columns else [])
    dup = table.duplicated(index + columns)
    if dup.any():
        example = table.loc[dup, index + columns].iloc[0].to_dict()
        raise ValueError(f'Several values for one cell, e.g. {example}: add a distinguishing column')
    # только существующие сочетания ключей (без декартова произведения level × metric), порядок — как в таблице
    frame = table[index + columns + ['value']].copy()
    for c in index + columns:
        if frame[c].isna().any():
            frame[c] = frame[c].astype(object).where(frame[c].notna(), '')
    result = frame.set_index(index + columns)['value'].unstack(columns)
    rows = pd.MultiIndex.from_frame(frame[index].drop_duplicates())
    cols = frame[columns].drop_duplicates()
    cols = pd.Index(cols[columns[0]]) if len(columns) == 1 else pd.MultiIndex.from_frame(cols)
    return result.reindex(index=rows, columns=cols)


def direction(metric_name):
    """``greater_is_better`` метрики по имени (``"ibs:D"`` → как у ``ibs``); неизвестно — ``None``."""
    base = str(metric_name).split(':')[0]
    return REGISTRY.get(base).greater_is_better if base in REGISTRY else None


def best(table, by=None):
    """Лучшая модель по каждой метрике с учётом направления (``greater_is_better``); метрики без
    направления пропускаются. ``by`` — колонки, внутри которых выбирать (по умолчанию все ключи).
    При равенстве лучших значений в ``best_model`` перечислены все такие модели через запятую."""
    keys = by if by is not None else ['level', 'metric'] + [c for c in KEYS if c in table.columns]
    rows = []
    for key, part in table.dropna(subset=['value']).groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        info = dict(zip(keys, key))
        better = direction(info.get('metric'))
        if better is None:
            continue
        value = part.value.max() if better else part.value.min()
        winners = part.loc[part.value == value, 'model'].astype(str).unique()
        rows.append({**info, 'best_model': ', '.join(winners), 'value': value, 'greater_is_better': better})
    return pd.DataFrame(rows, columns=keys + ['best_model', 'value', 'greater_is_better'])
