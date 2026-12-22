"""Синтетические эксперименты: результат генерации с истиной и сохранение для воспроизведения.

``generator.simulate(start, censoring, seed)`` → :class:`SimulationResult`::

    observed   — журнал после цензуры (то, что видит исследователь и модель)
    complete   — те же траектории до цензуры
    truth      — истина: case_id, timestamp, name, value (скрытые признаки, профили, источники событий)
    config     — seed, генератор, цензура, правила, версии библиотек

Истина не попадает в журнал и в признаки модели. ``result.save(path)`` пишет обычные CSV и
``config.json``; ``SimulationResult.load(path)`` читает их обратно.
"""
import json
import platform
from uuid import uuid4
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .eventlog import EventLog

TRUTH_COLUMNS = ['case_id', 'timestamp', 'name', 'value']
_TABLES = ('events', 'cases', 'measurements', 'observation')


def environment():
    """Версии survpm, Python и основных зависимостей (для конфигурации эксперимента)."""
    from importlib import metadata
    from . import __version__
    versions = {}
    for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'scikit-survival', 'pm4py'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return dict(survpm=__version__, python=platform.python_version(), packages=versions)


def describe_object(obj, depth=3):
    """Описание объекта для конфигурации: класс, простые параметры, вложенные объекты (до ``depth``
    уровней: модель, правило выбора, признаки, цензура, скрытая динамика), функции — по имени, короткий
    ``repr`` модели. Данные (таблицы, журналы) не пишутся."""
    if obj is None:
        return None
    if isinstance(obj, (str, int, float, bool)):
        return obj
    if callable(obj) and not hasattr(obj, '__dict__') or type(obj).__name__ in ('function', 'method', 'builtin_function_or_method'):
        return f'<function {getattr(obj, "__qualname__", repr(obj))}>'
    out = {'class': f'{type(obj).__module__}.{type(obj).__qualname__}'}
    text = repr(obj)
    if ' object at 0x' not in text and len(text) <= 500:
        out['repr'] = text
    table = getattr(obj, 'edges_table', None)
    if callable(table) and getattr(obj, 'fitted', False):
        try:                       # обученная модель: параметры каждого ребра (describe), p и среднее время
            rows = table()
            out['edges_table'] = json.loads(rows.head(500).to_json(orient='records', default_handler=str))
        except Exception:          # описание не должно ломать эксперимент
            pass
    for key, value in getattr(obj, '__dict__', {}).items():
        if key.startswith('_') or key in ('train_log', 'training_intervals', 'training', 'training_X'):
            continue
        out_value = _describe_value(value, depth)
        if out_value is not _SKIP:
            out[key] = out_value
    return out


_SKIP = object()


def _describe_value(value, depth):
    import numpy as np
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, (pd.DataFrame, pd.Series, EventLog, np.ndarray)):
        return _SKIP
    if isinstance(value, (list, tuple, frozenset, set)):
        items = [_describe_value(v, depth - 1) for v in value]
        if any(v is _SKIP for v in items) or len(items) > 200:
            return _SKIP
        try:
            return sorted(items) if isinstance(value, (set, frozenset)) else items
        except TypeError:
            return items
    if isinstance(value, dict):
        if len(value) > 200:
            return _SKIP
        out = {}
        for k, v in value.items():
            v = _describe_value(v, depth - 1)
            if v is not _SKIP:
                out[str(k)] = v
        return out
    if callable(value) and not hasattr(value, 'predict') and type(value).__name__ in ('function', 'method', 'partial'):
        return f'<function {getattr(value, "__qualname__", repr(value))}>'
    if depth <= 0:
        return type(value).__qualname__
    if hasattr(value, '__dict__'):
        return describe_object(value, depth - 1)
    return repr(value)[:200]


def describe_start(log):
    """Сводка стартового журнала для конфигурации: число объектов, стартовые состояния, даты."""
    if log is None:
        return None
    ev = log.events
    first = ev.sort_values('timestamp', kind='stable').groupby('case_id', sort=False).head(1)
    return dict(n_cases=int(ev.case_id.nunique()), n_events=int(len(ev)),
                start_states={str(k): int(v) for k, v in first.activity.value_counts().items()},
                first_time=str(ev.timestamp.min()) if len(ev) else None,
                last_time=str(ev.timestamp.max()) if len(ev) else None,
                static=list(map(str, log.cases.columns)), measurements=int(len(log.measurements)))


@dataclass
class SimulationResult:
    """Результат синтетического эксперимента: ``observed``, ``complete``, ``truth``, ``config``."""
    observed: EventLog
    complete: EventLog
    truth: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=TRUTH_COLUMNS))
    config: dict = field(default_factory=dict)

    def case_truth(self, names=None, at='first'):
        """Истина по объектам: строка — ``case_id``, колонки — имена истины; ``at="first"`` (значение на
        старте, например профиль) или ``"last"``."""
        if at not in ('first', 'last'):
            raise ValueError('at: "first" or "last"')
        truth = self.truth
        if names is not None:
            names = [names] if isinstance(names, str) else list(names)
            truth = truth.loc[truth.name.isin(names)]
        ordered = truth.sort_values('timestamp', kind='stable')
        table = ordered.groupby(['case_id', 'name']).value.agg(at).unstack('name')
        return table.reindex(self.complete.case_ids).rename_axis(columns=None)

    def save(self, path):
        """Каталог с CSV (``observed_*``, ``complete_*``, ``truth.csv``), ``config.json`` и ``schema.json``
        (типы колонок: :meth:`load` восстанавливает их — строковые ``case_id`` вида «001», числа,
        логические и категориальные признаки, смешанные значения замеров и истины)."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        # В CSV пустая строка и пропуск различаются по служебному маркеру конкретного файла.
        null = uuid4().hex
        schema = {'null_marker': null}
        for prefix, log in (('observed', self.observed), ('complete', self.complete)):
            for name in _TABLES:
                table = getattr(log, name)
                if name == 'cases':
                    table = table.reset_index()
                if 'value' in table and name == 'measurements':
                    table = table.assign(value_type=_value_types(table['value']))
                schema[f'{prefix}_{name}'] = {c: str(t) for c, t in table.dtypes.items()}
                table.to_csv(path / f'{prefix}_{name}.csv', index=False, na_rep=null)
        truth = self.truth.assign(value_type=_value_types(self.truth['value']))
        schema['truth'] = {c: str(t) for c, t in truth.dtypes.items()}
        truth.to_csv(path / 'truth.csv', index=False, na_rep=null)
        config = dict(self.config, rules_observed=self.observed.rules, rules_complete=self.complete.rules)
        (path / 'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False, default=str),
                                          encoding='utf-8')
        (path / 'schema.json').write_text(json.dumps(schema, indent=2), encoding='utf-8')
        return path

    @classmethod
    def load(cls, path):
        """Прочитать каталог :meth:`save` (с ``schema.json`` — с исходными типами колонок)."""
        path = Path(path)
        config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
        schema_file = path / 'schema.json'
        schema = json.loads(schema_file.read_text(encoding='utf-8')) if schema_file.exists() else None
        null = schema.get('null_marker', '') if schema else ''
        logs = {}
        for prefix in ('observed', 'complete'):
            t = {name: _read(path / f'{prefix}_{name}.csv', None if schema is None else schema.get(f'{prefix}_{name}'),
                             legacy_index=(name == 'cases' and schema is None), null=null)
                 for name in _TABLES}
            t['cases'] = t['cases'].set_index('case_id')
            t['observation']['reason'] = t['observation']['reason'].fillna('')
            t['measurements'] = _restore_values(t['measurements'])
            logs[prefix] = EventLog(t['events'], t['cases'], t['measurements'], None, t['observation'],
                                    config.get(f'rules_{prefix}'))
        truth = _restore_values(_read(path / 'truth.csv', None if schema is None else schema.get('truth'), null=null))
        config = {k: v for k, v in config.items() if not k.startswith('rules_')}
        return cls(observed=logs['observed'], complete=logs['complete'], truth=truth, config=config)


def _value_types(values):
    """Тип каждого значения: ``num``, ``bool``, ``str`` или ``na`` (колонка значений бывает смешанной)."""
    def kind(v):
        if v is None or (isinstance(v, float) and v != v):
            return 'na'
        if isinstance(v, (bool,)) or type(v).__name__ == 'bool_':
            return 'bool'
        if isinstance(v, (int, float)) or type(v).__module__ == 'numpy':
            return 'num'
        return 'str'
    return [kind(v) for v in values]


def _restore_values(table):
    """Значения по ``value_type``: числа — float, логические — bool, строки — как есть."""
    if 'value_type' not in table:
        if 'value' in table:
            table['value'] = _maybe_numeric(table['value'])
        return table
    raw, kinds = table['value'].astype(object), table.pop('value_type').to_numpy()
    out = []
    for v, k in zip(raw, kinds):
        if k == 'num':
            out.append(float(v))
        elif k == 'bool':
            out.append(str(v) == 'True')
        elif k == 'na':
            out.append(None)
        else:
            out.append(str(v))
    table['value'] = pd.Series(out, index=table.index, dtype=object)
    if all(k in ('num', 'na') for k in kinds):
        table['value'] = pd.to_numeric(table['value'])
    return table


def _read(file, types, legacy_index=False, null=''):
    """CSV с типами из ``schema.json`` (без схемы — как в версиях до 0.6.0)."""
    if types is None:
        table = pd.read_csv(file, index_col=0 if legacy_index else None)
        if legacy_index:
            table = table.reset_index().rename(columns={table.index.name or 'index': 'case_id'})
        for column in ('timestamp', 'end'):
            if column in table:
                table[column] = pd.to_datetime(table[column], utc=True, format='ISO8601')
        return table
    text = [c for c, t in types.items() if t in ('object', 'string', 'str') or t.startswith('category')]
    table = pd.read_csv(file, dtype={c: str for c in text}, keep_default_na=False, na_values=[null])
    for column, kind in types.items():
        if column not in table or column in ('value', 'value_type'):
            continue
        if kind.startswith('datetime64'):
            table[column] = pd.to_datetime(table[column], utc=True, format='ISO8601')
            if 'UTC' not in kind and '[' in kind and ',' not in kind:
                table[column] = table[column].dt.tz_localize(None)
        elif kind == 'bool':
            table[column] = table[column].map({True: True, False: False, 'True': True, 'False': False})
        elif kind.startswith('category'):
            table[column] = table[column].astype('category')
        elif kind not in ('object', 'string', 'str'):
            try:
                table[column] = table[column].astype(kind)
            except (TypeError, ValueError):
                pass
    return table


def _maybe_numeric(values):
    numeric = pd.to_numeric(values, errors='coerce')
    return numeric if numeric.notna().sum() == values.notna().sum() else values
