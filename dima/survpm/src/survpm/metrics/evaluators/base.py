"""Базовый класс :class:`Evaluator`: настроенные условия оценки, применимые к разным входам."""
from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Mapping

from ..core import MetricsSkippedWarning, available_metrics, resolve
from ..results import _check_comparable, _concat, _finish
from ..run import _Inputs, _run


class Evaluator(ABC):
    """Настроенные условия оценки (метрики, горизонты, train), применимые к любым входам.

    Подкласс задаёт ``groups`` (группы метрик) и :meth:`inputs` — как из своего входа получить
    ``{группа: функция → (predictions, test, context)}``. Общий расчёт, проверки, пропуски с
    причинами и формат результата — в базовом классе.
    """
    groups: tuple = ()
    default_metrics = None

    def __init__(self, metrics=None, label='model'):
        self.metrics = metrics if metrics is not None else (self.default_metrics or list(self.groups))
        self.label = label
        self.selected()                                  # проверка имён сразу

    @abstractmethod
    def inputs(self, predictions, test, **kwargs) -> dict:
        """``{группа: функция без аргументов → (predictions, test, context)}``."""

    def available_metrics(self):
        """Метрики, которые этот Evaluator умеет считать (по группам)."""
        table = available_metrics()
        return table.loc[table.level.isin(self.groups)].reset_index(drop=True)

    def selected(self, metrics=None):
        return resolve(self.metrics if metrics is None else metrics, self.groups,
                       self.groups[0] if self.groups else None)

    def evaluate(self, predictions, test=None, *, label=None, metrics=None, **kwargs):
        """Длинная таблица ``level, model, metric, value`` для одного входа."""
        selected = self.selected(metrics)
        self._selection = selected                      # какие метрики нужны (чтобы не строить лишнего)
        makers = self.inputs(predictions, test, **kwargs)
        checks = makers.pop('_checks', None) if isinstance(makers, dict) else None
        table = _run(selected, _Inputs(makers, checks), self.label if label is None else label)
        return _finish(table)

    def fixed(self, test, **kwargs):
        """Условия, общие для сравнения нескольких входов (например горизонты); по умолчанию — те же."""
        return self

    def compare(self, items, test=None, **kwargs):
        """Таблица для ``{имя: вход}`` (или списка: ``model_0``, …) при одинаковых условиях."""
        pairs = list(items.items()) if isinstance(items, Mapping) else [(f'model_{i}', x) for i, x in enumerate(items)]
        same = self.fixed(test, **kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', MetricsSkippedWarning)
            tables = [same.evaluate(x, test, label=name, **kwargs) for name, x in pairs]
        out = _concat(tables, [name for name, _ in pairs])
        _check_comparable(out)
        return _finish(out)
