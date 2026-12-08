"""Кросс-валидация по трассам: k фолдов, модели обучаются на train, метрики — на test.

::

    cv = CrossValidator(k=5).add_metrics("survival", "net")       # группы или имена; по умолчанию ничего
    results = cv.run(log)                                          # fold, level, model, metric, value
    summarize(results)                                             # среднее и std по фолдам

Модели по умолчанию: ``naive`` (только завершённые ожидания) и ``censor_aware`` (с цензурой);
свои — ``models={"имя": функция(train) → обученная модель}`` или необученный ``ProcessModel``.
При метриках сети добавляется строка ``inductive`` — Inductive Miner по train (только PM4Py-метрики).
Фолды — :meth:`EventLog.folds`: равны по доле цензурированных трасс.
"""

import pandas as pd

from .api import COLUMNS, evaluate, resolve
from .net import PETRI, NetMetrics, inductive_net


def default_models(features=None):
    from ..process import ProcessModel
    return {'naive': lambda train: ProcessModel().fit(train, features, use_censoring=False),
            'censor_aware': lambda train: ProcessModel().fit(train, features)}


class CrossValidator:
    """``k`` фолдов по трассам; ``models`` — ``{имя: функция(train) | ProcessModel}``;
    ``inductive`` — добавить Inductive Miner к метрикам сети; ``features`` — признаки моделей по умолчанию."""

    def __init__(self, k=5, seed=2026, models=None, inductive=True, features=None):
        self.k, self.seed, self.inductive = k, seed, inductive
        self.models = dict(models) if models is not None else default_models(features)
        self.metrics, self.custom = [], {}

    def add_metrics(self, *names, **custom):
        """Метрики: ``"all"``, группа (``"survival"``, ``"net"``, ``"log"``), ``"nll"`` или имена;
        свои — ``имя=функция(model, test)``. Возвращает ``self``."""
        resolve(list(names), custom)            # проверка имён
        self.metrics.extend(names)
        self.custom.update(custom)
        return self

    def remove_metrics(self, *names):
        """Убрать метрики, добавленные раньше (по тем же именам)."""
        self.metrics = [n for n in self.metrics if n not in names]
        for name in names:
            self.custom.pop(name, None)
        return self

    def fit(self, name, spec, train):
        return spec(train) if callable(spec) and not hasattr(spec, 'fit') else spec.fit(train)

    def run(self, log, progress=print, **kw):
        """Длинная таблица ``fold, level, model, metric, value``. ``kw`` передаются в :func:`evaluate`."""
        if not self.metrics and not self.custom:
            raise ValueError("No metrics selected: add_metrics('all'), add_metrics('survival'), add_metrics('km_sup') …")
        groups, _ = resolve(self.metrics, self.custom)
        names = [n for level in groups for n in groups[level]] + list(self.custom)
        net_names = [n for n in groups.get('net', []) if n in PETRI]
        tables = []
        for index, (train, test) in enumerate(log.folds(self.k, self.seed)):
            seed = self.seed + 1000 * index
            for name, spec in self.models.items():
                model = self.fit(name, spec, train)
                table = evaluate(model, test, names, seed=seed, label=name, custom=self.custom, **kw)
                tables.append(table.assign(fold=index))
            if self.inductive and net_names:
                table = NetMetrics(net_names).table(inductive_net(train), test, 'inductive')
                tables.append(table.assign(fold=index))
            if progress:
                progress(f'fold {index + 1}/{self.k} done')
        result = pd.concat(tables, ignore_index=True)
        return result[['fold'] + COLUMNS]


def summarize(table):
    """Среднее и стандартное отклонение по фолдам: строки ``level, metric``, колонки — модели × (mean, std)."""
    stats = table.groupby(['level', 'metric', 'model'], sort=False).value.agg(['mean', 'std'])
    return stats.unstack('model').swaplevel(axis=1).sort_index(axis=1, level=0, sort_remaining=False)


def paired_differences(table, metric, baseline='naive', other='censor_aware'):
    """Разница ``other − baseline`` по метрике внутри каждого фолда."""
    part = table.loc[(table.metric == metric) & table.model.isin([baseline, other])]
    wide = part.pivot_table(index='fold', columns='model', values='value')
    wide['difference'] = wide[other] - wide[baseline]
    return wide


__all__ = ['CrossValidator', 'summarize', 'paired_differences', 'default_models']
