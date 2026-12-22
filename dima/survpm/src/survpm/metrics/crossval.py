"""Кросс-валидация по трассам: k фолдов, модели обучаются на train, метрики — на test.

::

    cv = CrossValidator(k=5).add_metrics("survival", "net")       # группы или имена; по умолчанию ничего
    results = cv.run(log)                                          # fold, level, model, metric, value
    summarize(results)                                             # среднее и std по фолдам

Модели по умолчанию: ``naive`` (только завершённые ожидания) и ``censor_aware`` (с цензурой);
свои — ``models={"имя": функция(train) → обученная модель}`` или необученный ``ProcessModel``.
При метриках сети добавляется строка ``inductive`` — Inductive Miner по train (только PM4Py-метрики).
Фолды — :meth:`EventLog.folds`: равны по доле цензурированных трасс. Другое разбиение —
``splitter=`` (:mod:`survpm.splitters`: по группам объектов, по времени); после ``run`` таблица
разбиения ``fold, case_id, role`` — в ``cv.folds_``.
"""

from copy import deepcopy

import pandas as pd

from .results import COLUMNS
from .net import inductive_net


def default_models(features=None):
    from ..process import ProcessModel
    return {'naive': lambda train: ProcessModel().fit(train, features, use_censoring=False),
            'censor_aware': lambda train: ProcessModel().fit(train, features)}


class CrossValidator:
    """``k`` фолдов по трассам; ``models`` — ``{имя: функция(train) | ProcessModel}``;
    ``inductive`` — добавить Inductive Miner к метрикам сети; ``features`` — признаки моделей по умолчанию;
    ``splitter`` — :class:`~survpm.splitters.Splitter` вместо ``k``/``seed`` (по умолчанию
    ``KFoldSplitter(k, seed)`` — те же фолды, что :meth:`EventLog.folds`)."""

    def __init__(self, k=5, seed=2026, models=None, inductive=True, features=None, splitter=None):
        from ..splitters import KFoldSplitter
        self.k, self.seed, self.inductive = k, seed, inductive
        self.splitter = splitter if splitter is not None else KFoldSplitter(k, seed)
        self.folds_ = None
        self.models = dict(models) if models is not None else default_models(features)
        self.metrics = []

    def add_metrics(self, *metrics):
        """Метрики: ``"all"``, группы (``"survival"``, ``"likelihood"``, ``"petri"``, ``"log"`` …), имена,
        объекты :class:`~survpm.Metric` или функции (как в :func:`survpm.evaluate`). Возвращает ``self``."""
        from .evaluators import ModelEvaluator
        ModelEvaluator(list(self.metrics) + list(metrics))   # проверка имён
        self.metrics.extend(metrics)
        return self

    def remove_metrics(self, *names):
        """Убрать метрики, добавленные раньше (по тем же именам или объектам)."""
        self.metrics = [m for m in self.metrics if m not in names and getattr(m, 'name', None) not in names]
        return self

    def fit(self, name, spec, train):
        """Обученная модель для фолда: ``spec(train)`` или ``fit`` на глубокой копии ``spec``
        (состояние модели не переходит из фолда в фолд)."""
        if callable(spec) and not hasattr(spec, 'fit'):
            return spec(train)
        return deepcopy(spec).fit(train)

    def run(self, log, progress=print, **kw):
        """Длинная таблица ``fold, level, model, metric, value``. ``kw`` передаются в :func:`evaluate`
        (``horizons``, ``n_grid``, ``risk_horizon``, ``rmst_horizon``…; ``forecaster`` — только
        функция ``model → forecaster``). ``seed`` — основа seed оценки (генерация журналов моделью,
        симуляционные прогнозы): в фолде i — ``seed + 1000·i``; по умолчанию ``seed`` конструктора.
        Разбиение на фолды задаёт только конструктор (``seed``/``splitter``), ``run(seed=)`` его не меняет.
        Пользовательские метрики получают свежую копию (:meth:`Metric.clone`) в каждой модели и фолде.

        В каждом фолде модель обучается на его train, метрики считаются на его test, а всё, что
        зависит от данных оценки (распределение цензуры для IPCW, горизонты по умолчанию, прогноз), —
        по train и test этого же фолда. Внешние ``train=``, готовые прогнозы и журналы (``survival=``,
        ``risk=``, ``log=`` …) не принимаются: они смешали бы фолды. Параметры расчёта по фолдам —
        :func:`~survpm.metrics.evaluation_config`."""
        _check_run_kw(kw)
        kw = dict(kw)
        base_seed = int(kw.pop('seed', self.seed))     # seed оценки фолда i: base_seed + 1000·i
        import warnings
        from .evaluators import ModelEvaluator, PetriEvaluator
        from .results import _check_comparable, _concat, _finish
        from .core import MetricsSkippedWarning
        if not self.metrics:
            raise ValueError("No metrics selected: add_metrics('all'), add_metrics('survival'), add_metrics('km_sup') …")
        evaluator = ModelEvaluator(list(self.metrics))
        petri = [s.metric for s in evaluator.selected() if s.metric.group == 'petri']
        tables, labels, extra = [], [], []
        pairs = self.splitter.split(log)
        self.folds_ = self.splitter.table(log)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', MetricsSkippedWarning)
            for index, (train, test) in enumerate(pairs):
                seed = base_seed + 1000 * index
                for name, spec in self.models.items():
                    model = self.fit(name, spec, train)
                    table = evaluate_fold(evaluator, model, test, train, seed, name, kw)
                    tables.append(_with_fold(table, index))
                    labels.append(name)
                    extra.append(dict(fold=index, seed=seed, train_ids=_ids(train), test_ids=_ids(test)))
                if self.inductive and petri and _has_pm4py():
                    table = PetriEvaluator(petri).evaluate(inductive_net(train), test, label='inductive')
                    tables.append(_with_fold(table, index))
                    labels.append('inductive')
                    extra.append(dict(fold=index))
                if progress:
                    progress(f'fold {index + 1}/{len(pairs)} done')
        result = _concat(tables, labels, extra)
        attrs = result.attrs
        result = result[['fold'] + COLUMNS]
        result.attrs = attrs
        _check_comparable(result, by=('fold',))
        return _finish(result)


#: аргументы, которые нельзя передать в CrossValidator.run: они не зависят от фолда и смешали бы
#: данные фолдов (train для IPCW, готовые прогнозы и журналы всей выборки)
FOLD_OWN = ('train', 'survival', 'petri', 'stochastic', 'log', 'synthetic', 'risk', 'case_ids', 'truth')


def _check_run_kw(kw):
    bad = [k for k in FOLD_OWN if k in kw]
    if bad:
        raise ValueError(f'CrossValidator.run does not take {", ".join(bad)}=: in each fold the train part, the '
                         'model and all its results come from that fold only (fixed external results would mix '
                         'the folds). Use survpm.evaluate for one fixed split.')
    forecaster = kw.get('forecaster')
    if forecaster is not None and (hasattr(forecaster, 'survival') or not callable(forecaster)):
        raise ValueError('forecaster= in CrossValidator.run must be a function model -> forecaster: a ready '
                         'forecaster is bound to a model fitted outside the fold')


def evaluate_fold(evaluator, model, test, train, seed, label, kw):
    """Метрики одной модели в одном фолде. Train — всегда train этого фолда (IPCW, горизонты по
    умолчанию, сеть Петри модели); прогноз — по модели этого фолда; кэши — заново на каждый вызов."""
    from copy import copy
    from .inputs import _grid
    kw = dict(kw)
    _check_run_kw(kw)
    evaluator = copy(evaluator)
    horizons = kw.pop('horizons', None)
    if horizons is not None:
        evaluator.horizons = _grid(horizons)          # та же проверка сетки, что в конструкторе
    if 'n_grid' in kw:
        evaluator.n_grid = int(kw.pop('n_grid'))
    for key in ('risk_horizon', 'rmst_horizon', 'km_horizon'):
        if key in kw:
            value = kw.pop(key)
            setattr(evaluator, key, None if value is None else float(value))
    if evaluator.risk_horizon is not None and evaluator.rmst_horizon is not None:
        raise ValueError('Give either risk_horizon (risk 1 - S(h)) or rmst_horizon (risk -RMST), not both')
    factory = kw.pop('forecaster', None)
    evaluator.forecaster = factory(model) if factory is not None else None
    evaluator.train = None
    return evaluator.evaluate(model, test, label=label, seed=seed, train=train, **kw)


def _has_pm4py():
    # Inductive Miner строится PM4Py; без него строка inductive не добавляется (метрики сети моделей
    # и так пропущены с причиной «dependency»), а явный запрос метрики сети даёт ошибку у самой модели.
    import importlib.util
    return importlib.util.find_spec('pm4py') is not None


def _with_fold(table, index):
    attrs = table.attrs
    out = table.assign(fold=index)
    out.attrs = attrs
    return out


def _ids(log):
    """Идентификаторы объектов фолда (для проверки разбиения в конфигурации): число и хэш списка."""
    import hashlib
    ids = sorted(map(str, log.observation.case_id))
    return dict(n=len(ids), sha1=hashlib.sha1('\x1f'.join(ids).encode()).hexdigest()[:16])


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
