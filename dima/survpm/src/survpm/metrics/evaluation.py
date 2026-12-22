"""Оценка качества: :class:`Evaluator` и функции-входы. Результат — длинная таблица
``level, model, metric, value`` (``level`` — группа метрики).

Один расчёт на все сценарии::

    survpm.evaluate(model, test)                                   # модель survpm (или model.evaluate(test))
    survpm.evaluate_survival(S, test, times=t, case_ids=ids, train=train)   # чужие кривые S(t)
    survpm.metrics.evaluate_petri((net, im, fm), test)                     # сеть Петри PM4Py
    survpm.metrics.evaluate_log(synthetic, test)                           # два журнала
    survpm.evaluate(test=test, survival=S_df, petri=net, log=synthetic, train=train)   # готовые результаты

Группы и их входы — :data:`survpm.metrics.core.GROUPS`; список метрик — :func:`available_metrics`.
Явно названная метрика, которую нельзя посчитать, — ошибка с причиной; из ``"all"`` или группы
неприменимые метрики пропускаются, причины — в ``table.attrs["skipped"]`` и в предупреждении
:class:`~survpm.metrics.core.MetricsSkippedWarning`. Если метрика математически не определена на
этих данных (нет событий и т. п.), её значение — NaN, причина — там же.

Приоритет входов в :func:`evaluate`: явно переданный результат (``survival=``, ``petri=``,
``stochastic=``, ``log=``) заменяет расчёт моделью для своей группы; остальные группы считаются моделью.

Модули системы оценки: :mod:`~survpm.metrics.core` — метрики и реестр; :mod:`~survpm.metrics.data` —
форматы входов; :mod:`~survpm.metrics.inputs` — общая подготовка входов (сопоставление прогнозов и
риска, горизонты, способ риска); :mod:`~survpm.metrics.run` — цикл расчёта и порядок проверок;
:mod:`~survpm.metrics.results` — формат результата и конфигурация расчёта;
:mod:`~survpm.metrics.evaluators` — классы Evaluator. Здесь — публичные функции.
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping

import numpy as np
import pandas as pd

from . import builtin  # noqa: F401  (регистрирует встроенные метрики)
from .core import (IncompatibleInput, MetricsSkippedWarning, UndefinedMetric, available_metrics,
                   register_metric, resolve)
from .data import Outcomes, SurvivalPredictions
from .evaluators import (Evaluator, LikelihoodEvaluator, LogEvaluator, ModelEvaluator, NextEventEvaluator,
                         PetriEvaluator, RecoveryEvaluator, StructureEvaluator, SurvivalEvaluator)
from . import inputs as _in
from .inputs import _grid
from .results import (COLUMNS, KEYS, SKIPPED,  # noqa: F401
                      ComparabilityWarning, _check_comparable, _concat, _finish, best,
                      direction, evaluation_config, skipped, wide)
from .run import _Inputs, _run


def evaluate(model=None, test=None, metrics='all', *, train=None, survival=None, petri=None, stochastic=None,
             log=None, synthetic=None, truth=None, forecaster=None, horizons=None, case_ids=None, risk=None, seed=0,
             label='model', n_grid=400, state_mapping=None, recovery_options=None, risk_horizon=None,
             rmst_horizon=None, km_horizon=None):
    """Метрики модели и/или готовых результатов на журнале ``test``: таблица ``level, model, metric, value``.

    ``metrics`` — ``"all"`` (все применимые), группы (``"survival"``, ``"likelihood"``, ``"petri"``,
    ``"stochastic"``, ``"log"``, ``"next_event"``, ``"structure"``, ``"recovery"``; ``"net"`` =
    petri + stochastic; ``"nll"`` = likelihood), имена, объекты :class:`Metric` или функции.
    Готовые результаты: ``survival=`` (таблица ``case_id, horizon, survival`` или
    :class:`SurvivalPredictions`), ``risk=`` (скалярный риск: массив с ``case_ids=`` или Series по
    case_id), ``petri=(net, im, fm)``, ``stochastic=``, ``log=`` (журнал или генератор). Явный
    результат важнее модели в своей группе (см. :class:`ModelEvaluator`).
    ``train`` — обучающие данные (EventLog, :class:`Outcomes`, пара массивов): распределение цензуры,
    сеть Петри модели без train_log; ``horizons`` — горизонты оценки;
    ``risk_horizon``/``rmst_horizon`` — способ риска для C-index; ``km_horizon`` — конец окна
    сравнения с Каплан–Майером (как в :func:`evaluate_survival`); ``seed`` — генерация журнала моделью;
    ``truth`` — модель-истина (структура и восстановление). Модель не переобучается.
    Параметры расчёта — :func:`evaluation_config` (``table.attrs["evaluation_config"]``).
    """
    evaluator = ModelEvaluator(metrics, horizons=horizons, train=train, label=label, n_grid=n_grid, seed=seed,
                               forecaster=forecaster, risk_horizon=risk_horizon,
                               rmst_horizon=rmst_horizon, km_horizon=km_horizon)
    return evaluator.evaluate(model, test, survival=survival, petri=petri, stochastic=stochastic, log=log,
                              synthetic=synthetic, truth=truth, case_ids=case_ids, risk=risk,
                              state_mapping=state_mapping, recovery_options=recovery_options)


def evaluate_survival(predictions=None, test=None, *, train=None, metrics='survival', times=None, case_ids=None,
                      risk=None, durations=None, events=None, horizons=None, label='model', risk_horizon=None,
                      rmst_horizon=None, km_horizon=None):
    """Метрики прогнозов выживания без модели survpm.

    ``predictions`` — таблица ``case_id, horizon, survival``, :class:`SurvivalPredictions` или массив
    S (объекты × ``times``) с ``case_ids``; ``risk`` — скалярный риск (больше — событие раньше), для
    C-index без кривых. Исходы — ``test`` (EventLog после prepare или :class:`Outcomes`) или
    ``durations``/``events`` (обычный survival-датасет, строки в том же порядке). ``train`` — обучающие
    исходы для IPCW (IBS, td-AUC, IPCW C). ``times`` — сетка самого массива S; ``horizons`` — горизонты
    оценки (по умолчанию квантили времён событий теста; строго возрастающие, внутри сетки прогноза);
    ``risk_horizon`` — риск 1 − S(h) для C-index, ``rmst_horizon`` — граница RMST (риск −RMST, по
    умолчанию конец сетки), ``km_horizon`` — конец окна сравнения с Каплан–Майером.
    """
    evaluator = SurvivalEvaluator(metrics, horizons, train, label, risk_horizon, rmst_horizon=rmst_horizon,
                                  km_horizon=km_horizon)
    return evaluator.evaluate(predictions, test, times=times, case_ids=case_ids, risk=risk, durations=durations,
                              events=events)


def evaluate_petri(net, test, metrics='petri', *, train=None, label='model'):
    """Метрики сети Петри ``(net, im, fm)`` (PM4Py, любой алгоритм discovery) на журнале после prepare.
    Стохастические метрики (``"stochastic"``) требуют вероятностей переходов: ProcessModel или
    :class:`StochasticModel`; обычная сеть Петри для них не принимается."""
    return PetriEvaluator(metrics, label).evaluate(net, test, train=train)


def evaluate_log(candidate, reference, metrics='log', *, label='model'):
    """Сравнение журналов: ``candidate`` (синтетика, чужой генератор) против эталона ``reference``.
    См. направление несимметричных метрик в :class:`LogEvaluator`."""
    return LogEvaluator(metrics, label).evaluate(candidate, reference)


def compare(models, test, metrics='all', **kw):
    """Одна таблица для ``{имя: модель}`` (или списка: ``model_0``, …) при одинаковых условиях
    (тот же тест, горизонты, train, метрики)."""
    pairs = list(models.items()) if isinstance(models, Mapping) else [(f'model_{i}', m) for i, m in enumerate(models)]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', MetricsSkippedWarning)
        tables = [evaluate(model, test, metrics, label=name, **kw) for name, model in pairs]
    out = _concat(tables, [name for name, _ in pairs])
    _check_comparable(out)
    return _finish(out)


def compare_survival(predictions, test=None, *, train=None, metrics='survival', times=None, case_ids=None,
                     durations=None, events=None, horizons=None, risk_horizon=None, rmst_horizon=None,
                     km_horizon=None):
    """Сравнение готовых прогнозов ``{имя: S | таблица | SurvivalPredictions}`` при одинаковых
    горизонтах, train, наборе объектов, горизонте RMST и окне Каплан–Майера (у каждого массива — те же
    ``times``/``case_ids``; при разных концах сеток берётся общий, см. :meth:`SurvivalEvaluator.compare`)."""
    evaluator = SurvivalEvaluator(metrics, horizons, train, 'model', risk_horizon, rmst_horizon=rmst_horizon,
                                  km_horizon=km_horizon)
    return evaluator.compare(predictions, test, times=times, case_ids=case_ids, durations=durations, events=events)


def compare_petri(nets, test, metrics='petri', *, train=None):
    """Сравнение сетей Петри ``{имя: (net, im, fm)}`` на одном журнале."""
    return PetriEvaluator(metrics).compare(nets, test, train=train)


def compare_logs(candidates, reference, metrics='log'):
    """Сравнение нескольких журналов-кандидатов ``{имя: журнал}`` с одним эталоном."""
    return LogEvaluator(metrics).compare(candidates, reference)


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


def _only_groups(evaluator, groups, what):
    wrong = sorted({s.metric.name for s in evaluator.selected() if s.metric.group not in groups})
    if wrong:
        raise IncompatibleInput(f'{", ".join(map(repr, wrong))} cannot be computed from {what}: it gives only '
                                f'{"/".join(groups)} metrics; use survpm.evaluate for the rest')


class _EdgeLikelihood:
    """``nll`` модели ребра на наблюдениях (для общей группы ``likelihood``)."""

    def __init__(self, edge, durations, events, Z, entry):
        self.edge, self.args = edge, (durations, events, Z, entry)

    def nll(self, test=None):
        from ..models.edges import truncated_loglik
        durations, events, Z, entry = self.args
        value = -truncated_loglik(self.edge, durations, events, Z, entry)
        return dict(unseen_share=0., nll_per_interval=value / len(durations))


def edge_evaluate(edge, durations, events, Z=None, entry=None, train=None, metrics=('nll', 'survival'),
                  horizons=None, n_grid=200, label='model'):
    """См. :meth:`survpm.EdgeModel.evaluate` (``horizons`` — горизонты оценки)."""
    durations = np.asarray(durations, float)
    events = np.asarray(events, int)
    outcomes = Outcomes(durations, events)
    train = Outcomes.coerce(train, 'train')
    selected = resolve(metrics, ('likelihood', 'survival'), 'survival')
    horizons = _grid(horizons)

    def likelihood():
        return _EdgeLikelihood(edge, durations, events, Z, entry), None, dict(cache={})

    def survival():
        if entry is not None and np.any(np.asarray(entry, float) > 0):
            raise IncompatibleInput('survival metrics of an edge with entry (left truncation) need conditional '
                                    'curves S(t)/S(entry); only nll_per_interval is computed')
        if durations.max() <= 0:
            raise UndefinedMetric('all durations are zero: no time grid')
        grid = np.linspace(0., durations.max(), n_grid)
        if horizons is not None:
            grid = np.unique(np.r_[grid, horizons[horizons >= 0]])
        S = np.asarray(edge.survival(grid, Z), float)
        if S.shape[0] == 1 and len(durations) > 1:
            S = np.repeat(S, len(durations), axis=0)
        return _in.survival_input(SurvivalPredictions(S, grid), outcomes, train, horizons=horizons,
                                  source='edge survival S(t | z)')
    return _finish(_run(selected, _Inputs(dict(likelihood=likelihood, survival=survival)), label))


__all__ = ['skipped', 'evaluation_config', 'ComparabilityWarning', 'evaluate', 'evaluate_survival', 'evaluate_petri', 'evaluate_log', 'compare', 'compare_survival',
           'compare_petri', 'compare_logs', 'wide', 'best', 'direction', 'available_metrics', 'register_metric',
           'compare_networks', 'Evaluator', 'SurvivalEvaluator', 'PetriEvaluator',
           'LogEvaluator', 'LikelihoodEvaluator', 'NextEventEvaluator', 'StructureEvaluator', 'RecoveryEvaluator',
           'ModelEvaluator']
