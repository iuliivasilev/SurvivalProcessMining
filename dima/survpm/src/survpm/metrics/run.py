"""Общий цикл расчёта метрик для всех Evaluator: ленивые входы групп и порядок проверок
(совместимость входа и train → зависимости → построение входа → расчёт)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core import IncompatibleInput, MetricUnavailable, MissingTrain, UndefinedMetric
from .data import SurvivalPredictions
from .results import COLUMNS, _jsonable, _text, _versions


class _Inputs:
    """Ленивые входы групп: ``{группа: функция → (predictions, test, context)}``, каждый — один раз.

    ``checks`` — ``{группа: функция(metric)}``: дешёвая проверка применимости без построения входа
    (для групп, вход которых дорог: прогноз модели, генерация журнала). Для остальных групп вход
    дешёвый и строится уже при проверке."""

    def __init__(self, makers, checks=None):
        self.makers, self.checks, self.done = makers, dict(checks or {}), {}

    def get(self, group):
        if group not in self.done:
            maker = self.makers.get(group)
            try:
                if maker is None:
                    raise IncompatibleInput(_missing_input(group))
                value = maker()
                if isinstance(value[2], dict):
                    value[2].setdefault('config', {})
                self.done[group] = ('ok', value)
            except MetricUnavailable as error:
                self.done[group] = ('error', error)
        status, value = self.done[group]
        if status == 'error':
            raise value
        return value

    def check(self, metric):
        """Совместимость входа и метрики, наличие train — до проверки зависимостей и тяжёлых расчётов."""
        group = metric.group
        if group in self.checks:
            self.checks[group](metric)
            return
        predictions, _, context = self.get(group)
        _check_ready(metric, predictions, context)

    def configs(self):
        return {g: v[2]['config'] for g, (status, v) in self.done.items()
                if status == 'ok' and isinstance(v[2], dict) and v[2].get('config')}


def _check_ready(m, predictions, context):
    if getattr(m, 'needs', 'any') == 'curves' and isinstance(predictions, SurvivalPredictions):
        predictions.require_curves(m.name)
    if m.requires_train and context.get('train') is None:
        raise MissingTrain(f'{m.name!r} needs the training data (train=) to estimate the censoring '
                           'distribution; test outcomes are not used for it')


def _missing_input(group):
    if group == 'likelihood':
        return ('requires a fitted probabilistic model.\nSurvival predictions alone are insufficient.\n'
                'Use evaluate(model, test, metrics="nll").')
    hints = dict(survival='pass a model or survival= predictions', petri='pass a model or petri=(net, im, fm)',
                 stochastic='pass a ProcessModel or stochastic= (a Petri net has no probabilities)',
                 log='pass a model (to generate) or log= a second EventLog',
                 next_event='pass a step model (StepModel/ProcessModel)',
                 structure='pass truth= (the reference model or Network)',
                 recovery='pass truth= (the generating model)', custom='pass a model')
    return f'no input for the {group!r} group: {hints.get(group, "")}'


def _run(selected, inputs, label):
    """Порядок проверок для каждой метрики: 1) совместимость входа (без тяжёлых расчётов) и train,
    2) дополнительные зависимости, 3) построение входа группы (один раз), 4) расчёт."""
    rows, skipped, computed = [], [], []
    for item in selected:
        m = item.metric.clone()              # своё состояние на каждый вызов (модель × фолд)
        try:
            inputs.check(m)
            m.check_dependencies()
            predictions, test, context = inputs.get(m.group)
            _check_ready(m, predictions, context)
            if m.requires_times and (context.get('times') is None or not len(context['times'])):
                raise UndefinedMetric(f'{m.name!r}: no evaluation horizons (pass horizons=)')
            values = m.values(predictions, test, **context)
        except UndefinedMetric as error:
            rows.append(dict(level=m.group, model=label, metric=m.name, value=np.nan))
            skipped.append(dict(metric=m.name, level=m.group, reason=error.reason, message=_text(error),
                                status='nan'))
            continue
        except MetricUnavailable as error:
            if item.explicit:
                if not str(error).startswith(repr(m.name)):
                    raise type(error)(f'{m.name!r}: {error}') from None
                raise
            record = dict(metric=m.name, level=m.group, reason=error.reason, message=_text(error), status='skipped')
            if item.from_all and error.reason == 'input':
                record['status'] = 'not_applicable'   # "all": у группы нет своего входа (например truth=), без предупреждения
            skipped.append(record)
            continue
        rows.extend(dict(level=m.group, model=label, metric=k, value=v) for k, v in values.items())
        computed.extend(values)
    table = pd.DataFrame(rows, columns=COLUMNS)
    table.attrs['skipped'] = skipped          # список словарей: таблица в attrs ломает pandas.concat
    table.attrs['evaluation_config'] = [_jsonable(dict(model=label, metrics=computed, groups=inputs.configs(),
                                                       versions=_versions()))]
    return table
