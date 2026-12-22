"""Подготовка входов оценки, общая для всех путей (``evaluate_survival``, ``SurvivalEvaluator``,
``evaluate``/``ModelEvaluator``, ``EdgeModel.evaluate``, задачи прогноза): проверка сеток и
параметров времени, сопоставление прогнозов и риска с объектами, контекст и конфигурация группы
``survival``, прогноз модели, журналы для сравнения.

Всё, что касается ``risk``, ``horizons``, ``risk_horizon``, ``rmst_horizon``, ``km_horizon``,
проверяется здесь в одном месте, поэтому правила одинаковы во всех интерфейсах."""
from __future__ import annotations

import inspect
import warnings

import numpy as np
import pandas as pd

from .common import prepared
from .core import IncompatibleInput, UndefinedMetric
from .data import Outcomes, SurvivalPredictions, check_grid
from .data import _ids as check_ids


def _grid(values, what='horizons'):
    return None if values is None else check_grid(values, what)


def _horizons(test, train):
    """Горизонты по умолчанию (как раньше в IBS): квантили 10–80 % времён событий теста с T < max T
    train, строго внутри наблюдаемого диапазона. Зависят только от исходов, не от прогноза:
    у всех сравниваемых моделей — одни и те же."""
    T, d = test.durations, test.events
    keep = T < train.durations.max() if train is not None else np.ones(len(T), bool)
    events = T[keep & d]
    if not len(events):
        return np.array([])
    times = np.unique(np.quantile(events, np.linspace(.1, .8, 15)))
    return times[(times > T[keep].min()) & (times < T[keep].max())]


def _censoring(train):
    if train is None:
        return None
    from .time import censoring_survival
    return censoring_survival(train.durations, train.events)


def _survival_config(outcomes, train, horizons, preds, context, source):
    """Конфигурация группы survival (что фактически использовано)."""
    config = dict(source=source, n_objects=len(outcomes), n_events=int(outcomes.events.sum()),
                  n_censored=int((~outcomes.events).sum()), excluded_objects=0,
                  horizons=None if horizons is None else [float(h) for h in horizons],
                  train_objects=None if train is None else len(train),
                  censoring=None if train is None else
                  'reverse Kaplan-Meier on train (censoring after events at tied times); weights '
                  '1/G(T-) for events, 1/G(t) for still at risk',
                  risk_horizon=context.get('risk_horizon'), rmst_horizon=context.get('rmst_horizon'),
                  km_horizon=context.get('km_horizon'))
    if preds is not None and preds.has_curves:
        config['prediction_grid'] = dict(start=float(preds.times[0]), end=float(preds.times[-1]),
                                         points=int(len(preds.times)),
                                         interpolation='linear inside the grid, S(0) = 1, no extrapolation')
    if preds is not None and preds.risk is not None:
        config['risk_scores'] = 'given'
    return config


def _survival_context(train, horizons, risk_horizon=None, rmst_horizon=None, km_horizon=None):
    return dict(train=train, times=horizons, horizons=horizons, censoring=_censoring(train), cache={},
                risk_horizon=risk_horizon, rmst_horizon=rmst_horizon, km_horizon=km_horizon)


def _check_horizons_in_grid(horizons, preds, explicit, context=None):
    """Явно заданные горизонты и границы риска/окна должны лежать внутри сетки прогноза."""
    if preds is None or not preds.has_curves:
        return
    end = preds.times[-1] + 1e-9
    if explicit and horizons is not None and len(horizons) and horizons[-1] > end:
        raise ValueError(f'horizons {horizons[horizons > end][:3].tolist()} lie beyond the '
                         f'prediction grid (ends at {preds.times[-1]:g}): predictions are not extrapolated')
    for key in ('risk_horizon', 'rmst_horizon', 'km_horizon'):
        value = (context or {}).get(key)
        if value is not None and not 0 < value <= end:
            raise ValueError(f'{key}={value:g} must lie in (0, {preds.times[-1]:g}] (the prediction grid): '
                             'predictions are not extrapolated')


def _model_survival(model, log, outcomes, forecaster, horizons, n_grid, seed):
    """Прогноз модели от старта каждой трассы на сетке 0…max T (и на горизонтах оценки)."""
    from .survival import predicted_survival
    T = outcomes.durations
    if not len(T) or T.max() <= 0:
        raise UndefinedMetric('all observed durations are zero: no time grid')
    grid = np.linspace(0., T.max(), n_grid)
    if horizons is not None:
        grid = np.unique(np.r_[grid, horizons[horizons >= 0]])
    if forecaster is None and not hasattr(model, 'forecaster'):
        from ..forecasting import SimulationForecaster
        forecaster = SimulationForecaster(model, n_paths=200, seed=seed)
    S = predicted_survival(model, log, grid, forecaster)
    return SurvivalPredictions(S, grid, outcomes.case_ids)


def _log_input(value, reference, model=None):
    """Журнал для сравнения: EventLog (после prepare) или таблица ``case_id, activity, timestamp``."""
    from ..eventlog import EventLog
    if isinstance(value, pd.DataFrame):
        need = ['case_id', 'activity', 'timestamp']
        if not set(need) <= set(value.columns):
            raise ValueError(f'A log table needs columns {need}; other formats: EventLog.from_frame')
        value = EventLog.from_frame(value[need], {c: c for c in need}, static=[], dynamic=[])
    if not isinstance(value, EventLog):
        raise IncompatibleInput(f'Expected an EventLog, got {type(value).__name__}')
    if model is not None and hasattr(model, '_prepared'):
        return prepared(model, value)
    if value.rules is None:
        rules = getattr(reference, 'rules', None)
        if rules is None:
            raise ValueError('Pass logs after prepare(rules)')
        value = value.prepare(rules)
    return value


class _BoundSDFA:
    def __init__(self, model, train):
        self.model, self.train = model, train

    def to_sdfa(self, censoring=True, digits=3):
        return self.model.to_sdfa(censoring, digits, train=self.train)


def _bound_sdfa(model, train):
    if callable(getattr(model, 'to_sdfa', None)) and 'train' in inspect.signature(model.to_sdfa).parameters:
        return _BoundSDFA(model, train)
    return model


# --- одна подготовка входа группы survival для всех интерфейсов --------------------------------------

def _float(value):
    return None if value is None else float(value)


def risk_options(risk_horizon=None, rmst_horizon=None):
    """Проверенный способ риска для C-index по кривым: ``1 − S(risk_horizon)`` или ``−RMST(rmst_horizon)``."""
    if risk_horizon is not None and rmst_horizon is not None:
        raise ValueError('Give either risk_horizon (risk 1 - S(h)) or rmst_horizon (risk -RMST), not both')
    return _float(risk_horizon), _float(rmst_horizon)


def check_given_risk(risk_horizon, rmst_horizon, auto_rmst=False):
    """Заданный риск и явный способ риска по кривым вместе: одно из двух не использовалось бы.
    Общий τ, выбранный сравнением (``auto_rmst``), к модели с заданным риском просто не применяется."""
    if risk_horizon is not None:
        raise ValueError('risk scores are given: risk_horizon (risk 1 - S(h)) would ignore them; pass one of them')
    if rmst_horizon is not None and not auto_rmst:
        raise ValueError('risk scores are given: rmst_horizon (risk -RMST) would ignore them; pass one of them')


def align_predictions(value, outcomes, times=None, case_ids=None, risk=None):
    """Прогноз (кривые и/или риск) в порядке объектов ``outcomes``. Одно правило для всех входов:

    * таблица ``case_id, horizon, survival`` и :class:`SurvivalPredictions` несут свои ``case_id``;
    * массив S или риск — по ``case_ids`` (обязательны, если у исходов есть идентификаторы);
    * риск ``pandas.Series`` — по индексу (``case_id``), порядок строк не важен; риск-массив вместе с
      таблицей или :class:`SurvivalPredictions` — по ``case_ids`` (они относятся к риску);
    * лишние, недостающие и повторяющиеся объекты — ошибка (:meth:`SurvivalPredictions.aligned`)."""
    if isinstance(value, (pd.DataFrame, SurvivalPredictions)) and risk is not None and case_ids is not None:
        # у таблицы и SurvivalPredictions свои case_id: case_ids= относятся к массиву риска
        if isinstance(risk, pd.Series):
            raise ValueError('risk= is a Series indexed by case_id: do not pass case_ids')
        risk, case_ids = pd.Series(np.asarray(risk, float), index=check_ids(case_ids, 'risk')), None
    if not isinstance(value, (pd.DataFrame, SurvivalPredictions)):
        if value is None and isinstance(risk, pd.Series):
            if case_ids is not None:
                raise ValueError('risk= is a Series indexed by case_id: do not pass case_ids')
        elif case_ids is None and outcomes.case_ids is not None:
            raise ValueError('case_ids are required to match prediction rows with the test objects (or pass '
                             'risk= as a pandas Series indexed by case_id)')
        if case_ids is not None and outcomes.case_ids is None:
            raise ValueError('case_ids given, but the outcomes have no ids: pass test= an EventLog or '
                             'Outcomes with case_ids')
    return SurvivalPredictions.coerce(value, times, case_ids, risk).aligned(outcomes)


def with_risk(preds, given):
    """Кривые ``preds`` (или ничего) плюс заданный риск ``given`` (уже выровненный)."""
    if given is None:
        return preds
    if preds is None:
        return given
    return SurvivalPredictions(preds.S, preds.times, preds.case_ids, given.risk)


def survival_input(preds, outcomes, train, *, horizons=None, explicit=None, risk_horizon=None, rmst_horizon=None,
                   km_horizon=None, auto_rmst=False, source='given predictions'):
    """``(predictions, outcomes, context)`` группы survival — одинаково для всех Evaluator.

    ``horizons`` — горизонты оценки (``None`` — по умолчанию из исходов теста и train);
    ``explicit`` — заданы ли они пользователем (только явные проверяются на выход за сетку прогноза);
    ``auto_rmst`` — ``rmst_horizon`` выбран сравнением, а не пользователем: модели с заданным риском
    его не используют. Проверки риска, сетки и параметров времени — здесь, в одном месте."""
    risk_horizon, rmst_horizon = risk_options(risk_horizon, rmst_horizon)
    explicit = horizons is not None if explicit is None else explicit
    has_risk = preds is not None and preds.risk is not None
    if has_risk:
        check_given_risk(risk_horizon, rmst_horizon, auto_rmst)
        if auto_rmst:
            rmst_horizon = None
    h = horizons if horizons is not None else _horizons(outcomes, train)
    context = _survival_context(train, h, risk_horizon, rmst_horizon, _float(km_horizon))
    _check_horizons_in_grid(h, preds, explicit, context)
    context['config'] = _survival_config(outcomes, train, h, preds, context, source)
    return preds, outcomes, context
