"""Оценка модели survpm и/или готовых результатов по всем группам одной таблицей."""
from __future__ import annotations

import pandas as pd

from ..common import prepared
from ..core import GROUPS, IncompatibleInput, MissingTrain, resolve
from ..data import Outcomes, PetriNet, StochasticModel, SurvivalPredictions
from .. import inputs as _in
from ..run import _missing_input
from .base import Evaluator


class ModelEvaluator(Evaluator):
    """Модель survpm (или любая модель шага) и/или готовые результаты по группам одной таблицей.

    Входы по группам: ``survival`` — ``survival=`` (кривые) и/или ``risk=`` (скалярный риск), иначе
    прогноз ``forecaster`` (по умолчанию ``model.forecaster()``) от старта каждой трассы на
    сетке ``n_grid`` точек до max T (и на ``horizons``); ``likelihood`` — ``model.nll``; ``petri`` —
    ``petri=`` или ``model.to_pm4py``; ``stochastic`` — ``stochastic=`` или ``model.to_sdfa``; ``log`` —
    ``log=``/``synthetic=`` или генерация моделью «как тест» (``seed``); ``next_event`` —
    :class:`NextEventTask` по модели; ``structure`` и ``recovery`` — при ``truth=``.

    Приоритеты в группе survival: кривые — из ``survival=``, иначе из модели; скалярный риск для
    C-index — из ``risk=``, иначе из кривых (−RMST до ``rmst_horizon`` или ``1 − S(risk_horizon)``).
    Если нужен только риск (C-index) и ``risk=`` дан, модель не прогнозирует. ``risk=`` — массив
    вместе с ``case_ids=`` или ``pandas.Series`` с индексом ``case_id``. Аргумент, который в этой
    комбинации ничего не меняет, — ошибка (например ``forecaster=`` при ``survival=``).
    """
    groups = tuple(GROUPS)

    def __init__(self, metrics='all', horizons=None, train=None, label='model', n_grid=400, seed=0,
                 forecaster=None, *, risk_horizon=None, rmst_horizon=None, km_horizon=None):
        super().__init__(metrics, label)
        self.risk_horizon, self.rmst_horizon = _in.risk_options(risk_horizon, rmst_horizon)
        self.horizons = _in._grid(horizons)
        self.km_horizon = _in._float(km_horizon)
        self.train, self.n_grid, self.seed, self.forecaster = train, int(n_grid), seed, forecaster

    def selected(self, metrics=None):
        return resolve(self.metrics if metrics is None else metrics, self.groups, 'custom')

    def inputs(self, model, test=None, *, train=None, survival=None, petri=None, stochastic=None, log=None,
               synthetic=None, truth=None, forecaster=None, horizons=None, case_ids=None, risk=None, seed=None,
               state_mapping=None, recovery_options=None):
        from ...eventlog import EventLog
        if test is None:
            raise ValueError('test= (the evaluation log) is required')
        if log is not None and synthetic is not None:
            raise ValueError('Pass either log= or synthetic= (the same input)')
        horizons = _in._grid(horizons)
        log = log if log is not None else synthetic
        train = train if train is not None else self.train
        forecaster = forecaster if forecaster is not None else self.forecaster
        seed = self.seed if seed is None else seed
        chosen = horizons if horizons is not None else self.horizons
        # аргументы, которые в этой комбинации молча ничего бы не значили
        if case_ids is not None and risk is None:
            raise ValueError('case_ids= refer to risk= scores (survival= tables and SurvivalPredictions carry '
                             'their own case_id)')
        if survival is not None and forecaster is not None:
            raise ValueError('survival= predictions are given: forecaster= would not be used; pass one of them')
        if risk is not None:
            _in.check_given_risk(self.risk_horizon, self.rmst_horizon)
        if state_mapping is not None and truth is None:
            raise ValueError('state_mapping= is used only with truth= (structure metrics)')
        if recovery_options is not None and truth is None:
            raise ValueError('recovery_options= are used only with truth= (recovery metrics)')
        own_rules = model is not None and hasattr(model, '_prepared')
        train_log = train if isinstance(train, EventLog) else None
        selection = getattr(self, '_selection', None) or []
        need_curves = any(getattr(x.metric, 'needs', 'any') == 'curves'
                          for x in selection if x.metric.group == 'survival')
        cache = {}

        def test_log():
            if 'test' not in cache:
                if own_rules:
                    cache['test'] = prepared(model, test)
                else:
                    if test.rules is None:
                        raise ValueError('Pass a log after prepare(rules)')
                    cache['test'] = test
            return cache['test']

        def train_outcomes():
            if 'train' not in cache:
                source = train if train is not None else getattr(model, 'train_log', None)
                if source is None:
                    cache['train'] = None
                elif isinstance(source, EventLog):
                    cache['train'] = Outcomes.from_log(prepared(model, source) if own_rules else source)
                else:
                    cache['train'] = Outcomes.coerce(source, 'train')
            return cache['train']

        def check_survival(metric):
            if survival is None and risk is None and model is None and forecaster is None:
                raise IncompatibleInput(_missing_input('survival'))
            curves = getattr(metric, 'needs', 'any') == 'curves'
            if curves and survival is None and model is None and forecaster is None:
                raise IncompatibleInput(f'{metric.name!r} needs survival curves S(t); only risk scores were given')
            if metric.requires_train and train_outcomes() is None:
                raise MissingTrain(f'{metric.name!r} needs the training data (train=) to estimate the censoring '
                                   'distribution; test outcomes are not used for it')

        def survival_input():
            outcomes = Outcomes.from_log(test_log())
            tr = train_outcomes()
            given = _in.align_predictions(None, outcomes, case_ids=case_ids, risk=risk) if risk is not None else None
            if survival is not None:
                if not isinstance(survival, (pd.DataFrame, SurvivalPredictions)):
                    raise ValueError('survival= takes a table case_id/horizon/survival or SurvivalPredictions '
                                     '(arrays: SurvivalPredictions(S, times, case_ids))')
                preds = _in.align_predictions(survival, outcomes)
                source = 'survival= predictions'
            elif given is not None and (not need_curves or (model is None and forecaster is None)):
                # только риск: метрики, которым нужны кривые, пропускаются по своей проверке
                preds, source = None, 'risk= scores'
            else:
                if model is None and forecaster is None:
                    raise IncompatibleInput(_missing_input('survival'))
                preds = _in._model_survival(model, test_log(), outcomes, forecaster, chosen, self.n_grid, seed)
                source = f'forecast of {type(forecaster).__name__ if forecaster is not None else "the model"}'
            if given is not None and preds is not None:
                source += ' + risk= scores'
            made = _in.survival_input(_in.with_risk(preds, given), outcomes, tr, horizons=chosen,
                                      risk_horizon=self.risk_horizon, rmst_horizon=self.rmst_horizon,
                                      km_horizon=self.km_horizon, source=source)
            context = made[2]
            context['config']['seed'] = seed
            return made

        def check_likelihood(metric):
            if model is None or not callable(getattr(model, 'nll', None)):
                raise IncompatibleInput(_missing_input('likelihood'))

        def likelihood_input():
            check_likelihood(None)
            return model, test, dict(cache={})

        shared = dict(cache={})

        def check_petri(metric):
            # без построения сети: PM4Py проверяется раньше (check_dependencies), чем вызывается to_pm4py
            if petri is None and (model is None or not hasattr(model, 'to_pm4py')):
                raise IncompatibleInput(_missing_input('petri'))
            if petri is None:
                _check_single_bounds(model)

        def check_stochastic(metric):
            if stochastic is None and (model is None or not hasattr(model, 'to_sdfa')):
                if petri is not None:
                    raise IncompatibleInput('a Petri net (net, im, fm) has no transition probabilities: '
                                            'stochastic metrics need stochastic= or a ProcessModel')
                raise IncompatibleInput(_missing_input('stochastic'))
            if stochastic is None:
                _check_single_bounds(model)

        def petri_input():
            if petri is not None:
                return PetriNet.coerce(petri), test_log(), shared
            if model is None or not hasattr(model, 'to_pm4py'):
                raise IncompatibleInput(_missing_input('petri'))
            return PetriNet.coerce(model.to_pm4py(censoring=False, train=train_log)), test_log(), shared

        def stochastic_input():
            if stochastic is not None:
                return StochasticModel.coerce(stochastic), test_log(), shared
            check_stochastic(None)
            return StochasticModel(_in._bound_sdfa(model, train_log)), test_log(), shared

        def check_log(metric):
            if log is None and (model is None or not hasattr(model, 'predict')):
                raise IncompatibleInput(_missing_input('log'))

        def log_input():
            from ..logs import simulate_like
            check_log(None)
            reference = test_log()
            if log is not None:
                if hasattr(log, 'generate') and hasattr(log, 'step'):           # генератор
                    return simulate_like(log, reference, seed), reference, dict(cache={}, config=dict(seed=seed))
                return _in._log_input(log, reference, model), reference, dict(cache={})
            return simulate_like(model, test, seed), reference, dict(cache={}, config=dict(seed=seed))

        def check_next_event(metric):
            if model is None or not hasattr(model, 'predict'):
                raise IncompatibleInput(_missing_input('next_event'))

        def next_event_input():
            check_next_event(None)
            from ...tasks import NextEventTask
            table = NextEventTask(times=[1.]).table(model, test_log())
            return table, table, dict(cache={})

        def structure_input():
            if truth is None or model is None:
                raise IncompatibleInput(_missing_input('structure'))
            return (getattr(model, 'network', model), getattr(truth, 'network', truth),
                    dict(cache={}, state_mapping=state_mapping))

        def recovery_input():
            if truth is None or model is None or not hasattr(truth, 'predict'):
                raise IncompatibleInput(_missing_input('recovery'))
            return model, truth, dict(cache={}, log=test_log(), recovery_options=recovery_options)

        def custom_input():
            if model is None:
                raise IncompatibleInput(_missing_input('custom'))
            return model, test, {}

        return dict(survival=survival_input, likelihood=likelihood_input, petri=petri_input,
                    stochastic=stochastic_input, log=log_input, next_event=next_event_input,
                    structure=structure_input, recovery=recovery_input, custom=custom_input,
                    _checks=dict(survival=check_survival, likelihood=check_likelihood, log=check_log,
                                 next_event=check_next_event, petri=check_petri, stochastic=check_stochastic))


def _check_single_bounds(model):
    """Сеть Петри и автомат модели строятся только при одном старте и одном терминале."""
    network = getattr(model, 'network', None)
    if network is not None and (len(network.starts) != 1 or len(network.terminals) != 1):
        raise IncompatibleInput(f'the Petri net and the stochastic automaton of a model need a single start and '
                                f'a single terminal (the model has starts={list(network.starts)}, '
                                f'terminals={list(network.terminals)}); pass petri=/stochastic= explicitly')
