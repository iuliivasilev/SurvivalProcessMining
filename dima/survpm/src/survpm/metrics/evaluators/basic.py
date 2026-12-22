"""Evaluator готовых входов одной группы: сеть Петри, журналы, NLL, следующее событие, структура сети,
восстановление истины. Вход каждого — дешёвый, общий цикл и формат результата — в базовом классе."""
from __future__ import annotations

from ..core import IncompatibleInput
from ..data import PetriNet, StochasticModel
from ..inputs import _bound_sdfa, _log_input
from ..run import _missing_input
from .base import Evaluator


class PetriEvaluator(Evaluator):
    """Оценка сети Петри PM4Py ``(net, im, fm)`` на журнале (группа ``petri``); стохастические
    метрики (``stochastic``) — только для входа с вероятностями (ProcessModel, :class:`StochasticModel`)."""
    groups = ('petri', 'stochastic')
    default_metrics = ['petri']

    def inputs(self, net, test=None, train=None, **kwargs):
        model = net if hasattr(net, '_prepared') else None
        log = _log_input(test, None, model)
        context = dict(cache={})

        def petri():
            if hasattr(net, 'to_pm4py'):
                return PetriNet.coerce(net.to_pm4py(censoring=False, train=train)), log, context
            return PetriNet.coerce(net), log, context

        def stochastic():
            return StochasticModel.coerce(_bound_sdfa(net, train)), log, context
        # Дешёвые проверки входа: сеть Петри и автомат строятся только после проверки зависимостей
        # (PM4Py, Ebi) в общем цикле.
        def check_petri(metric):
            if model is not None:
                from .model import _check_single_bounds
                _check_single_bounds(model)

        def check_stochastic(metric):
            StochasticModel.coerce(net)          # сеть без вероятностей — IncompatibleInput, без PM4Py
            check_petri(metric)
        return dict(petri=petri, stochastic=stochastic, _checks=dict(petri=check_petri, stochastic=check_stochastic))


class LogEvaluator(Evaluator):
    """Сравнение журнала-кандидата (синтетика, чужой генератор, другая выборка) с эталоном.

    Направление: ``evaluate(candidate, reference)``. Симметричны ``emd``, ``cfld``, ``ngram_3``,
    ``cycle_time_emd``, ``absolute_event_emd``; ``edge_ks`` взвешивает рёбра числом переходов
    эталона; ``temporal_deviation_share`` — доля трасс эталона вне temporal profile кандидата."""
    groups = ('log',)

    def inputs(self, candidate, reference=None, **kwargs):
        ref = _log_input(reference, None)
        cand = _log_input(candidate, ref)
        return {'log': lambda: (cand, ref, dict(cache={}))}


class LikelihoodEvaluator(Evaluator):
    """NLL вероятностной модели (любой объект с ``nll(log)`` → ``unseen_share, nll_per_interval, nll_per_trace``)."""
    groups = ('likelihood',)

    def inputs(self, model, test=None, **kwargs):
        def make():
            if not callable(getattr(model, 'nll', None)):
                raise IncompatibleInput(_missing_input('likelihood'))
            return model, test, dict(cache={})
        return {'likelihood': make}


class NextEventEvaluator(Evaluator):
    """Метрики следующего события по таблице :meth:`NextEventTask.table` (тип и время)."""
    groups = ('next_event',)

    def inputs(self, table, test=None, **kwargs):
        return {'next_event': lambda: (table, table, dict(cache={}))}


class StructureEvaluator(Evaluator):
    """Сравнение рёбер оценённой сети с эталоном: ``evaluate(estimated, reference, state_mapping=)``."""
    groups = ('structure',)

    def inputs(self, estimated, reference=None, state_mapping=None, **kwargs):
        est, ref = getattr(estimated, 'network', estimated), getattr(reference, 'network', reference)
        return {'structure': lambda: (est, ref, dict(cache={}, state_mapping=state_mapping))}


class RecoveryEvaluator(Evaluator):
    """Восстановление истины на синтетике: ``evaluate(fitted, truth, log=, **options)`` (см. :func:`recovery`)."""
    groups = ('recovery',)

    def inputs(self, fitted, truth=None, log=None, **options):
        def make():
            if truth is None or log is None:
                raise IncompatibleInput(_missing_input('recovery'))
            return fitted, truth, dict(cache={}, log=log, recovery_options=options)
        return {'recovery': make}
