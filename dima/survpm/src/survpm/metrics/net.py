"""Метрики сети: насколько сеть состояний модели описывает порядок событий теста (PM4Py, Ebi).

Сеть — :meth:`ProcessModel.to_pm4py` (без места CENS) или готовая тройка ``(net, im, fm)``
(например Inductive Miner). Цензурированная трасса — префикс: token replay без финальной
маркировки, оставшиеся фишки не штрафуются.

* ``fitness_token``, ``precision_token``, ``generalization``, ``simplicity`` — PM4Py;
* ``entropic_relevance`` (бит на трассу, меньше — лучше) и ``uemsc`` (1 − TV по трассам, больше —
  лучше) — Ebi по стохастическому автомату модели (:meth:`ProcessModel.to_sdfa` с остановкой
  в состоянии с наблюдаемой долей цензуры); для готовой тройки не считаются.
"""
import numpy as np

from ..adapters import to_pm4py_log
from .common import MetricGroup, prepared

PETRI = ('fitness_token', 'precision_token', 'generalization', 'simplicity')
STOCHASTIC = ('entropic_relevance', 'uemsc')


def _replay_sums(log, net, im, fm):
    """Суммы ``missing, consumed, remaining, produced`` token replay по журналу PM4Py."""
    import pm4py
    from pm4py.algo.conformance.tokenreplay import algorithm as token_replay
    if not len(log):
        return np.zeros(4)
    replay = token_replay.apply(pm4py.convert_to_event_log(log), net, im, fm)
    return np.array([[r["missing_tokens"], r["consumed_tokens"], r["remaining_tokens"], r["produced_tokens"]]
                     for r in replay], dtype=float).sum(axis=0)


def prefix_fitness(complete, censored, net, im, fm):
    """Token-based fitness, где цензурированная трасса — префикс (журналы в колонках PM4Py)."""
    from pm4py.objects.petri_net.obj import Marking
    missing, consumed, remaining, produced = _replay_sums(complete, net, im, fm)
    if len(censored):
        m, c, _, p = _replay_sums(censored, net, im, Marking())
        missing, consumed, produced = missing + m, consumed + c, produced + p
    return .5 * (1 - missing / consumed) + .5 * (1 - remaining / produced)


def ebi_number(result):
    """Ebi отдаёт точное выражение строкой (``"... Approximately 0.93"``) или список."""
    if isinstance(result, list):
        return float(result[0])
    return float(str(result).split("Approximately")[-1])


class NetMetrics(MetricGroup):
    """Метрики сети Петри модели на тестовом журнале."""
    level = 'net'
    names = PETRI + STOCHASTIC

    def compute(self, model, test, **context):
        import pm4py
        is_net = isinstance(model, tuple)
        log = test if is_net else prepared(model, test)
        if is_net and log.rules is None:
            raise ValueError('Для готовой сети передайте журнал после prepare(rules)')
        net, im, fm = model if is_net else model.to_pm4py(censoring=False)
        frame = to_pm4py_log(log.events)
        complete = set(log.observation.loc[log.observation.event == 1, 'case_id'])
        is_complete = frame['case:concept:name'].isin(complete)
        out = {}
        for name in self.metrics:
            if name == 'fitness_token':
                out[name] = prefix_fitness(frame.loc[is_complete], frame.loc[~is_complete], net, im, fm)
            elif name == 'precision_token':
                out[name] = pm4py.precision_token_based_replay(frame, net, im, fm)
            elif name == 'generalization':
                out[name] = pm4py.generalization_tbr(frame, net, im, fm)
            elif name == 'simplicity':
                out[name] = pm4py.simplicity_petri_net(net, im, fm)
        wanted = [n for n in STOCHASTIC if n in self.metrics]
        if wanted and not is_net:
            import ebi
            event_log = pm4py.convert_to_event_log(frame)
            if 'entropic_relevance' in wanted:
                out['entropic_relevance'] = self._entropic_relevance(ebi, event_log, model)
            if 'uemsc' in wanted:
                out['uemsc'] = ebi_number(ebi.conformance_unit_earth_movers(event_log, model.to_sdfa(censoring=True)))
        return out

    @staticmethod
    def _entropic_relevance(ebi, event_log, model):
        """При «cannot compute ER» (большие знаменатели у Ebi) вероятности округляются грубее."""
        for digits in (3, 2):
            try:
                return ebi_number(ebi.conformance_entropic_relevance(event_log, model.to_sdfa(True, digits)))
            except Exception as error:
                if "cannot compute ER" not in str(error):
                    raise
        return np.nan


def inductive_net(train):
    """Inductive Miner (PM4Py) по журналу ``train`` после ``prepare``: тройка ``(net, im, fm)``."""
    import pm4py
    return pm4py.discover_petri_net_inductive(to_pm4py_log(train.events))
