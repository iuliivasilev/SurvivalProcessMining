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
    """Число из ответа Ebi: строка ``"... Approximately 0.93"``, точная дробь ``"a/b"`` или список (версии Ebi
    отличаются)."""
    if isinstance(result, (list, tuple)):
        result = result[0]
    if isinstance(result, (int, float)):
        return float(result)
    text = str(result).split("Approximately")[-1].strip()
    if "/" in text:
        from fractions import Fraction
        return float(Fraction(text))
    return float(text)


def inductive_net(train):
    """Inductive Miner (PM4Py) по журналу ``train`` после ``prepare``: тройка ``(net, im, fm)``."""
    import pm4py
    return pm4py.discover_petri_net_inductive(to_pm4py_log(train.events))
