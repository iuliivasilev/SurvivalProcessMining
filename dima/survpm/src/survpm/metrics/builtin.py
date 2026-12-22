"""Встроенные метрики: тонкие обёртки над функциями ``metrics.time``, ``metrics.survival``,
``metrics.net``, ``metrics.logs``, ``metrics.recovery``. Математика живёт там в одном экземпляре;
здесь — только свойства метрик (:class:`~survpm.metrics.core.MetricSpec`) и общий кэш вызова.

Кэш (``context["cache"]``) создаётся заново на каждый вызов оценки: например, ``model.nll(test)``
считается один раз для трёх метрик NLL, разметка журнала для PM4Py — один раз для всех метрик сети.
"""
from contextlib import contextmanager
import warnings
import numpy as np
import pandas as pd

from . import time as tm
from .core import (REGISTRY, LikelihoodMetric, LogMetric, MissingTrain, NextEventMetric, PetriMetric,
                   RecoveryMetric, StochasticMetric, StructureMetric, SurvivalMetric, UndefinedMetric)


def _cached(context, key, compute):
    cache = context.get('cache')
    if cache is None:
        return compute()
    if key not in cache:
        cache[key] = compute()
    return cache[key]


# --- survival ---------------------------------------------------------------------------------

def _note(context, key, value):
    """Запись фактических параметров расчёта в конфигурацию оценки (``table.attrs["evaluation_config"]``)."""
    config = context.get('config')
    if config is not None:
        config[key] = value


def _risk(metric, predictions, context):
    """Скалярный риск для C-index и способ его получения (общий для всех моделей сравнения)."""
    horizon = metric.params.get('horizon', context.get('risk_horizon'))
    tau = context.get('rmst_horizon') if horizon is None else None
    if horizon is None and tau is None and getattr(predictions, 'risk', None) is not None:
        method = 'given risk scores'
    elif horizon is not None:
        method = f'1 - S({float(horizon):g})'
    else:
        tau = float(predictions.times[-1]) if tau is None else float(tau)
        method = f'-RMST({tau:g})'
    _note(context, f'{metric.name}_risk', method)
    return predictions.risk_scores(horizon, tau if horizon is None and method != 'given risk scores' else None)


def _follow_up(test, train, times, name, context=None):
    """Горизонты внутри наблюдения train (t < max T train: дальше G цензуры неизвестна) и времена теста
    для scikit-survival: T ≥ max T train заменяются точкой между последним горизонтом и max T train.

    Все объекты теста остаются в оценке. Веса IPCW нужны только в min(T, t) ≤ t, а объект с T
    дальше всех горизонтов на каждом горизонте — «ещё без события», поэтому замена T на любую
    точку за последним горизонтом ответ не меняет (scikit-survival иначе отказывается считать)."""
    upper = float(train.durations.max())
    times = np.asarray(times, float)
    inside = times[times < upper]
    if not len(inside):
        raise UndefinedMetric(f'{name}: no evaluation horizon before the last train time {upper:g}')
    if len(inside) < len(times):
        warnings.warn(f'{name}: horizons {times[times >= upper].tolist()} are beyond the train follow-up '
                      f'(max T = {upper:g}); they are left out', UserWarning, stacklevel=3)
    if context is not None:
        _note(context, f'{name}_horizons', inside.tolist())
        if len(inside) < len(times):
            _note(context, f'{name}_dropped_horizons', dict(values=times[times >= upper].tolist(),
                                                           reason=f'beyond the last train time {upper:g}'))
    T = test.durations.astype(float).copy()
    T[T >= upper] = (inside[-1] + upper) / 2
    return inside, T


class IBS(SurvivalMetric):
    """Integrated Brier score с IPCW (G — Каплан–Майер цензуры train) на горизонтах ``times``.

    Учитываются все объекты теста; горизонты — только внутри наблюдения train (t < max T train),
    горизонты, где G = 0, исключаются с предупреждением. Прогноз события к t — 1 − S(t). Если все
    T теста меньше max T train и ни одно время события теста не совпадает со временем цензуры train,
    значение совпадает со scikit-survival (см. :func:`~survpm.metrics.time.brier`). При одном
    горизонте интеграла нет: значение — Brier score на этом горизонте (в конфигурации оценки
    ``ibs_mode = "brier at a single horizon"``)."""
    name = 'ibs'
    greater_is_better = False
    requires_train = True
    requires_times = True
    bounds = (0, None)
    builtin = True

    def compute(self, predictions, test, train=None, times=None, censoring=None, **context):
        if not test.events.any():
            raise UndefinedMetric('ibs: no observed events')
        times, _ = _follow_up(test, train, times, 'ibs', context)
        F = 1 - predictions.at(times)
        _note(context, 'ibs_mode', 'integral (trapezoid / range)' if len(times) > 1 else 'brier at a single horizon')
        return tm.integrated_brier(test.durations, test.events, F, times, censoring)


class CIndex(SurvivalMetric):
    """C-index Харрелла: доля согласованных пар (у кого событие раньше, у того риск выше).

    Риск — ``risk`` прогноза, если задан; иначе по кривым −RMST = −∫₀^τ S(t) dt (τ — ``rmst_horizon``
    оценки, по умолчанию конец сетки прогноза; при сравнении — общий для всех моделей); параметр
    ``horizon=h`` или ``risk_horizon`` оценки — риск 1 − S(h). Расчёт точный, O(n log n)."""
    name = 'c_index'
    greater_is_better = True
    bounds = (0, 1)
    needs = 'any'
    builtin = True

    def compute(self, predictions, test, **context):
        if not test.events.any():
            raise UndefinedMetric('c_index: no observed events, no comparable pairs')
        value = tm.harrell_c(test.durations, test.events, _risk(self, predictions, context))
        _note(context, 'c_index_algorithm', 'exact O(n log n), risk ties count 1/2 (tolerance 0)')
        if not np.isfinite(value):
            raise UndefinedMetric('c_index: no comparable pairs')
        return value


class TdAUC(SurvivalMetric):
    """Зависящий от времени AUC (cumulative/dynamic, scikit-survival), среднее по ``times``;
    риск на горизонте t — 1 − S(t). Горизонты — внутри наблюдения train; все объекты теста остаются."""
    name = 'td_auc'
    greater_is_better = True
    requires_train = True
    requires_times = True
    bounds = (0, 1)
    dependencies = ('sksurv',)
    builtin = True

    def compute(self, predictions, test, train=None, times=None, **context):
        if not test.events.any():
            raise UndefinedMetric('td_auc: no observed events')
        times, T = _follow_up(test, train, times, 'td_auc', context)
        F = 1 - predictions.at(times)
        try:
            _, mean = tm.td_auc(train.durations, train.events, T, test.events, F, times)
        except ValueError as error:
            raise UndefinedMetric(f'td_auc: {error}') from None
        if not np.isfinite(mean):
            raise UndefinedMetric('td_auc: no horizon inside the observed follow-up')
        return mean


class CIndexIPCW(SurvivalMetric):
    """C-index Уно с IPCW (scikit-survival) до последнего горизонта ``times``; риск — как у ``c_index``."""
    name = 'c_index_ipcw'
    greater_is_better = True
    requires_train = True
    requires_times = True
    bounds = (0, 1)
    dependencies = ('sksurv',)
    needs = 'any'
    builtin = True

    def compute(self, predictions, test, train=None, times=None, **context):
        if not test.events.any():
            raise UndefinedMetric('c_index_ipcw: no observed events')
        risk = _risk(self, predictions, context)
        times, T = _follow_up(test, train, times, 'c_index_ipcw', context)
        try:
            return tm.c_index_ipcw(train.durations, train.events, T, test.events, risk, tau=float(times[-1]))
        except ValueError as error:          # scikit-survival: время теста за пределами train и т. п.
            raise UndefinedMetric(f'c_index_ipcw: {error}') from None


def _km_window(predictions, test, context):
    """Окно сравнения с Каплан–Майером: [0, τ], τ = ``km_horizon`` оценки или min(max T теста, конец
    сетки прогноза). При сравнении нескольких прогнозов τ общий."""
    T = test.durations
    if not len(T) or T.max() <= 0:
        raise UndefinedMetric('km metrics: all observed durations are zero')
    tau = context.get('km_horizon')
    if tau is None:
        tau = min(float(T.max()), float(predictions.times[-1]))
    tau = float(tau)
    if tau > predictions.times[-1] + 1e-12:
        raise UndefinedMetric(f'km metrics: window end {tau:g} is beyond the prediction grid '
                              f'(ends at {predictions.times[-1]:g}): no extrapolation')
    if tau <= 0:
        raise UndefinedMetric('km metrics: empty comparison window')
    return tau


def _km_gap(predictions, test, context):
    """S̄_модели − S_KM теста на [0, τ] точно: точки излома — узлы сетки прогноза (S̄ между ними
    линейна) и моменты событий (скачки ступенчатой S_KM). Возвращает ``(sup, L1)``."""
    def compute():
        from .survival import kaplan_meier
        T, d = test.durations, test.events
        tau = _km_window(predictions, test, context)
        jumps = np.unique(T[d & (T <= tau)])
        grid = predictions.times[predictions.times < tau]
        points = np.unique(np.r_[0., grid, jumps, tau])
        # интерполяция линейна по S, поэтому среднее интерполированных = интерполяция средней кривой:
        # память O(n + точек), а не n × точек
        from .data import SurvivalPredictions
        mean = SurvivalPredictions(predictions.S.mean(axis=0, keepdims=True), predictions.times).at(points)[0]
        km = kaplan_meier(T, d, points)                         # S_KM(t), непрерывна справа
        km_left = np.r_[1., km[:-1]]                            # S_KM(t−) = значение на предыдущем отрезке
        sup = float(max(np.abs(mean - km).max(), np.abs(mean - km_left).max()))
        # на [a, b): S_KM = km(a) постоянна, S̄ линейна от mean(a) до mean(b)
        u, v = mean[:-1] - km[:-1], mean[1:] - km[:-1]
        width = np.diff(points)
        same = (u * v) >= 0
        l1 = np.where(same, width * (np.abs(u) + np.abs(v)) / 2,
                      width * (u ** 2 + v ** 2) / (2 * np.where(same, 1., np.abs(u) + np.abs(v))))
        _note(context, 'km_window', [0., tau])
        _note(context, 'km_points', int(len(points)))
        return sup, float(l1.sum())
    return _cached(context, 'km_gap', compute)


class KMSup(SurvivalMetric):
    """sup |S̄_модели(t) − S_KM теста(t)| на [0, τ] (S̄ — средняя кривая прогноза, линейная между
    узлами сетки; S_KM — ступенчатая, учитываются оба предела в скачках). τ — общий конец
    наблюдения и прогноза (``km_horizon``)."""
    name = 'km_sup'
    greater_is_better = False
    bounds = (0, 1)
    builtin = True

    def compute(self, predictions, test, **context):
        return _km_gap(predictions, test, context)[0]


class KML1(SurvivalMetric):
    """∫₀^τ |S̄_модели − S_KM теста| dt (дни), вычисляется точно по отрезкам между узлами сетки
    прогноза и скачками S_KM."""
    name = 'km_l1_days'
    greater_is_better = False
    bounds = (0, None)
    builtin = True

    def compute(self, predictions, test, **context):
        return _km_gap(predictions, test, context)[1]


def _logrank(predictions, test, context):
    def compute():
        from scipy import stats
        T, d = test.durations, test.events
        at_T = predictions.at_each(T)
        expected = float(-np.log(np.clip(at_T, 1e-12, 1)).sum())
        if expected <= 0:
            raise UndefinedMetric('log-rank: expected number of events is zero')
        statistic = (float(d.sum()) - expected) ** 2 / expected
        return statistic, float(stats.chi2.sf(statistic, 1))
    return _cached(context, 'logrank', compute)


class LogrankStatistic(SurvivalMetric):
    """Одновыборочный log-rank: (O − E)² / E, E = Σ_i H_i(T_i) по прогнозу (χ² с 1 степенью свободы)."""
    name = 'logrank_statistic'
    greater_is_better = False
    bounds = (0, None)
    builtin = True

    def compute(self, predictions, test, **context):
        return _logrank(predictions, test, context)[0]


class LogrankP(SurvivalMetric):
    """p-value одновыборочного log-rank (малое — прогноз не согласуется с тестом); направления нет."""
    name = 'logrank_p'
    greater_is_better = None
    bounds = (0, 1)
    builtin = True

    def compute(self, predictions, test, **context):
        return _logrank(predictions, test, context)[1]


# --- likelihood -------------------------------------------------------------------------------

def _nll(model, test, context, name):
    values = _cached(context, 'nll', lambda: model.nll(test))
    if name not in values:
        raise UndefinedMetric(f'{name}: {type(model).__name__}.nll() does not report it')
    return values[name]


class UnseenShare(LikelihoodMetric):
    """Доля тестовых трасс с переходом или состоянием, которых нет в модели (исключены из NLL)."""
    name = 'unseen_share'
    greater_is_better = False
    bounds = (0, 1)
    builtin = True

    def compute(self, model, test, **context):
        return _nll(model, test, context, 'unseen_share')


class NLLInterval(LikelihoodMetric):
    """−log L тестовых интервалов с цензурой на один интервал (плотности; у ступенчатых законов —
    вероятности, сравнивать с непрерывными нельзя)."""
    name = 'nll_per_interval'
    greater_is_better = False
    builtin = True

    def compute(self, model, test, **context):
        return _nll(model, test, context, 'nll_per_interval')


class NLLTrace(LikelihoodMetric):
    """−log L тестовых интервалов с цензурой на одну трассу."""
    name = 'nll_per_trace'
    greater_is_better = False
    builtin = True

    def compute(self, model, test, **context):
        return _nll(model, test, context, 'nll_per_trace')


# --- petri ------------------------------------------------------------------------------------

@contextmanager
def _no_progress_bar():
    """PM4Py рисует полосу прогресса token replay на каждый вызов; на время метрики выключаем."""
    from pm4py.util import constants
    old = constants.SHOW_PROGRESS_BAR
    constants.SHOW_PROGRESS_BAR = False
    try:
        yield
    finally:
        constants.SHOW_PROGRESS_BAR = old


def _pm4py_frame(test, context):
    def compute():
        from ..adapters import to_pm4py_log
        frame = to_pm4py_log(test.events)
        complete = set(test.observation.loc[test.observation.event == 1, 'case_id'])
        return frame, frame['case:concept:name'].isin(complete)
    return _cached(context, 'pm4py_frame', compute)


class FitnessToken(PetriMetric):
    """Token-based fitness (PM4Py); цензурированная трасса — префикс: без финальной маркировки,
    оставшиеся фишки не штрафуются."""
    name = 'fitness_token'
    greater_is_better = True
    bounds = (0, 1)
    dependencies = ('pm4py',)
    builtin = True

    def compute(self, net, test, **context):
        from .net import prefix_fitness
        frame, complete = _pm4py_frame(test, context)
        with _no_progress_bar():
            return prefix_fitness(frame.loc[complete], frame.loc[~complete], *net)


class PrecisionToken(PetriMetric):
    """Token-based precision (ETConformance, PM4Py) по всем трассам теста."""
    name = 'precision_token'
    greater_is_better = True
    bounds = (0, 1)
    dependencies = ('pm4py',)
    builtin = True

    def compute(self, net, test, **context):
        import pm4py
        with _no_progress_bar():
            return pm4py.precision_token_based_replay(_pm4py_frame(test, context)[0], *net)


class Generalization(PetriMetric):
    """Generalization по token replay (PM4Py)."""
    name = 'generalization'
    greater_is_better = True
    bounds = (0, 1)
    dependencies = ('pm4py',)
    builtin = True

    def compute(self, net, test, **context):
        import pm4py
        with _no_progress_bar():
            return pm4py.generalization_tbr(_pm4py_frame(test, context)[0], *net)


class Simplicity(PetriMetric):
    """Simplicity по степени дуг (PM4Py); журнал не нужен."""
    name = 'simplicity'
    greater_is_better = True
    bounds = (0, 1)
    dependencies = ('pm4py',)
    builtin = True

    def compute(self, net, test, **context):
        import pm4py
        return pm4py.simplicity_petri_net(*net)


# --- stochastic -------------------------------------------------------------------------------

def _ebi_log(test, context):
    def compute():
        import pm4py
        return pm4py.convert_to_event_log(_pm4py_frame(test, context)[0])
    return _cached(context, 'ebi_log', compute)


class EntropicRelevance(StochasticMetric):
    """Entropic relevance (Ebi): бит на трассу; при «cannot compute ER» вероятности округляются грубее."""
    name = 'entropic_relevance'
    greater_is_better = False
    bounds = (0, None)
    dependencies = ('pm4py', 'ebi')
    builtin = True

    def compute(self, model, test, **context):
        import ebi
        from .net import ebi_number
        event_log = _ebi_log(test, context)
        for digits in (3, 2):
            try:
                return ebi_number(ebi.conformance_entropic_relevance(event_log, model.sdfa(True, digits)))
            except Exception as error:   # Ebi сообщает о переполнении только текстом исключения
                if 'cannot compute ER' not in str(error):
                    raise
        raise UndefinedMetric('entropic_relevance: Ebi cannot compute ER even with 2 digits')


class UEMSC(StochasticMetric):
    """Unit Earth Movers' Stochastic Conformance (Ebi): 1 − TV по трассам."""
    name = 'uemsc'
    greater_is_better = True
    bounds = (0, 1)
    dependencies = ('pm4py', 'ebi')
    builtin = True

    def compute(self, model, test, **context):
        import ebi
        from .net import ebi_number
        return ebi_number(ebi.conformance_unit_earth_movers(_ebi_log(test, context), model.sdfa(True)))


# --- log --------------------------------------------------------------------------------------

def _events(candidate, reference, context):
    return _cached(context, 'log_events', lambda: (reference.events.reset_index(drop=True),
                                                   candidate.events.reset_index(drop=True)))


class EMD(LogMetric):
    """EMD стохастических языков (трассы — строки, нормированный Левенштейн): симметрична."""
    name = 'emd'
    greater_is_better = False
    bounds = (0, 1)
    dependencies = ('jellyfish', 'ot')
    builtin = True

    def compute(self, candidate, reference, **context):
        from .logs import language, language_emd
        ref, cand = _events(candidate, reference, context)
        return language_emd(language(ref), language(cand))


class _LDM(LogMetric):
    greater_is_better = False
    dependencies = ('log_distance_measures',)
    builtin = True

    def compute(self, candidate, reference, **context):
        from .logs import _ldm
        ref, cand = _events(candidate, reference, context)
        return float(_ldm()[self.name](ref, cand))


class CFLD(_LDM):
    """Control-flow log distance (log-distance-measures)."""
    name = 'cfld'
    bounds = (0, 1)


class NGram3(_LDM):
    """Расстояние распределений 3-грамм (log-distance-measures, нормированное)."""
    name = 'ngram_3'


class CycleTimeEMD(_LDM):
    """EMD распределений длительности трасс, часы (log-distance-measures)."""
    name = 'cycle_time_emd'


class AbsoluteEventEMD(_LDM):
    """EMD распределений моментов событий, часы (log-distance-measures)."""
    name = 'absolute_event_emd'


class EdgeKS(LogMetric):
    """KS двух выборок длительностей по каждому ребру, среднее с весами числа переходов эталона
    (``reference``); рёбра, которых нет у кандидата, пропускаются."""
    name = 'edge_ks'
    greater_is_better = False
    bounds = (0, 1)
    builtin = True

    def compute(self, candidate, reference, **context):
        from .logs import edge_ks
        value = edge_ks(reference.intervals(), candidate.intervals())
        if not np.isfinite(value):
            raise UndefinedMetric('edge_ks: no common edges with completed transitions')
        return value


class TemporalDeviationShare(LogMetric):
    """Доля трасс эталона (``reference``) с отклонением от temporal profile, построенного по
    кандидату (PM4Py): не симметрична."""
    name = 'temporal_deviation_share'
    greater_is_better = False
    bounds = (0, 1)
    dependencies = ('pm4py',)
    builtin = True

    def compute(self, candidate, reference, **context):
        from .logs import deviation_share
        ref, cand = _events(candidate, reference, context)
        return deviation_share(ref, cand)


# --- next_event -------------------------------------------------------------------------------

def _classes(table, context):
    def compute():
        obs = table.loc[table.event == 1]
        kinds = [c[2:] for c in table.columns if c.startswith('p:')]
        if not len(obs) or not kinds:
            raise UndefinedMetric('no observed next events or no type probabilities')
        P = obs[[f'p:{k}' for k in kinds]].to_numpy(float)
        truth = obs.kind.to_numpy()
        Y = np.array([[t == k for k in kinds] for t in truth], float)
        return obs, P, Y, truth, obs.pred_kind.to_numpy()
    return _cached(context, 'next_classes', compute)


def _per_class(table, context):
    def compute():
        _, _, _, truth, pred = _classes(table, context)
        recalls, f1s = [], []
        for c in sorted(set(truth), key=str):
            tp = np.sum((pred == c) & (truth == c))
            fn = np.sum((pred != c) & (truth == c))
            fp = np.sum((pred == c) & (truth != c))
            recalls.append(tp / (tp + fn) if tp + fn else 0.)
            f1s.append(2 * tp / (2 * tp + fn + fp) if tp else 0.)
        return float(np.mean(recalls)), float(np.mean(f1s))
    return _cached(context, 'next_per_class', compute)


class Accuracy(NextEventMetric):
    """Доля точек, где самый вероятный тип совпал с наблюдённым следующим событием."""
    name = 'accuracy'
    greater_is_better = True
    bounds = (0, 1)
    builtin = True

    def compute(self, table, test, **context):
        _, _, _, truth, pred = _classes(table, context)
        return float(np.mean(pred == truth))


class BalancedAccuracy(NextEventMetric):
    """Среднее recall по наблюдённым типам."""
    name = 'balanced_accuracy'
    greater_is_better = True
    bounds = (0, 1)
    builtin = True

    def compute(self, table, test, **context):
        return _per_class(table, context)[0]


class MacroF1(NextEventMetric):
    """Среднее F1 по наблюдённым типам."""
    name = 'macro_f1'
    greater_is_better = True
    bounds = (0, 1)
    builtin = True

    def compute(self, table, test, **context):
        return _per_class(table, context)[1]


class LogLoss(NextEventMetric):
    """−mean log p(наблюдённый тип) (вероятность ограничена снизу 1e−15)."""
    name = 'log_loss'
    greater_is_better = False
    bounds = (0, None)
    builtin = True

    def compute(self, table, test, **context):
        _, P, Y, _, _ = _classes(table, context)
        return float(-np.mean(np.log(np.clip((P * Y).sum(axis=1), 1e-15, 1))))


class BrierMulticlass(NextEventMetric):
    """Σ_k (p_k − y_k)², среднее по точкам; неизвестный модели тип даёт вклад 1."""
    name = 'brier_multiclass'
    greater_is_better = False
    bounds = (0, 2)
    builtin = True

    def compute(self, table, test, **context):
        _, P, Y, _, _ = _classes(table, context)
        unknown = (Y.sum(axis=1) == 0).astype(float)
        return float(np.mean(((P - Y) ** 2).sum(axis=1) + unknown))


class MAEObserved(NextEventMetric):
    """Средняя |ожидаемое время − наблюдённое| по наблюдённым переходам, дни (смещена цензурой)."""
    name = 'mae_observed_days'
    greater_is_better = False
    bounds = (0, None)
    builtin = True

    def compute(self, table, test, **context):
        obs = table.loc[table.event == 1]
        if not len(obs) or not obs.expected_days.notna().any():
            raise UndefinedMetric('mae_observed_days: no expected times or no observed events')
        return float(np.nanmean(np.abs(obs.expected_days - obs.duration)))


class JointNLL(NextEventMetric):
    """−log p_k f_k(t) наблюдённого перехода и −log S(c) цензуры, среднее по точкам; у
    ступенчатых законов — вероятности P(T = t, k) (не сравнивать с непрерывными)."""
    name = 'joint_nll'
    greater_is_better = False
    builtin = True

    def compute(self, table, test, **context):
        from ..tasks import _is_discrete, _joint_nll
        if 'step' not in table:
            raise UndefinedMetric('joint_nll: the table has no step laws')
        value = float(np.mean([_joint_nll(s, d, e, k) for s, d, e, k in
                               zip(table.step, table.duration, table.event, table.kind)]))
        if any(_is_discrete(s) for s in table.step):
            import warnings
            warnings.warn('joint_nll of a step (discrete) law uses probabilities P(T = t), not densities: '
                          'do not compare it with continuous models', UserWarning, stacklevel=2)
        return value


# --- structure --------------------------------------------------------------------------------

def _structure(estimated, reference, context):
    from .evaluation import compare_networks
    return _cached(context, 'structure',
                   lambda: compare_networks(reference, estimated, context.get('state_mapping')))


class _Structure(StructureMetric):
    greater_is_better = True
    bounds = (0, 1)
    builtin = True

    def compute(self, estimated, reference, **context):
        return float(_structure(estimated, reference, context)[self.name])


class EdgePrecision(_Structure):
    """Доля рёбер оценённой сети, которые есть в эталоне."""
    name = 'precision'


class EdgeRecall(_Structure):
    """Доля рёбер эталона, найденных в оценённой сети."""
    name = 'recall'


class EdgeF1(_Structure):
    """F1 рёбер (гармоническое среднее precision и recall)."""
    name = 'f1'


class MissingEdges(StructureMetric):
    """Число рёбер эталона, которых нет в оценённой сети."""
    name = 'n_missing'
    greater_is_better = False
    bounds = (0, None)
    builtin = True

    def compute(self, estimated, reference, **context):
        return float(len(_structure(estimated, reference, context)['missing']))


class ExtraEdges(StructureMetric):
    """Число лишних рёбер оценённой сети."""
    name = 'n_extra'
    greater_is_better = False
    bounds = (0, None)
    builtin = True

    def compute(self, estimated, reference, **context):
        return float(len(_structure(estimated, reference, context)['extra']))


# --- recovery ---------------------------------------------------------------------------------

def _recovery(fitted, truth, context):
    def compute():
        from .recovery import recovery
        options = dict(context.get('recovery_options') or {})
        table = recovery(fitted, truth, context['log'], **options)
        return table.loc[table.state == 'all'].set_index('metric').value
    return _cached(context, 'recovery', compute)


class _Recovery(RecoveryMetric):
    greater_is_better = False
    bounds = (0, None)
    builtin = True

    def compute(self, fitted, truth, **context):
        values = _recovery(fitted, truth, context)
        if self.name not in values:
            raise UndefinedMetric(f'{self.name}: not defined for these step laws')
        return float(values[self.name])


class PMAE(_Recovery):
    """Средняя |p − p̂| вероятностей выходов по входам в состояния."""
    name = 'p_mae'
    bounds = (0, 1)


class PTVD(_Recovery):
    """½ Σ |p − p̂| (полная вариация) вероятностей выходов."""
    name = 'p_tvd'
    bounds = (0, 1)


class TimeIAE(_Recovery):
    """∫ |S(t) − Ŝ(t)| dt времени до выхода из состояния, дни (W₁ на сетке)."""
    name = 'time_iae_days'


class TimeIAERel(_Recovery):
    """``time_iae_days`` / ∫ S dt истины."""
    name = 'time_iae_rel'


class CIFIAE(_Recovery):
    """Σ_j ∫ |F_j(t) − F̂_j(t)| dt совместного закона (выход, время), дни."""
    name = 'cif_iae_days'


class RateRelError(_Recovery):
    """Средняя |λ̂ − λ| / λ интенсивностей (обе модели экспоненциальные)."""
    name = 'rate_rel_error'


class SurvivalIAE(_Recovery):
    """∫ |S(t) − Ŝ(t)| dt прогноза процесса от старта, дни (Монте-Карло; ``recovery_options={"forecast": True}``)."""
    name = 'survival_iae_days'


BUILTIN = [IBS, CIndex, TdAUC, CIndexIPCW, KMSup, KML1, LogrankStatistic, LogrankP,
           UnseenShare, NLLInterval, NLLTrace,
           FitnessToken, PrecisionToken, Generalization, Simplicity,
           EntropicRelevance, UEMSC,
           EMD, CFLD, NGram3, CycleTimeEMD, AbsoluteEventEMD, EdgeKS, TemporalDeviationShare,
           Accuracy, BalancedAccuracy, MacroF1, LogLoss, BrierMulticlass, MAEObserved, JointNLL,
           EdgePrecision, EdgeRecall, EdgeF1, MissingEdges, ExtraEdges,
           PMAE, PTVD, TimeIAE, TimeIAERel, CIFIAE, RateRelError, SurvivalIAE]

#: описания для :func:`survpm.metric_info` (вывод библиотеки — на английском)
DESCRIPTIONS = {
    'ibs': 'Integrated Brier score with IPCW (censoring distribution from train) over the evaluation horizons; '
           'all test objects are kept, horizons beyond the last train time are left out',
    'c_index': "Harrell's C-index; risk = given risk scores, else -RMST over the prediction window "
               '(param horizon=h: 1 - S(h))',
    'td_auc': 'Cumulative/dynamic time-dependent AUC (scikit-survival), mean over the horizons; risk 1 - S(t)',
    'c_index_ipcw': "Uno's IPCW C-index (scikit-survival) up to the last horizon; risk as for c_index",
    'km_sup': 'max |mean predicted S(t) - Kaplan-Meier of the test| on the prediction grid up to max T',
    'km_l1_days': 'Integral of |mean predicted S(t) - Kaplan-Meier of the test| over time, days',
    'logrank_statistic': 'One-sample log-rank statistic (O - E)^2 / E with E = sum of predicted H_i(T_i)',
    'logrank_p': 'p-value of the one-sample log-rank test (chi-square, 1 df); no optimisation direction',
    'unseen_share': 'Share of test traces with a transition or state unknown to the model (left out of the NLL)',
    'nll_per_interval': 'Negative log-likelihood of the test intervals with censoring, per interval '
                        '(step laws: probabilities, not comparable with densities)',
    'nll_per_trace': 'Negative log-likelihood of the test intervals with censoring, per trace',
    'fitness_token': 'Token-based replay fitness (PM4Py); censored traces are prefixes (no final marking)',
    'precision_token': 'Token-based precision (ETConformance, PM4Py)',
    'generalization': 'Token-based generalization (PM4Py)',
    'simplicity': 'Arc-degree simplicity of the Petri net (PM4Py)',
    'entropic_relevance': 'Entropic relevance of the stochastic automaton (Ebi), bits per trace',
    'uemsc': "Unit Earth Movers' stochastic conformance (Ebi): 1 - total variation over traces",
    'emd': 'Earth movers distance between the stochastic languages (normalised Levenshtein); symmetric',
    'cfld': 'Control-flow log distance (log-distance-measures)',
    'ngram_3': 'Distance between 3-gram distributions (log-distance-measures, normalised)',
    'cycle_time_emd': 'EMD between trace duration distributions, hours (log-distance-measures)',
    'absolute_event_emd': 'EMD between event time distributions, hours (log-distance-measures)',
    'edge_ks': 'Two-sample KS of completed transition durations per edge, weighted by the reference counts',
    'temporal_deviation_share': 'Share of reference traces deviating from the temporal profile of the candidate',
    'accuracy': 'Share of points where the most probable next event type is the observed one',
    'balanced_accuracy': 'Mean recall over the observed next event types',
    'macro_f1': 'Mean F1 over the observed next event types',
    'log_loss': 'Mean -log p(observed next event type), p clipped at 1e-15',
    'brier_multiclass': 'Mean sum_k (p_k - y_k)^2; a type unknown to the model adds 1',
    'mae_observed_days': 'Mean |expected - observed| time to the next event over observed events, days '
                         '(biased by censoring)',
    'joint_nll': 'Mean -log p_k f_k(t) of observed transitions and -log S(c) of censored points',
    'precision': 'Share of estimated edges present in the reference network',
    'recall': 'Share of reference edges found in the estimated network',
    'f1': 'F1 of the edges (harmonic mean of precision and recall)',
    'n_missing': 'Number of reference edges missing from the estimated network',
    'n_extra': 'Number of estimated edges absent from the reference network',
    'p_mae': 'Mean |p - p_hat| of exit probabilities over state entries',
    'p_tvd': 'Total variation 1/2 sum |p - p_hat| of exit probabilities',
    'time_iae_days': 'Integral |S(t) - S_hat(t)| of the time to leave a state, days (W1 on the grid)',
    'time_iae_rel': 'time_iae_days divided by the integral of the true S',
    'cif_iae_days': 'Sum_j integral |F_j(t) - F_hat_j(t)| of the joint (exit, time) law, days',
    'rate_rel_error': 'Mean |lambda_hat - lambda| / lambda (both models exponential)',
    'survival_iae_days': 'Integral |S(t) - S_hat(t)| of the forecast from the start, days (Monte Carlo)',
}

for _cls in BUILTIN:
    _cls.description = DESCRIPTIONS[_cls.name]
    if _cls.name not in REGISTRY:
        REGISTRY.register(_cls())

__all__ = [c.__name__ for c in BUILTIN] + ['BUILTIN']
