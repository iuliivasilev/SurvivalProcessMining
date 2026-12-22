"""Метрики времени до события с цензурой (без внешних зависимостей; td-AUC и IPCW C — scikit-survival).

* :func:`harrell_c` — C-index Харрелла: доля согласованных пар (у кого событие раньше, у того риск выше);
* :func:`brier` / :func:`integrated_brier` — IPCW Brier score на горизонте и его среднее по сетке
  (веса — обратная вероятность остаться под наблюдением, Каплан–Майер цензуры). Для конкурирующих
  рисков — по исходу (``outcome_hit``): cause-specific Brier с F_k(t);
* :func:`censoring_survival` — G(t) = P(C > t) по Каплану–Майеру с «событием» = цензура;
* :func:`td_auc`, :func:`c_index_ipcw` — обёртки scikit-survival.

Все метрики: меньше — лучше, кроме C-index и AUC (больше — лучше, 0.5 — случайно).
"""
import numpy as np


def censoring_survival(durations, events):
    """G(t) = P(C > t): Каплан–Майер, где «событие» — цензура (обратный Каплан–Майер).

    Совпадающие времена события и цензуры: цензура считается случившейся после события
    (стандартное соглашение Каплана–Майера, как в scikit-survival ``CensoringDistributionEstimator``
    и в ``pec``/``riskRegression``). Поэтому в множестве риска для цензуры в момент s — объекты с
    T > s и цензурированные с T = s, а наблюдённые события с T = s уже выбыли.

    Возвращает функцию ``G(t, left=False)``: ``left=True`` — предел слева G(t−) = P(C ≥ t)."""
    t = np.asarray(durations, float)
    c = ~np.asarray(events, bool)
    times, lost = np.unique(t[c], return_counts=True)
    order = np.sort(t)
    # T > s плюс цензуры в s:  n − #{T ≤ s} + #{цензура в s}
    at_risk = (len(t) - np.searchsorted(order, times, side='right') + lost).astype(float)
    values = np.cumprod(1 - lost / np.maximum(at_risk, 1))

    def G(x, left=False):
        x = np.asarray(x, float)
        idx = np.searchsorted(times, x, side='left' if left else 'right') - 1
        out = np.where(idx < 0, 1., values[np.clip(idx, 0, None)] if len(values) else 1.)
        return np.asarray(out, float)        # может быть 0: тогда IPCW-вес не определён (см. brier)
    return G


def brier(durations, events, predicted, horizon, G, outcome_hit=None):
    """IPCW Brier на горизонте ``horizon``: ``predicted`` — P(событие к horizon) по объектам (1 − S или
    F_k); ``outcome_hit`` — маска «событие этого исхода» (конкурирующие риски), по умолчанию любое событие.

    Веса (Graf et al. 1999; Gerds & Schumacher 2006): событие к horizon — 1/G(T_i−), ещё без события —
    1/G(horizon), цензура до horizon — 0. G(T_i−) = P(C ≥ T_i): при соглашении «цензура после события»
    событие в T_i наблюдается, если C ≥ T_i. scikit-survival берёт G(T_i); значения различаются только
    если время события теста точно совпадает со временем цензуры train."""
    t, e = np.asarray(durations, float), np.asarray(events, bool)
    hit = e if outcome_hit is None else (e & np.asarray(outcome_hit, bool))
    p = np.asarray(predicted, float)
    happened = (t <= horizon) & e
    y = ((t <= horizon) & hit).astype(float)
    g_event, g_horizon = G(t, left=True), float(np.atleast_1d(G(np.array([horizon])))[0])
    if g_horizon <= 0 or (happened & (g_event <= 0)).any():
        # P(остаться под наблюдением) = 0: за горизонтом никто не наблюдается, IPCW-оценки нет
        return np.nan
    w = np.where(happened, 1 / np.where(happened, g_event, 1.), np.where(t > horizon, 1 / g_horizon, 0.))
    return float(np.mean(w * (y - p) ** 2))


def integrated_brier(durations, events, predicted, times, G, outcome_hit=None):
    """Среднее IPCW Brier по сетке ``times`` (трапеции / длина сетки); ``predicted`` — n × len(times).

    ``times`` — строго возрастающая сетка (см. :func:`survpm.metrics.data.check_grid`). Если на ней один
    горизонт (или остался один после исключения горизонтов с G = 0), интеграла нет: возвращается
    Brier score на этом горизонте."""
    from .data import check_grid
    times = check_grid(times, 'horizons')
    P = np.asarray(predicted, float)
    scores = np.array([brier(durations, events, P[:, j], h, G, outcome_hit) for j, h in enumerate(times)])
    ok = np.isfinite(scores)
    if not ok.all():
        import warnings
        warnings.warn(f'IPCW Brier is undefined at horizons {times[~ok].tolist()} (probability to stay under '
                      'observation is 0); they are left out of the integral', UserWarning, stacklevel=2)
        times, scores = times[ok], scores[ok]
    if not len(times):
        return np.nan
    if len(times) == 1:
        return float(scores[0])
    from .._compat import trapezoid
    return float(trapezoid(scores, times) / (times[-1] - times[0]))


def harrell_c(durations, events, risk, max_n=None, seed=0):
    """C-index Харрелла, точный расчёт за O(n log n) по времени и O(n) по памяти.

    Допустимые пары (i, j): событие у i и T_i < T_j, либо T_i = T_j при цензуре у j (цензурированный в
    тот же момент считается прожившим дольше, как в scikit-survival и lifelines); два события в один
    момент — не пара. Пара согласована, если risk_i > risk_j; ничья по риску — ½. Риски сравниваются
    точно (допуск 0, как ``concordance_index_censored(..., tied_tol=0)``): близкие, но не равные
    значения — не ничья. Результат не зависит от порядка строк.

    ``max_n`` — явный приближённый режим: случайная подвыборка ``max_n`` объектов (``seed``). По
    умолчанию не используется."""
    t, e, r = np.asarray(durations, float), np.asarray(events, bool), np.asarray(risk, float)
    if not (t.shape == e.shape == r.shape) or t.ndim != 1:
        raise ValueError(f'durations, events and risk must be one-dimensional of equal length: '
                         f'{t.shape}, {e.shape}, {r.shape}')
    if max_n is not None and len(t) > max_n:
        keep = np.random.default_rng(seed).choice(len(t), int(max_n), replace=False)
        t, e, r = t[keep], e[keep], r[keep]
    n = len(t)
    if not n or not e.any():
        return np.nan
    # порядок q: по времени, внутри одного времени сначала события, потом цензуры
    q = np.lexsort((e == 0, t))               # первичный ключ — t, вторичный — цензура (0 — событие)
    t, e, r = t[q], e[q], r[q]
    rank = np.unique(r, return_inverse=True)[1].astype(np.int64)
    # для события i допустимы все j правее конца блока событий в его момент: start_i = первый индекс
    # после последнего события с тем же T
    pos = np.arange(n)
    ev = pos[e]
    t_ev = t[e]
    start = np.searchsorted(t_ev, t_ev, side='right')          # число событий с T ≤ T_i
    start = start + np.searchsorted(t[~e], t_ev, side='left')  # + цензуры с T < T_i
    permissible = float((n - start).sum())
    if not permissible:
        return np.nan
    less = _count_suffix_less(rank, start, rank[ev])
    # ничьи по риску: j с тем же риском и индексом ≥ start_i
    by_risk = np.lexsort((pos, rank))                           # по риску, внутри — по позиции
    key = rank[by_risk] * (n + 1) + pos[by_risk]
    lo = np.searchsorted(key, rank[ev] * (n + 1) + start, side='left')
    hi = np.searchsorted(key, rank[ev] * (n + 1) + n, side='left')
    ties = float((hi - lo).sum())
    return float((less + .5 * ties) / permissible)


def _count_suffix_less(values, start, threshold):
    """Σ_k #{j ≥ start_k : values_j < threshold_k}; values — целые ранги 0…n−1.

    Дерево отрезков снизу вверх в numpy: суффикс [s, N) раскладывается на выровненные блоки длины 2^k
    (по установленным битам s), в каждом блоке — отсортированные значения и searchsorted."""
    n = len(values)
    size = 1
    while size < n:
        size *= 2
    big = np.int64(n + 1)
    padded = np.full(size, big, np.int64)      # заполнение больше любого порога
    padded[:n] = values
    s = np.asarray(start, np.int64).copy()
    thr = np.asarray(threshold, np.int64)
    total = 0
    width, level = 1, padded.copy()             # level: внутри блоков ширины width — отсортировано
    while width <= size:
        use = (((s & width) != 0) | (width == size)) & (s < size)
        if use.any():
            block = s[use] // width
            keys = (np.arange(size, dtype=np.int64) // width) * (big + 1) + level
            hit = np.searchsorted(keys, block * (big + 1) + thr[use], side='left')
            total += int((hit - block * width).sum())
            s[use] += width
        width *= 2
        if width <= size:
            level = np.sort(level.reshape(-1, width), axis=1).ravel()
    return float(total)


def _surv(durations, events):
    from sksurv.util import Surv
    return Surv.from_arrays(np.asarray(events, bool), np.asarray(durations, float))


def td_auc(train_durations, train_events, durations, events, risk, times):
    """Зависящий от времени AUC (cumulative/dynamic, scikit-survival): ``(auc по times, среднее)``.
    ``risk`` — n × len(times) (например P(событие к t)) или n."""
    from sksurv.metrics import cumulative_dynamic_auc
    times = np.asarray(times, float)
    t, e = np.asarray(durations, float), np.asarray(events, bool)
    # горизонт определён, если к нему есть хотя бы одно событие (T ≤ t) и кто-то ещё под риском (T > t):
    # t ∈ [первое событие, max T) — те же границы, что у scikit-survival
    ok = (times >= t[e].min() if e.any() else np.zeros(len(times), bool)) & (times < t.max())
    if not ok.any():
        return np.full(len(times), np.nan), np.nan
    r = np.asarray(risk, float)
    r = r[:, ok] if r.ndim == 2 else r
    auc, mean = cumulative_dynamic_auc(_surv(train_durations, train_events), _surv(t, e), r, times[ok])
    out = np.full(len(times), np.nan)
    out[ok] = auc
    return out, float(mean)


def c_index_ipcw(train_durations, train_events, durations, events, risk, tau=None):
    """C-index Уно с весами IPCW (scikit-survival) до ``tau``."""
    from sksurv.metrics import concordance_index_ipcw
    return float(concordance_index_ipcw(_surv(train_durations, train_events), _surv(durations, events),
                                        np.asarray(risk, float), tau=tau)[0])


__all__ = ['censoring_survival', 'brier', 'integrated_brier', 'harrell_c', 'td_auc', 'c_index_ipcw']
