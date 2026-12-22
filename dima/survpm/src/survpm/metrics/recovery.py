"""Восстановление истины на синтетике: насколько обученная модель похожа на модель, которая
сгенерировала журнал.

:func:`recovery` сравнивает две модели шага (истину и оценку) на одних и тех же строках X — входах в
состояния журнала — и отдаёт длинную таблицу ``level, model, state, metric, value``:

* структура: ``precision``, ``recall``, ``f1``, ``n_missing``, ``n_extra`` рёбер (:func:`compare_networks`);
* вероятности выхода: ``p_mae`` (средняя |p − p̂| по выходам), ``p_tvd`` (½ Σ |p − p̂|);
* время до выхода из состояния: ``time_iae_days`` = ∫ |S(t) − Ŝ(t)| dt на сетке — для одномерных
  законов это расстояние Вассерштейна W₁ (обрезанное на конце сетки); ``time_iae_rel`` — то же,
  делённое на ∫ S dt истины;
* совместный закон (выход, время): ``cif_iae_days`` = Σ_j ∫ |F_j(t) − F̂_j(t)| dt;
* интенсивности, если обе модели экспоненциальные: ``rate_rel_error`` = средняя |λ̂ − λ| / λ;
* при ``forecast=True`` — прогноз процесса от старта: ``survival_iae_days`` между кривыми S(t) до
  терминала (Монте-Карло обеих моделей).

Средние берутся по строкам X (то есть взвешены частотой входов в состояния). Смещение и разброс
оценок — та же таблица по нескольким ``seed`` (``groupby(metric).value.agg(["mean", "std"])``).
:func:`profile_agreement` — ARI и NMI восстановленных профилей против истинных.
"""
import numpy as np
import pandas as pd

from .._compat import trapezoid


def visit_rows(log, max_rows=2000, seed=0):
    """Строки X на входе в каждое состояние журнала (после ``prepare``): ``case_id, state, elapsed=0,
    time`` и признаки журнала с ``history_visits``, ``history_elapsed_days``. Не больше ``max_rows``
    (случайная выборка с ``seed``)."""
    from ..models.features import DefaultHistoryFeatures
    if log.rules is None:
        raise ValueError('Pass a log after prepare(rules)')
    iv = log.intervals().reset_index(drop=True)
    X = DefaultHistoryFeatures().transform_intervals(log, log.events, iv)
    X = pd.concat([pd.DataFrame(dict(case_id=iv.case_id, state=iv.src, elapsed=0., time=iv.enter)),
                   X.reset_index(drop=True)], axis=1)
    if len(X) > max_rows:
        X = X.sample(max_rows, random_state=seed).sort_index()
    return X.reset_index(drop=True)


def _grid(log, grid):
    if grid is not None:
        return np.asarray(grid, float)
    iv = log.intervals()
    upper = float(np.quantile(iv.duration, .99)) if len(iv) else 1.
    return np.linspace(0, max(upper, 1e-6) * 1.5, 300)


def _aligned(step, names):
    p = dict(zip(step.dst, np.asarray(step.p, float)))
    return np.array([p.get(d, 0.) for d in names])


def _cdf(step, names, t):
    try:
        F = np.asarray(step.exit_cdf(t), float)
    except NotImplementedError:
        return None
    rows = dict(zip(step.dst, F))
    return np.array([rows.get(d, np.zeros(len(t))) for d in names])


def recovery(fitted, truth, log, grid=None, max_rows=2000, by_state=False, forecast=False, n_paths=200,
             seed=0, label='model'):
    """Насколько ``fitted`` восстановила ``truth`` (обе — модели шага с ``network`` и ``predict``) на
    журнале ``log`` (синтетика истины после ``prepare``). Длинная таблица
    ``level, model, state, metric, value``; ``by_state=True`` добавляет строки по каждому состоянию.
    ``forecast=True`` — ещё прогноз от старта (до 50 объектов, ``n_paths`` траекторий каждой модели)."""
    from .evaluation import compare_networks
    rows = []
    structure = compare_networks(truth, fitted)
    for name in ('precision', 'recall', 'f1'):
        rows.append(('structure', 'all', name, float(structure[name])))
    rows.append(('structure', 'all', 'n_missing', float(len(structure['missing']))))
    rows.append(('structure', 'all', 'n_extra', float(len(structure['extra']))))

    X = visit_rows(log, max_rows, seed)
    t = _grid(log, grid)
    true_steps = truth.predict(X, check_features=False)
    est_steps = fitted.predict(X, check_features=False)
    per_row = []
    for state, a, b in zip(X.state, true_steps, est_steps):
        if a.empty and b.empty:
            continue
        names = list(dict.fromkeys([*a.dst, *b.dst]))
        pa, pb = _aligned(a, names), _aligned(b, names)
        item = dict(state=state, p_mae=float(np.mean(np.abs(pa - pb))), p_tvd=float(.5 * np.abs(pa - pb).sum()))
        Fa, Fb = _cdf(a, names, t), _cdf(b, names, t)
        if Fa is not None and Fb is not None:
            Sa, Sb = 1 - Fa.sum(axis=0), 1 - Fb.sum(axis=0)
            item['time_iae_days'] = float(trapezoid(np.abs(Sa - Sb), t))
            mean_a = float(trapezoid(Sa, t))
            item['time_iae_rel'] = item['time_iae_days'] / mean_a if mean_a > 0 else np.nan
            item['cif_iae_days'] = float(sum(trapezoid(np.abs(Fa[j] - Fb[j]), t) for j in range(len(names))))
        if a.rates is not None and b.rates is not None:
            ra = dict(zip(a.dst, np.asarray(a.rates, float)))
            rb = dict(zip(b.dst, np.asarray(b.rates, float)))
            errors = [abs(rb.get(d, 0.) - r) / r for d, r in ra.items() if r > 0]
            if errors:
                item['rate_rel_error'] = float(np.mean(errors))
        per_row.append(item)
    table = pd.DataFrame(per_row)
    metrics = [c for c in ('p_mae', 'p_tvd', 'time_iae_days', 'time_iae_rel', 'cif_iae_days', 'rate_rel_error')
               if c in table]
    for name in metrics:
        rows.append(('step', 'all', name, float(table[name].mean())))
    if by_state and len(table):
        for state, group in table.groupby('state', sort=True):
            for name in metrics:
                rows.append(('step', state, name, float(group[name].mean())))

    if forecast:
        from ..forecasting import SimulationForecaster
        starts = log.starts()
        if len(starts.case_ids) > 50:
            starts = starts.select(starts.case_ids[:50])
        horizons = list(t[::10])
        Sa = SimulationForecaster(truth, n_paths=n_paths, seed=seed).survival(starts, horizons)
        Sb = SimulationForecaster(fitted, n_paths=n_paths, seed=seed).survival(starts, horizons)
        a = Sa.groupby('horizon').survival.mean().to_numpy()
        b = Sb.groupby('horizon').survival.mean().to_numpy()
        rows.append(('forecast', 'all', 'survival_iae_days', float(trapezoid(np.abs(a - b), horizons))))

    out = pd.DataFrame(rows, columns=['level', 'state', 'metric', 'value'])
    out.insert(1, 'model', label)
    return out


def _contingency(a, b):
    """Таблица сопряжённости меток (строки — ``a``, столбцы — ``b``)."""
    _, ia = np.unique(np.asarray(a).astype(str), return_inverse=True)
    _, ib = np.unique(np.asarray(b).astype(str), return_inverse=True)
    table = np.zeros((ia.max() + 1 if len(ia) else 0, ib.max() + 1 if len(ib) else 0))
    np.add.at(table, (ia, ib), 1)
    return table


def adjusted_rand(a, b):
    """Adjusted Rand index (как ``sklearn.metrics.adjusted_rand_score``)."""
    n = len(a)
    if n < 2:
        return 1.
    table = _contingency(a, b)
    pairs = lambda x: (x * (x - 1) / 2).sum()
    index, rows, cols = pairs(table), pairs(table.sum(1)), pairs(table.sum(0))
    expected = rows * cols / (n * (n - 1) / 2)
    top = (rows + cols) / 2
    if top == expected:
        return 1.
    return float((index - expected) / (top - expected))


def normalized_mutual_info(a, b):
    """NMI со средним арифметическим энтропий (как ``sklearn.metrics.normalized_mutual_info_score``)."""
    table = _contingency(a, b)
    n = table.sum()
    if table.shape[0] == table.shape[1] == 1 or n == 0:
        return 1.
    p = table / n
    pa, pb = p.sum(1), p.sum(0)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / np.outer(pa, pb)[nz])).sum())
    h = lambda q: float(-(q[q > 0] * np.log(q[q > 0])).sum())
    denom = (h(pa) + h(pb)) / 2
    return float(mi / denom) if denom > 0 else 1.


def macro_f1(true, predicted):
    """Macro-F1 по объединению меток (как ``sklearn.metrics.f1_score(average='macro')``)."""
    y, p = np.asarray(true).astype(str), np.asarray(predicted).astype(str)
    scores = []
    for label in np.union1d(y, p):
        tp = float(((y == label) & (p == label)).sum())
        denom = float((y == label).sum() + (p == label).sum())
        scores.append(2 * tp / denom if denom else 0.)
    return float(np.mean(scores)) if scores else np.nan


def profile_agreement(true, predicted):
    """Согласие восстановленных профилей с истинными: ``ari`` (adjusted Rand) и ``nmi``
    (нормированная взаимная информация); метки могут называться по-разному."""
    true, predicted = pd.Series(true), pd.Series(predicted)
    if isinstance(true.index, pd.RangeIndex) or isinstance(predicted.index, pd.RangeIndex):
        a, b = true.to_numpy(), predicted.to_numpy()
    else:
        both = true.index.intersection(predicted.index)
        a, b = true.reindex(both).to_numpy(), predicted.reindex(both).to_numpy()
    return dict(ari=adjusted_rand(a, b), nmi=normalized_mutual_info(a, b))


def _as_of(table, points, name):
    """Значение ``name`` из таблицы истины на каждый момент ``points`` (последнее не позже)."""
    part = table.loc[table.name == name, ['case_id', 'timestamp', 'value']]
    if part.empty:
        return pd.Series(np.nan, index=points.index, dtype=object)
    part = part.assign(timestamp=pd.to_datetime(part.timestamp, utc=True)).sort_values('timestamp', kind='stable')
    pts = points.assign(_row=np.arange(len(points)), timestamp=pd.to_datetime(points.timestamp, utc=True))
    merged = pd.merge_asof(pts.sort_values('timestamp', kind='stable'), part, on='timestamp', by='case_id',
                           direction='backward')
    return merged.set_index('_row').value.reindex(np.arange(len(points))).set_axis(points.index)


def latent_recovery(inferred, truth, log=None, names=None, kind='auto'):
    """Насколько восстановленное скрытое состояние совпадает с истинным.

    ``inferred`` и ``truth`` — таблицы ``case_id, timestamp, name, value`` (формат
    ``SimulationResult.truth`` и :meth:`LatentModel.infer <survpm.dynamics.LatentModel.infer>`). Сравнение — в
    моменты событий ``log`` (по умолчанию — в моменты записей истины): у каждой стороны берётся
    последнее значение не позже момента. ``kind``: ``"discrete"`` — ``accuracy`` (при лучшем
    соответствии меток, они могут называться по-разному), ``ari``, ``nmi``; ``"continuous"`` — ``mae``,
    ``rmse``, ``spearman``; ``"auto"`` — по типу значений истины. Ответ: ``name, metric, value``
    (+ ``n_points``, ``coverage`` — доля моментов, где восстановление есть).
    """
    names = list(names) if names is not None else sorted(truth.name.unique(), key=str)
    if log is not None:
        points = log.events[['case_id', 'timestamp']].reset_index(drop=True)
    else:
        points = truth[['case_id', 'timestamp']].drop_duplicates().reset_index(drop=True)
    rows = []
    for name in names:
        t = _as_of(truth, points, name)
        p = _as_of(inferred, points, name)
        ok = t.notna() & p.notna()
        coverage = float(p[t.notna()].notna().mean()) if t.notna().any() else np.nan
        kind_n = kind
        if kind == 'auto':
            numeric = pd.to_numeric(t[t.notna()], errors='coerce')
            kind_n = 'continuous' if numeric.notna().all() and numeric.nunique() > 10 else 'discrete'
        a, b = t[ok], p[ok]
        out = dict(n_points=int(ok.sum()), coverage=coverage)
        if ok.any() and kind_n == 'discrete':
            from scipy.optimize import linear_sum_assignment
            out.update(profile_agreement(a.astype(str).to_numpy(), b.astype(str).to_numpy()))
            confusion = pd.crosstab(a.astype(str), b.astype(str))
            r, c = linear_sum_assignment(-confusion.to_numpy())
            out['accuracy'] = float(confusion.to_numpy()[r, c].sum() / len(a))
        elif ok.any():
            x, y = pd.to_numeric(a).to_numpy(float), pd.to_numeric(b).to_numpy(float)
            out.update(mae=float(np.abs(x - y).mean()), rmse=float(np.sqrt(np.square(x - y).mean())),
                       spearman=float(pd.Series(x).corr(pd.Series(y), method='spearman')))
        rows += [dict(name=name, metric=k, value=v) for k, v in out.items()]
    return pd.DataFrame(rows, columns=['name', 'metric', 'value'])


def source_recovery(predicted, true):
    """Восстановление источника событий (атрибуция в смешанном журнале).

    ``predicted`` и ``true`` — таблицы ``case_id, activity, timestamp, source`` (истина —
    :func:`survpm.composite.event_sources`). Сопоставление по объекту, моменту и названию события. Ответ:
    ``metric, value`` — ``accuracy``, ``macro_f1``, ``n_events``, ``coverage`` (доля событий с прогнозом).
    """
    key = ['case_id', 'timestamp', 'activity']
    a = true[key + ['source']].reset_index(drop=True)
    b = predicted[key + ['source']].reset_index(drop=True)
    a['_k'] = a.groupby(key, sort=False).cumcount()
    b['_k'] = b.groupby(key, sort=False).cumcount()
    m = a.merge(b, on=key + ['_k'], how='left', suffixes=('', '_pred'))
    ok = m.source_pred.notna()
    y, p = m.source[ok].astype(str), m.source_pred[ok].astype(str)
    rows = dict(n_events=int(ok.sum()), coverage=float(ok.mean()) if len(m) else np.nan,
                accuracy=float((y == p).mean()) if ok.any() else np.nan,
                macro_f1=macro_f1(y, p) if ok.any() else np.nan)
    return pd.DataFrame(dict(metric=list(rows), value=list(rows.values())))
