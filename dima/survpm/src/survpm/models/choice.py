"""Обучаемая схема «выбор, потом время»: :class:`ChoiceThenTimeTransitions`.

Из состояния s объект сначала выбирает выход d с вероятностью p(d | x), затем ждёт время
T ~ S_d(t | x) этого выхода. В отличие от конкурирующих рисков (:class:`~survpm.PerEdge`), уход по
другому выходу ничего не говорит о времени выхода d, а время может зависеть от выбора.

Правдоподобие с цензурой::

    наблюдённый уход в d через t:   p_d(x) · f_d(t | x)
    цензура через c (выход неизвестен): Σ_d p_d(x) · S_d(c | x)

Оценка — EM: для цензурированных интервалов апостериорные веса выходов
w_d = p_d S_d(c) / Σ_k p_k S_k(c); выбор обучается на мягких метках, время выхода d — на наблюдённых
уходах в d (событие) и цензурах с весом w_d. Модели времени — любые :class:`~survpm.EdgeModel` с
``supports_weights = True`` (встроенные экспоненциальная и параметрические). Выбор без признаков —
доли с весами; ``choice_features=True`` — мультиномиальная логистическая регрессия (scikit-learn).
"""
from copy import deepcopy

import numpy as np
import pandas as pd

from .._compat import trapezoid
from ..encoding import FeatureEncoder
from ..steps import StepDistribution, EmptyStep
from .edges import edge_model
from .transitions import TransitionModel, _check_intervals


class ChoiceEdgeStep(StepDistribution):
    """Шаг «выбор, потом время» с моделями времени :class:`~survpm.EdgeModel` у выходов.

    При ``elapsed > 0`` вероятности условны: p_d S_d(elapsed) / Σ, время — остаток после ``elapsed``.
    """
    def __init__(self, dst, prior, models, z, elapsed=0.):
        self.dst, self.models, self.z, self.elapsed = list(dst), list(models), z, float(elapsed)
        prior = np.asarray(prior, float)
        self.prior = prior / prior.sum() if prior.sum() > 0 else prior
        if self.elapsed > 0:
            alive = np.array([m.survival_at(np.array([self.elapsed]), z)[0] for m in self.models])
            w = self.prior * alive
            self.p = w / w.sum() if w.sum() > 0 else w
        else:
            self.p = self.prior

    def sample_time(self, j, rng):
        return float(self.models[j].sample(rng, self.z, self.elapsed))

    def time_cdf(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        rows = []
        for m in self.models:
            alive = m.survival_at(np.array([self.elapsed]), self.z)[0]
            S = m.survival_at(self.elapsed + t, np.repeat(self.z, len(t), axis=0) if self.z.shape[1] else None)
            rows.append(1 - S / alive if alive > 0 else np.ones_like(t))
        return np.clip(np.array(rows), 0, 1)

    def mean_time(self, j, upper=None):
        """Как в базовом классе и на той же сетке, но без лишней работы: считается закон только выхода ``j``
        и только до момента, когда P(T > t) обращается в ноль (дальше интеграл не растёт)."""
        one = ChoiceEdgeStep.__new__(ChoiceEdgeStep)
        one.models, one.z, one.elapsed = [self.models[j]], self.z, self.elapsed
        grid = np.linspace(0, upper or 1e4, 200_001)
        n = 2_000
        while n < len(grid) and 1 - one.time_cdf(grid[n - 1:n])[0, 0] > 1e-15:
            n *= 4
        return float(trapezoid(1 - one.time_cdf(grid[:n])[0], grid[:n]))


class ChoiceThenTimeTransitions(TransitionModel):
    """Модель переходов «выбор, потом время», обучаемая по журналу с цензурой (EM).

    ``edge`` — модель времени выходов (имя, класс или объект :class:`~survpm.EdgeModel` с весами),
    ``overrides`` — свои для отдельных рёбер. ``choice_features`` — выбор зависит от признаков
    (логистическая регрессия, ``C`` — обратная сила L2); иначе доли. ``n_iter``, ``tol`` — EM.
    После ``fit``: :attr:`edges` (модели времени), :attr:`diagnostics`, :attr:`history` (log L по итерациям).
    """
    def __init__(self, edge='weibull', overrides=None, choice_features=False, C=1., n_iter=30, tol=1e-6,
                 clip=True, log_features=()):
        self.edge, self.overrides = edge, dict(overrides or {})
        self.choice_features, self.C, self.n_iter, self.tol = choice_features, C, n_iter, tol
        self.clip, self.log_features = clip, tuple(log_features)
        self.edges, self.choice, self.encoder, self.network = {}, {}, None, None

    def _template(self, s, d):
        model = edge_model(self.overrides.get((s, d), self.edge))
        if not getattr(model, 'supports_weights', False):
            raise ValueError(f'{type(model).__name__} does not support weights (supports_weights = False): '
                             'EM needs fit(..., weights=...)')
        return deepcopy(model)

    # --- выбор ------------------------------------------------------------------------------
    def _fit_choice(self, dst, Z, soft):
        """soft: n × len(dst) мягкие метки (строки суммируются в 1)."""
        if not self.choice_features or Z.shape[1] == 0 or len(dst) == 1:
            p = soft.sum(axis=0)
            return ('const', p / p.sum() if p.sum() > 0 else np.full(len(dst), 1 / len(dst)))
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError as error:
            raise ImportError('choice_features need scikit-learn: pip install "survpm[ml]"') from error
        rows = np.repeat(np.arange(len(Z)), len(dst))
        labels = np.tile(np.arange(len(dst)), len(Z))
        weights = soft.ravel()
        keep = weights > 1e-12
        if len(np.unique(labels[keep])) < 2:
            p = soft.sum(axis=0)
            return ('const', p / p.sum())
        model = LogisticRegression(C=self.C, max_iter=1000)
        model.fit(Z[rows[keep]], labels[keep], sample_weight=weights[keep])
        return ('logit', model)

    @staticmethod
    def _choice_p(choice, Z, n_dst):
        kind, value = choice
        if kind == 'const':
            return np.tile(value, (len(Z), 1))
        proba = value.predict_proba(Z)
        out = np.zeros((len(Z), n_dst))
        out[:, value.classes_] = proba
        return out

    # --- обучение ---------------------------------------------------------------------------
    def fit(self, intervals, network, X=None):
        _check_intervals(intervals, network, X)
        result = ChoiceThenTimeTransitions(self.edge, self.overrides, self.choice_features, self.C, self.n_iter,
                                           self.tol, self.clip, self.log_features)
        result.network = network
        if X is not None:
            result.encoder = FeatureEncoder(clip=self.clip, log_features=self.log_features).fit(X)
            Z = result.encoder.transform(X)
        else:
            Z = np.empty((len(intervals), 0))
        t = intervals.duration.to_numpy(float)
        src, dst = intervals.src.to_numpy(), intervals.dst.to_numpy()
        observed = intervals.observed.to_numpy(bool)
        rows, history = [], {}
        for s in network.edges.src.drop_duplicates():
            exits = list(network.outgoing(s))
            mask = src == s
            if not exits or not mask.any():
                continue
            ts, os_, ds, Zs = t[mask], observed[mask], dst[mask], Z[mask]
            onehot = np.array([[o and d == e for e in exits] for o, d in zip(os_, ds)], float)
            soft = onehot.copy()
            soft[~os_] = 1 / len(exits)
            models = [result._template(s, e) for e in exits]
            trace, previous = [], -np.inf
            for _ in range(max(1, self.n_iter)):
                choice = result._fit_choice(exits, Zs, soft)
                for j, e in enumerate(exits):
                    keep = (onehot[:, j] > 0) | ~os_
                    w = np.where(os_, onehot[:, j], soft[:, j])[keep]
                    models[j] = models[j].fit(ts[keep], os_[keep].astype(float), Zs[keep], weights=w)
                P = result._choice_p(choice, Zs, len(exits))
                S = np.column_stack([m.survival_at(ts, Zs if Zs.shape[1] else None) for m in models])
                ll = result._state_loglik(P, models, ts, os_, onehot, Zs, S)
                trace.append(ll)
                cens = ~os_
                if cens.any():
                    joint = P[cens] * S[cens]
                    total = joint.sum(axis=1, keepdims=True)
                    soft[cens] = np.where(total > 0, joint / np.where(total > 0, total, 1), 1 / len(exits))
                if not cens.any() or abs(ll - previous) <= self.tol * (1 + abs(ll)):
                    break
                previous = ll
            result.choice[s] = choice
            history[s] = trace
            for j, e in enumerate(exits):
                result.edges[s, e] = models[j]
                rows.append(dict(src=s, dst=e, model=models[j].describe(), n_completed=int(onehot[:, j].sum()),
                                 n_visits=int(mask.sum()), success=True,
                                 status='ok' if onehot[:, j].any() else 'no_events'))
        result.diagnostics = pd.DataFrame(rows)
        result.history = history
        return result

    @staticmethod
    def _state_loglik(P, models, t, observed, onehot, Z, S=None):
        value = 0.
        for j, m in enumerate(models):
            hit = onehot[:, j] > 0
            if hit.any():
                with np.errstate(divide='ignore'):
                    value += np.log(P[hit, j]).sum()
                value += m.log_likelihood(t[hit], np.ones(hit.sum()), Z[hit] if Z.shape[1] else None)
        cens = ~observed
        if cens.any():
            if S is None:
                S = np.column_stack([m.survival_at(t, Z if Z.shape[1] else None) for m in models])
            with np.errstate(divide='ignore'):
                value += np.log((P[cens] * S[cens]).sum(axis=1)).sum()
        return float(value)

    # --- закон шага и правдоподобие -----------------------------------------------------------
    def encode(self, X):
        if self.encoder is None:
            return np.empty((len(X), 0))
        return self.encoder.transform(X.reindex(columns=self.encoder.columns_))

    def predict(self, X, network=None, **kw):
        from ..streamdata import frame
        X = frame(X)
        network = network if network is not None else self.network
        terminals = set(network.terminals)
        Z = self.encode(X)
        steps = [None] * len(X)
        for state, rows in X.groupby('state', sort=False).indices.items():
            exits = [] if state in terminals or state not in self.choice else \
                [e for e in network.outgoing(state) if (state, e) in self.edges]
            if not exits:
                for i in rows:
                    steps[i] = EmptyStep()
                continue
            P = self._choice_p(self.choice[state], Z[rows], len(exits))
            models = [self.edges[state, e] for e in exits]
            for k, i in enumerate(rows):
                steps[i] = ChoiceEdgeStep(exits, P[k], models, Z[i:i + 1], float(X.elapsed.iloc[i]))
        return steps

    def baseline_step(self, state):
        k = len(self.encoder.names_) if self.encoder is not None else 0
        X = pd.DataFrame([dict(state=state, elapsed=0.)])
        if self.encoder is None:
            return self.predict(X)[0]
        exits = [e for e in self.network.outgoing(state) if (state, e) in self.edges]
        if state in self.network.terminals or not exits:
            return EmptyStep()
        Z = np.zeros((1, k))
        P = self._choice_p(self.choice[state], Z, len(exits))[0]
        return ChoiceEdgeStep(exits, P, [self.edges[state, e] for e in exits], Z, 0.)

    def log_likelihood(self, intervals, X=None):
        Z = self.encode(X) if X is not None else np.empty((len(intervals), 0))
        t = intervals.duration.to_numpy(float)
        src, dst = intervals.src.to_numpy(), intervals.dst.to_numpy()
        observed = intervals.observed.to_numpy(bool)
        value = 0.
        for s in pd.unique(src):
            if s not in self.choice:
                return -np.inf
            exits = [e for e in self.network.outgoing(s) if (s, e) in self.edges]
            mask = src == s
            onehot = np.array([[o and d == e for e in exits] for o, d in zip(observed[mask], dst[mask])], float)
            if (observed[mask] & (onehot.sum(axis=1) == 0)).any():
                return -np.inf
            P = self._choice_p(self.choice[s], Z[mask], len(exits))
            value += self._state_loglik(P, [self.edges[s, e] for e in exits], t[mask], observed[mask], onehot, Z[mask])
            if value == -np.inf:
                return -np.inf
        return float(value)

    def describe(self, src, dst):
        kind, value = self.choice.get(src, ('const', None))
        exits = [e for e in self.network.outgoing(src) if (src, e) in self.edges]
        p = f"p={value[exits.index(dst)]:.2f}, " if kind == 'const' and value is not None else "p(x), "
        return p + self.edges[src, dst].describe()

    @property
    def exponential(self):
        return False
