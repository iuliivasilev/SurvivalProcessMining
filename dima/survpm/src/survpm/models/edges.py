"""Модели времени перехода по одному ребру: :class:`EdgeModel` и готовые реализации.

Модель ребра s → d отвечает на один вопрос: через сколько объект ушёл бы из s именно в d,
если бы других выходов не было (cause-specific время). Обучается по всем заходам в s:
событие — переход в d, остальные заходы (другой выход или цензура) цензурированы на своей
длительности. Так учитываются и цензура, и конкурирующие выходы. Из моделей всех рёбер
состояния :class:`~survpm.models.transitions.PerEdge` собирает закон шага: время до выхода —
минимум времён рёбер, выход — ребро, сработавшее первым.

Свою модель пишут так (три метода, остальное — по умолчанию численно)::

    class MyEdge(survpm.EdgeModel):
        def fit(self, durations, events, Z=None, **kw):   # дни; 1 — переход по ребру, 0 — цензура
            self.rate = events.sum() / durations.sum()
            return self

        def survival(self, t, Z=None, **kw):               # S(t | z): массив (строки Z) × (t)
            return np.exp(-self.rate * np.outer(np.ones(n_rows(Z)), t))

        def describe(self):                                # подпись ребра на графе
            return f"λ={self.rate:.3g}/дн"

``Z`` — признаки, уже закодированные и нормированные (массив ``n × k``; ``k = 0`` без признаков):
кодирует их :class:`~survpm.encoding.FeatureEncoder` общий для всех рёбер.
"""
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq, minimize

__all__ = ["EdgeModel", "ExponentialEdge", "ParametricEdge", "WeibullEdge", "LognormalEdge",
           "GammaEdge", "LogLogisticEdge", "AutoEdge", "edge_model", "register_edge_model", "register_model", "n_params", "n_rows",
           "truncated_loglik"]


def n_rows(Z):
    """Число строк признаков; ``Z=None`` — одна строка без признаков."""
    return 1 if Z is None else len(Z)


def _design(Z, n=None):
    """``Z`` как массив ``n × k`` (``k = 0`` без признаков)."""
    if Z is None:
        return np.zeros((1 if n is None else n, 0))
    Z = np.asarray(Z, float)
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1) if n is None or len(Z) == n else Z.reshape(1, -1)
    return Z


class EdgeModel(ABC):
    """Время перехода по одному ребру при признаках ``Z``.

    Обязательные методы — :meth:`fit` и :meth:`survival`; :meth:`describe` даёт подпись ребра.
    ``exponential = True`` означает постоянную интенсивность (:meth:`rate`): тогда закон шага
    точный экспоненциальный и доступен :class:`~survpm.MarkovForecaster`.
    """
    exponential = False
    #: ``fit`` принимает ``weights`` (веса наблюдений; нужны EM, например :class:`~survpm.ChoiceThenTimeTransitions`).
    supports_weights = False
    #: Ступенчатая S(t) (Каплан–Майер, деревья): правдоподобие по скачкам S(t−) − S(t), а не по плотности.
    discrete = False
    #: ``fit`` принимает ``entry`` — отсечение слева: наблюдение начинается в ``entry`` дней от входа в
    #: состояние, ``durations`` — тоже от входа (вклад условный: log L(t) − log S(entry)). Нужно для
    #: ``fit(..., time_varying=True)`` с неэкспоненциальными рёбрами: куски между замерами.
    supports_entry = False

    @abstractmethod
    def fit(self, durations, events, Z=None, **kw):
        """Обучение: ``durations`` — дни в состоянии, ``events`` — 1, если ушёл по этому ребру. Возвращает self."""

    @abstractmethod
    def survival(self, t, Z=None, **kw):
        """S(t | z) = P(ребро ещё не сработало к t): массив ``(строки Z) × len(t)``."""

    def describe(self):
        """Короткая подпись ребра (на графе и в ``edges_table``)."""
        return type(self).__name__

    def rate(self, Z=None):
        """Интенсивность λ(z) для каждой строки Z — только при ``exponential = True``.

        По умолчанию из :meth:`survival`: λ = −log S(1 | z). Переопределите, если есть формула.
        """
        if not self.exponential:
            raise NotImplementedError("rate() exists only for exponential edges (exponential = True)")
        S = np.asarray(self.survival(np.array([1.]), Z), float)[:, 0]
        return -np.log(np.clip(S, 1e-300, 1.))

    def __repr__(self):
        return f"{type(self).__name__}({self.describe()})"

    # --- по умолчанию численно; переопределите, если есть формула --------------------------
    def evaluate(self, durations, events, Z=None, entry=None, train=None, metrics=('nll', 'survival'),
                 horizons=None, n_grid=200, label='model'):
        """Качество модели ребра на отложенных наблюдениях ``durations`` (дни от входа), ``events``
        (1 — ушёл по этому ребру, 0 — цензура или ушёл по другому), признаках ``Z``.

        ``nll_per_interval`` — −log L с цензурой на наблюдение (``entry`` — отсечение слева: вклад
        условный на дожитие до ``entry``); метрики ``survival`` — по S(t | z) от входа (с ``entry``
        не считаются: нужны условные кривые). ``train`` — пара ``(durations, events)`` обучения
        для IPCW; ``horizons`` — горизонты оценки."""
        from ..metrics.evaluation import edge_evaluate
        return edge_evaluate(self, durations, events, Z, entry, train, metrics, horizons, n_grid, label)

    def survival_at(self, t, Z=None):
        """S(t_i | z_i) для пар (время, строка): вектор длины ``len(t)``."""
        t = np.asarray(t, float)
        Z = _design(Z, len(t))
        if Z.shape[1] == 0:
            return self.survival(t, None)[0]
        return np.array([self.survival(np.array([ti]), Z[i:i + 1])[0, 0] for i, ti in enumerate(t)])

    def log_likelihood(self, durations, events, Z=None):
        """Вклад ребра в правдоподобие с цензурой.

        Непрерывная модель: Σ [δ log h(t) − H(t)], h — численно по :meth:`survival_at`.
        ``discrete = True``: Σ_событий log(S(t−) − S(t)) + Σ_цензур log S(t). У ступенчатой модели
        время события, где S не прыгает (например, не встречавшееся в обучении), даёт −inf: это
        честный ответ для KM; для конечного NLL нужна сглаженная модель. NLL ступенчатой модели — по
        вероятностям, а не по плотности, поэтому его нельзя сравнивать с NLL непрерывных моделей.
        """
        t = np.asarray(durations, float)
        d = np.asarray(events, bool)
        if self.discrete:
            Zc = None if Z is None else _design(Z, len(t))[~d]
            value = np.log(np.clip(self.survival_at(t[~d], Zc), 1e-300, 1)).sum() if (~d).any() else 0.
            if d.any():
                Zd = None if Z is None else _design(Z, len(t))[d]
                before = self.survival_at(np.maximum(np.nextafter(t[d], -np.inf), 0.), Zd)
                jump = before - self.survival_at(t[d], Zd)
                if (jump <= 0).any():
                    import warnings
                    warnings.warn(f'{type(self).__name__}: S(t) has no jump at some event times (e.g. times not seen '
                                  'in training), log-likelihood is -inf. Use a smoothed model for a finite NLL.',
                                  UserWarning, stacklevel=2)
                    return -np.inf
                value += np.log(jump).sum()
            return float(value)
        S = np.clip(self.survival_at(t, Z), 1e-300, 1)
        value = np.log(S).sum()
        if d.any():
            eps = np.maximum(t[d] * 1e-5, 1e-9)
            Zd = None if Z is None else _design(Z)[d]
            lo = np.clip(self.survival_at(np.maximum(t[d] - eps, 0), Zd), 1e-300, 1)
            hi = np.clip(self.survival_at(t[d] + eps, Zd), 1e-300, 1)
            h = (np.log(lo) - np.log(hi)) / (t[d] + eps - np.maximum(t[d] - eps, 0))
            if (h <= 0).any():
                import warnings
                warnings.warn(f'{type(self).__name__}: hazard is zero at some event times, log-likelihood is -inf. '
                              'For a step survival function (Kaplan-Meier, trees) set discrete = True.',
                              UserWarning, stacklevel=2)
                return -np.inf
            value += np.log(h).sum()
        return float(value)

    def sample(self, rng, Z=None, elapsed=0.):
        """Время до срабатывания ребра от «сейчас» при условии, что за ``elapsed`` оно не сработало."""
        u = rng.random()
        alive = self.survival(np.array([elapsed]), Z)[0, 0]
        if alive <= 0:
            return np.inf
        target = u * alive

        def gap(x):
            return self.survival(np.array([elapsed + x]), Z)[0, 0] - target
        upper = 1.
        while gap(upper) > 0:
            upper *= 2
            if upper > 1e7:
                return np.inf
        return float(brentq(gap, 0., upper))


# --- экспонента ----------------------------------------------------------------------------

class ExponentialEdge(EdgeModel):
    """Постоянная интенсивность λ(z) = λ₀·exp(β·z) (log-rate регрессия по признакам, штраф ``l2``).

    Без признаков λ = (число переходов по ребру) / (суммарное время в состоянии).
    """
    exponential = True
    supports_weights = True
    supports_entry = True

    def __init__(self, l2=1., rate=None):
        if l2 < 0:
            raise ValueError("l2 must be non-negative")
        if rate is not None and (not np.isfinite(rate) or rate < 0):
            raise ValueError("Rates must be finite and non-negative")
        self.l2 = l2
        self.base, self.coef = (None if rate is None else float(rate)), np.zeros(0)

    def fit(self, durations, events, Z=None, weights=None, entry=None, **kw):
        t, y = np.asarray(durations, float), np.asarray(events, float)
        if entry is not None:                    # без памяти: важна только экспозиция stop − entry
            t = t - np.asarray(entry, float)
        w = np.ones(len(t)) if weights is None else np.asarray(weights, float)
        Z = _design(Z, len(t))
        rate = (w * y).sum() / (w * t).sum() if len(t) and (w * t).sum() > 0 else 0.
        coef = np.zeros(Z.shape[1])
        if len(coef) and rate > 0:
            A = np.column_stack([np.ones(len(Z)), Z])
            # Деление на число событий: без него при больших градиентах L-BFGS-B может остановиться в
            # начальной точке и сообщить об успехе (все β = 0, признаки молча не учтены).
            scale = max(float((w * y).sum()), 1.)

            def objective(b):
                eta = A @ b
                with np.errstate(over="ignore"):
                    exposure = t * np.exp(eta)
                    value = (w * (exposure - y * eta)).sum() + self.l2 * np.square(b[1:]).sum()
                    grad = A.T @ (w * (exposure - y))
                grad[1:] += 2 * self.l2 * b[1:]
                return value / scale, grad / scale
            fit = minimize(objective, np.r_[np.log(rate), coef], jac=True, method="L-BFGS-B",
                           bounds=[(-30., 30.)] * (len(coef) + 1), options=dict(maxiter=5000, maxfun=10000))
            inside = np.abs(fit.x) < 30.                      # на границе градиент не обязан быть нулём
            if not fit.success or np.abs(objective(fit.x)[1][inside]).max(initial=0.) > 1e-2:
                raise ValueError(f"Failed to estimate the rate: {fit.message}")
            rate, coef = float(np.exp(fit.x[0])), fit.x[1:]
        self.base, self.coef = float(rate), coef
        return self

    def rate(self, Z=None):
        """λ(z) для каждой строки Z."""
        Z = _design(Z)
        if self.base is None:
            raise ValueError("Edge model is not fitted")
        if Z.shape[1] == 0 or not len(self.coef):
            return np.full(len(Z), self.base)
        return self.base * np.exp(np.clip(Z @ self.coef, -60, 60))

    def survival(self, t, Z=None, **kw):
        return np.exp(-np.outer(self.rate(Z), np.asarray(t, float)))

    def survival_at(self, t, Z=None):
        t = np.asarray(t, float)
        return np.exp(-self.rate(_design(Z, len(t))) * t)

    def log_likelihood(self, durations, events, Z=None):
        t, d = np.asarray(durations, float), np.asarray(events, bool)
        lam = self.rate(_design(Z, len(t)))
        if (d & (lam <= 0)).any():
            return -np.inf
        return float(np.log(lam[d]).sum() - (lam * t).sum())

    def sample(self, rng, Z=None, elapsed=0.):
        lam = self.rate(Z)[0]
        return float(rng.exponential(1 / lam)) if lam > 0 else np.inf

    def describe(self):
        text = f"Exp λ={self.base:.3g}/day" if self.base is not None else "Exp (not fitted)"
        return text + (" + features" if np.any(self.coef) else "")


# --- параметрические AFT -------------------------------------------------------------------

class ParametricEdge(EdgeModel):
    """Параметрическое семейство scipy с масштабом exp(b₀ + β·z) (AFT) и общим параметром формы.

    ``family``: ``"weibull"``, ``"lognormal"``, ``"gamma"``, ``"loglogistic"``. Оценка — максимум
    правдоподобия с цензурой (L-BFGS), штраф ``l2`` на β. Ребро без переходов не срабатывает никогда.
    """
    FAMILIES = {"weibull": (stats.weibull_min, "k"), "lognormal": (stats.lognorm, "σ"),
                "gamma": (stats.gamma, "a"), "loglogistic": (stats.fisk, "k")}
    family = None
    supports_weights = True
    supports_entry = True

    def __init__(self, family=None, l2=1.):
        family = family or self.family
        if family not in self.FAMILIES:
            raise ValueError(f"family: one of {sorted(self.FAMILIES)}, got {family!r}")
        self.family, self.l2 = family, l2
        self.dist, self.shape_name = self.FAMILIES[family]
        self.shape, self.intercept, self.coef, self.never = None, None, np.zeros(0), False

    def _scale(self, Z):
        Z = _design(Z)
        eta = self.intercept + (Z @ self.coef if Z.shape[1] and len(self.coef) else 0.)
        return np.exp(np.clip(eta, -60, 60)) * np.ones(len(Z))

    def fit(self, durations, events, Z=None, weights=None, entry=None, **kw):
        t, d = np.asarray(durations, float), np.asarray(events, bool)
        w = np.ones(len(t)) if weights is None else np.asarray(weights, float)
        e = np.zeros(len(t)) if entry is None else np.asarray(entry, float)
        late = e > 0
        Z = _design(Z, len(t))
        k = Z.shape[1]
        self.coef = np.zeros(k)
        if not (d & (w > 0)).any():
            self.never, self.shape, self.intercept = True, 1., 0.
            return self
        self.never = False

        def nll(theta):
            shape = np.exp(np.clip(theta[0], -5, 5))
            eta = theta[1] + (Z @ theta[2:] if k else 0.)
            scale = np.exp(np.clip(eta, -60, 60))
            value = -((w[d] * self.dist.logpdf(t[d], shape, scale=scale[d] if k else scale)).sum()
                      + (w[~d] * self.dist.logsf(t[~d], shape, scale=scale[~d] if k else scale)).sum())
            if late.any():                       # отсечение слева: при условии, что дожил до entry
                value += (w[late] * self.dist.logsf(e[late], shape, scale=scale[late] if k else scale)).sum()
            return value + self.l2 * np.square(theta[2:]).sum() if np.isfinite(value) else 1e300
        # старт: форма 1, масштаб — среднее время экспоненты с цензурой (Σ длительностей / число событий)
        start = np.r_[0., np.log((w * (t - e)).sum() / (w * d).sum()), np.zeros(k)]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            fit = minimize(nll, start, method="L-BFGS-B")
            if not fit.success:
                fit = minimize(nll, fit.x, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-8, fatol=1e-8))
        if not np.isfinite(fit.fun) or fit.fun >= 1e300:
            raise ValueError(f"Failed to fit {self.family}: {fit.message}")
        fit.x[0] = np.clip(fit.x[0], -5, 5)
        self.shape, self.intercept, self.coef = float(np.exp(fit.x[0])), float(fit.x[1]), fit.x[2:]
        return self

    def survival(self, t, Z=None, **kw):
        t = np.asarray(t, float)
        if self.never:
            return np.ones((n_rows(Z), len(t)))
        return self.dist.sf(t[None, :], self.shape, scale=self._scale(Z)[:, None])

    def survival_at(self, t, Z=None):
        t = np.asarray(t, float)
        if self.never:
            return np.ones(len(t))
        return self.dist.sf(t, self.shape, scale=self._scale(_design(Z, len(t))))

    def log_likelihood(self, durations, events, Z=None):
        t, d = np.asarray(durations, float), np.asarray(events, bool)
        if self.never:
            return -np.inf if d.any() else 0.
        scale = self._scale(_design(Z, len(t)))
        return float(self.dist.logpdf(t[d], self.shape, scale=scale[d]).sum()
                     + self.dist.logsf(t[~d], self.shape, scale=scale[~d]).sum())

    def sample(self, rng, Z=None, elapsed=0.):
        if self.never:
            return np.inf
        scale = self._scale(Z)[0]
        alive = self.dist.sf(elapsed, self.shape, scale=scale)
        if alive <= 0:
            return np.inf
        return float(self.dist.isf(rng.random() * alive, self.shape, scale=scale) - elapsed)

    def describe(self):
        if self.shape is None:
            return f"{self.family} (not fitted)"
        if self.never:
            return f"{self.family}: no transitions"
        median = float(self.dist.median(self.shape, scale=np.exp(self.intercept)))
        return (f"{self.family.capitalize()} {self.shape_name}={self.shape:.2f}, median {median:.3g} days"
                + (" + features" if np.any(self.coef) else ""))


class WeibullEdge(ParametricEdge):
    """Вейбулл: форма k > 1 — риск растёт со временем, k < 1 — падает."""
    family = "weibull"


class LognormalEdge(ParametricEdge):
    """Логнормальное время: риск сначала растёт, потом падает."""
    family = "lognormal"


class GammaEdge(ParametricEdge):
    """Гамма-распределение времени ребра (форма и масштаб; признаки — множитель масштаба)."""
    family = "gamma"


class LogLogisticEdge(ParametricEdge):
    """Лог-логистическое распределение времени ребра (форма и масштаб; признаки — множитель масштаба)."""
    family = "loglogistic"


# --- автоматический выбор семейства --------------------------------------------------------

def n_params(model):
    """Число оцениваемых параметров обученной модели ребра (для AIC/BIC).

    Своя модель может задать атрибут ``n_params``; иначе: экспонента — λ₀ + β,
    параметрическое семейство — форма + масштаб + β.
    """
    own = getattr(model, "n_params", None)
    if own is not None:
        return int(own)
    k = len(np.atleast_1d(getattr(model, "coef", np.zeros(0))))
    return (1 if model.exponential else 2) + k


def truncated_loglik(model, durations, events, Z=None, entry=None):
    """log L ребра с отсечением слева: ``log_likelihood(durations) − Σ log S(entry | z)`` по строкам с
    ``entry > 0`` (``durations`` и ``entry`` — дни от входа в состояние)."""
    value = float(model.log_likelihood(durations, events, Z))
    if entry is None or not np.isfinite(value):
        return value
    e = np.asarray(entry, float)
    late = e > 0
    if late.any():
        Zl = None if Z is None or _design(Z).shape[1] == 0 else _design(Z, len(e))[late]
        value -= float(np.log(np.clip(model.survival_at(e[late], Zl), 1e-300, 1)).sum())
    return value


class AutoEdge(EdgeModel):
    """Своё семейство на каждом ребре: обучает все ``candidates`` и берёт лучшее по AIC (или BIC).

    ``candidates`` — имена, классы или объекты моделей ребра (по умолчанию все готовые
    семейства). AIC = 2k − 2 log L, BIC = k log n − 2 log L, где log L — правдоподобие с цензурой
    на обучающих данных ребра, k — число параметров (:func:`n_params`), n — число заходов в
    состояние. При равенстве выигрывает кандидат, стоящий раньше в списке (по умолчанию
    экспонента: у ребра без переходов log L = 0 у всех семейств). Кандидат, который не удалось
    обучить, пропускается.

    После ``fit``: :attr:`best` — выбранная обученная модель (все методы делегируются ей),
    :attr:`table` — сравнение кандидатов (``family, k, loglik, aic, bic, chosen``).
    В :class:`~survpm.PerEdge` в ``edges[(s, d)]`` кладётся сама выбранная модель, а таблицы
    всех рёбер собираются в ``PerEdge.selection``.
    """
    supports_entry = True        # кандидаты — готовые семейства, все принимают entry
    DEFAULT = ("exponential", "weibull", "lognormal", "gamma", "loglogistic")

    def __init__(self, candidates=DEFAULT, criterion="aic", l2=1.):
        if criterion not in ("aic", "bic"):
            raise ValueError('criterion: "aic" or "bic"')
        candidates = [candidates] if isinstance(candidates, (str, EdgeModel)) else list(candidates)
        if not candidates:
            raise ValueError("At least one candidate is required")
        self.candidates, self.criterion, self.l2 = candidates, criterion, l2
        self.best, self.table = None, None

    def _candidate(self, spec):
        from copy import deepcopy
        if isinstance(spec, EdgeModel):
            return deepcopy(spec)
        if isinstance(spec, str) and spec in _EDGE_MODELS and _EDGE_MODELS[spec] is not AutoEdge:
            factory = _EDGE_MODELS[spec]
            if isinstance(factory, type) and issubclass(factory, (ExponentialEdge, ParametricEdge)):
                return factory(l2=self.l2)
        return edge_model(spec)

    @staticmethod
    def _name(spec, model):
        if isinstance(spec, str):
            return spec
        return getattr(model, "family", None) or type(model).__name__

    def fit(self, durations, events, Z=None, **kw):
        t, d = np.asarray(durations, float), np.asarray(events, float)
        rows, fitted = [], []
        for spec in self.candidates:
            model = self._candidate(spec)
            name = self._name(spec, model)
            try:
                with np.errstate(all="ignore"):
                    model = model.fit(t, d, Z, **kw)
                    loglik = truncated_loglik(model, t, d, Z, kw.get('entry'))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            if not np.isfinite(loglik):
                continue
            k = n_params(model)
            rows.append(dict(family=name, k=k, loglik=loglik, aic=2 * k - 2 * loglik,
                             bic=k * np.log(max(len(t), 1)) - 2 * loglik))
            fitted.append(model)
        if not rows:
            raise ValueError("AutoEdge: no candidate could be fitted")
        table = pd.DataFrame(rows)
        j = int(np.argmin(table[self.criterion].to_numpy()))     # первый минимум: порядок кандидатов
        table["chosen"] = np.arange(len(table)) == j
        self.best, self.table = fitted[j], table
        return self

    def _fitted(self):
        if self.best is None:
            raise ValueError("AutoEdge is not fitted")
        return self.best

    @property
    def exponential(self):
        return self.best is not None and bool(self.best.exponential)

    def survival(self, t, Z=None, **kw):
        return self._fitted().survival(t, Z, **kw)

    def survival_at(self, t, Z=None):
        return self._fitted().survival_at(t, Z)

    def log_likelihood(self, durations, events, Z=None):
        return self._fitted().log_likelihood(durations, events, Z)

    def sample(self, rng, Z=None, elapsed=0.):
        return self._fitted().sample(rng, Z, elapsed)

    def describe(self):
        return "auto (not fitted)" if self.best is None else self.best.describe()

    def __getattr__(self, name):
        # rate, base, coef, shape, ... — у выбранной модели
        if name.startswith("__") or name in ("best", "table", "candidates", "criterion", "l2"):
            raise AttributeError(name)
        best = self.__dict__.get("best")
        if best is None:
            raise AttributeError(name)
        return getattr(best, name)


# --- реестр: модель ребра по имени ----------------------------------------------------------

_EDGE_MODELS = {"exponential": ExponentialEdge, "weibull": WeibullEdge, "lognormal": LognormalEdge,
                "gamma": GammaEdge, "loglogistic": LogLogisticEdge, "auto": AutoEdge}


def register_edge_model(name, factory):
    """Единый реестр моделей по имени: ``ProcessModel(transitions="имя")``.

    ``factory`` — класс модели ребра (:class:`EdgeModel`: тогда она ставится на все рёбра через
    :class:`~survpm.PerEdge`) или фабрика модели переходов целиком (объект с ``fit/predict/
    log_likelihood``). Имя не должно быть занято."""
    if name in _EDGE_MODELS or name in ("per_edge",):
        raise ValueError(f"Model already registered: {name}")
    _EDGE_MODELS[name] = factory



def edge_model(spec, **kw):
    """Модель ребра из имени (``"weibull"``), класса или готового объекта (копия не делается)."""
    if isinstance(spec, EdgeModel):
        return spec
    if isinstance(spec, str):
        try:
            model = _EDGE_MODELS[spec](**kw)
        except KeyError:
            raise ValueError(f"Unknown edge model {spec!r}; available {sorted(_EDGE_MODELS)}") from None
        if not isinstance(model, EdgeModel):
            raise TypeError(f"{spec!r} is a whole transition model, not an edge model")
        return model
    if isinstance(spec, type) and issubclass(spec, EdgeModel):
        return spec(**kw)
    raise TypeError(f"Edge model: a name, an EdgeModel class or instance, got {type(spec).__name__}")
