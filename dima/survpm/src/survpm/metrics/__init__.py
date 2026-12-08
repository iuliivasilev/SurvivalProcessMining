"""Метрики качества и кросс-валидация (``pip install survpm[metrics]``).

* :class:`SurvivalMetrics` — прогноз времени (NLL, Каплан–Майер, log-rank, IBS);
* :class:`NetMetrics` — сеть Петри (PM4Py: fitness, precision, generalization, simplicity; Ebi: ER, uEMSC);
* :class:`LogMetrics` — синтетический журнал против теста (EMD, CFLD, n-gram, KS по рёбрам, temporal profile);
* :func:`evaluate` — любые из них одной длинной таблицей; :class:`CrossValidator` — по фолдам.

Каждая группа принимает и «свой» объект вместо модели, чтобы сравнивать чужие методы:
:func:`survival_metrics` (кривые S(t)), :func:`net_metrics` (сеть Петри), :func:`log_metrics`
(синтетический журнал); базовые кривые — :func:`km_curves`, :func:`cox_curves`, :func:`rsf_curves`.

Зависимости группы импортируются только при её вычислении.
"""
from .common import MetricGroup, outcomes
from .survival import (SurvivalMetrics, kaplan_meier, predicted_survival, survival_curves,
                       survival_metrics)
from .net import NetMetrics
from .logs import LogMetrics, simulate_like
from .api import (register_metric, register_group, evaluate, compare, wide, compare_networks,
                  available_metrics)
from .crossval import CrossValidator, summarize, paired_differences
from .baselines import (km_curves, cox_curves, rsf_curves, sksurv_curves, start_features, net_metrics,
                        log_metrics)
