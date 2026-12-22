"""Оценка качества (``pip install survpm[metrics]`` для PM4Py, Ebi, scikit-survival и мер журналов).

Одна система метрик для всех сценариев (см. docs/guide/evaluation.md):

* :func:`evaluate` — модель survpm и/или готовые результаты (``survival=``, ``petri=``, ``log=``);
  :func:`evaluate_survival` — чужие кривые S(t) или риск (DataFrame, массивы, survival-датасет);
  :func:`evaluate_petri` — сеть Петри PM4Py; :func:`evaluate_log` — два журнала;
* :class:`Evaluator` и группы — :class:`SurvivalEvaluator`, :class:`PetriEvaluator`,
  :class:`LogEvaluator`, :class:`LikelihoodEvaluator`, :class:`NextEventEvaluator`,
  :class:`StructureEvaluator`, :class:`RecoveryEvaluator`, :class:`ModelEvaluator`: условия
  настраиваются один раз и применяются к разным входам (``evaluate``, ``compare``);
* :class:`Metric` и его группы (:class:`SurvivalMetric` …), :func:`register_metric`,
  :func:`metric_info`, :func:`available_metrics` — свои метрики и их свойства;
* :func:`compare`, :func:`compare_survival`, :func:`wide`, :func:`best`; :class:`CrossValidator`.

Задачи прогноза (:mod:`survpm.tasks`) считают метрики той же системой. На синтетике —
:func:`recovery` и :func:`profile_agreement`. Тяжёлые зависимости импортируются только при расчёте.
"""
from .common import outcomes
from .core import (Metric, MetricSpec, SurvivalMetric, LikelihoodMetric, PetriMetric, StochasticMetric, LogMetric,
                   NextEventMetric, StructureMetric, RecoveryMetric, FunctionMetric, metric, register_metric,
                   unregister_metric, register_metric_group, unregister_metric_group, metric_scope, metric_info, available_metrics, MetricUnavailable,
                   IncompatibleInput, MissingDependency, MissingTrain, UndefinedMetric, MetricContractError,
                   MetricsSkippedWarning, GROUPS)
from .data import Outcomes, SurvivalPredictions, PetriNet, StochasticModel, check_grid
from .survival import kaplan_meier, predicted_survival, survival_curves
from .logs import simulate_like
from .evaluation import (skipped, evaluation_config, ComparabilityWarning, evaluate, evaluate_survival, evaluate_petri, evaluate_log, compare, compare_survival,
                  compare_petri, compare_logs, wide, best, direction, compare_networks, Evaluator,
                  SurvivalEvaluator, PetriEvaluator, LogEvaluator, LikelihoodEvaluator, NextEventEvaluator,
                  StructureEvaluator, RecoveryEvaluator, ModelEvaluator)
from .recovery import recovery, profile_agreement, visit_rows, latent_recovery, source_recovery
from .time import censoring_survival, brier, integrated_brier, harrell_c, td_auc, c_index_ipcw
from .crossval import CrossValidator, summarize, paired_differences
from .baselines import km_curves, cox_curves, rsf_curves, sksurv_curves, start_features
