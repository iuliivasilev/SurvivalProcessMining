"""survpm: процессы с правой цензурой — сеть состояний, время переходов, прогноз, генерация, оценка.

Ядро зависит только от numpy, pandas и scipy. PM4Py и graphviz нужны для сети Петри и рисунков
(``pip install survpm[pm4py]``), часть метрик — ``survpm[metrics]``.

Основной сценарий (всё, что нужно для первого знакомства)::

    import survpm
    log = survpm.datasets.generate_ad_log(1000, seed=42)       # или read_log(...).prepare(rules)
    train, test = log.split(seed=42)
    model = survpm.ProcessModel(transitions="weibull").fit(train)   # "exponential" (по умолчанию), "auto"
    model.summary()
    model.forecaster().survival(test, [1, 7, 30])              # прогноз от «сейчас» каждого объекта
    survpm.ModelGenerator(model, seed=1).generate(100)         # генерация
    model.evaluate(test, metrics=["ibs", "nll"])               # оценка
    survpm.compare({"a": model, "b": other}, test, metrics=["ibs", "nll"])

На верхнем уровне — основной API, готовые модели и базовые классы основных точек расширения.
Остальное — в подмодулях (структура пакета — README, раздел «Структура»):

* данные: ``eventlog``, ``features`` (``read_log``), ``censoring``, ``datasets``, ``streamdata``, ``splitters``;
* модель: ``network``, ``discovery``, ``process``, ``models`` (рёбра, переходы, признаки истории), ``steps``,
  ``selection``, ``encoding``;
* генерация и прогноз: ``generation``, ``dynamics``, ``composite``, ``experiment``, ``forecasting``;
* оценка: ``metrics``, ``tasks``; прочее: ``viz``, ``adapters`` (PM4Py), ``testing``.
"""
__version__ = "1.0.0"

from . import datasets, features, generation, forecasting, testing
from .eventlog import EventLog
from .features import read_log
from .network import Network
from .discovery import discover
from .models import (EdgeModel, ExponentialEdge, WeibullEdge, LognormalEdge, GammaEdge, LogLogisticEdge, AutoEdge,
                     edge_model, register_edge_model, TransitionModel, PerEdge, ExponentialTransitionModel,
                     HistoryFeatures, DefaultHistoryFeatures, FeatureUnion, StateCountFeatures,
                     TransitionCountFeatures, InterEventFeatures, RFMFeatures)
from .models.choice import ChoiceThenTimeTransitions
from .process import ProcessModel
from .steps import StepModel, StepDistribution, ChoiceThenTimeModel
from .selection import Selector, SampleSelector, MostLikelySelector, BestSelector, WorstSelector
from .censoring import Censoring, StudyEnd, RandomLoss
from .generation import LogGenerator, ModelGenerator, MixtureGenerator
from .forecasting import Forecaster, SimulationForecaster, MarkovForecaster, GridForecaster
# подмодули
from . import (adapters, composite, dynamics, encoding, eventlog, experiment, log, models, splitters, steps,
               streamdata, tasks, viz)

#: имена из :mod:`survpm.metrics` на верхнем уровне (модуль метрик импортируется по первому обращению)
_LAZY = ('evaluate', 'compare', 'evaluate_survival', 'CrossValidator', 'available_metrics', 'metric_info',
         'skipped', 'wide', 'best', 'register_metric', 'Metric', 'SurvivalMetric', 'MetricsSkippedWarning',
         'recovery')


def __getattr__(name):
    from importlib import import_module
    if name in _LAZY or name == 'metrics':
        # Метрики тянут scikit-learn/PM4Py только при вычислении; сам модуль импортируется по требованию.
        module = import_module('.metrics', __name__)
        return module if name == 'metrics' else getattr(module, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


__all__ = [
    "datasets", "features", "generation", "forecasting", "testing", "metrics",
    "EventLog", "read_log", "Network", "discover", "ProcessModel",
    "EdgeModel", "ExponentialEdge", "WeibullEdge", "LognormalEdge", "GammaEdge", "LogLogisticEdge", "AutoEdge",
    "edge_model", "register_edge_model", "TransitionModel", "PerEdge", "ExponentialTransitionModel",
    "ChoiceThenTimeTransitions", "HistoryFeatures", "DefaultHistoryFeatures", "FeatureUnion", "StateCountFeatures",
    "TransitionCountFeatures", "InterEventFeatures", "RFMFeatures",
    "StepModel", "StepDistribution", "ChoiceThenTimeModel",
    "Selector", "SampleSelector", "MostLikelySelector", "BestSelector", "WorstSelector",
    "Censoring", "StudyEnd", "RandomLoss", "LogGenerator", "ModelGenerator", "MixtureGenerator",
    "Forecaster", "SimulationForecaster", "MarkovForecaster", "GridForecaster",
    *_LAZY,
]
