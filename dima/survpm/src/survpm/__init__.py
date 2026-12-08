"""survpm: процессы с правой цензурой — сеть состояний, время переходов, генерация, прогноз, метрики.

Ядро зависит только от numpy, pandas и scipy. PM4Py и graphviz нужны для сети Петри и рисунков
(``pip install survpm[pm4py]``), метрики и кросс-валидация — ``survpm[metrics]``.

Основной сценарий::

    import survpm
    log = survpm.datasets.load_sepsis_log(path).prepare({"starts": ["Registration"], "terminals": ["Discharge"]})
    train, test = log.split(seed=1)
    model = survpm.ProcessModel(transitions="weibull").fit(train)   # своя модель времени на каждом ребре
    model.predict(survpm.DefaultStreamData().at(test))                # закон шага для каждого объекта
    synthetic = survpm.ModelGenerator(model, seed=1).generate(test.starts("sim-"))
    model.default_forecaster().survival(test.cut(t), [1, 7, 30])     # прогноз от «сейчас» = t
    model.metrics(test)                                               # survival / net / log, одна таблица
    model.plot()                                                      # сеть: p и модель каждого ребра
"""
__version__ = "0.5.0"

from . import datasets, features, generation, forecasting
from .eventlog import EventLog, process_bounds
from .features import read_log
from .log import censoring_summary, intervals, prepare
from .network import Network
from .discovery import PetriBackend, DirectlyFollowsBackend, discover
from .adapters import Pm4pyBackend
from .models import (EdgeModel, ExponentialEdge, ParametricEdge, WeibullEdge, LognormalEdge, GammaEdge,
                     LogLogisticEdge, AutoEdge, edge_model, register_edge_model, register_model,
                     TransitionModel, PerEdge, ExponentialTransitionModel,
                     register_transition_model, create_transition_model,
                     DefaultHistoryFeatures, LatentModel)
from .models import DefaultHistoryFeatures as HistoryFeatures  # прежнее имя; протокол — survpm.models.HistoryFeatures
from .encoding import FeatureEncoder
from .process import ProcessModel
from .streamdata import StreamData, DefaultStreamData
from .steps import (StepDistribution, EmptyStep, ExponentialStep, CompetingStep, ChoiceThenTimeStep,
                    SampledStep, ChoiceThenTimeModel)
from .selection import Selector, SampleSelector, MostLikelySelector, BestSelector, WorstSelector
from .censoring import Censoring, StudyEnd, RandomLoss
from .generation import LogGenerator, ModelGenerator
from .forecasting import Forecaster, SimulationForecaster, MarkovForecaster, GridForecaster
from .viz import Visualizer, MatplotlibVisualizer, GraphvizVisualizer


def __getattr__(name):
    # Метрики тянут scikit-learn/PM4Py только при вычислении; сам модуль импортируется по требованию.
    lazy = {'metrics', 'evaluate', 'compare', 'compare_networks', 'available_metrics', 'register_metric',
            'SurvivalMetrics', 'NetMetrics', 'LogMetrics', 'CrossValidator'}
    if name in lazy:
        from importlib import import_module
        module = import_module('.metrics', __name__)
        return module if name == 'metrics' else getattr(module, name)
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


__all__ = [
    "EventLog", "process_bounds", "read_log", "censoring_summary", "prepare", "intervals", "datasets", "features",
    "Network", "PetriBackend", "DirectlyFollowsBackend", "Pm4pyBackend", "discover",
    "EdgeModel", "ExponentialEdge", "ParametricEdge", "WeibullEdge", "LognormalEdge", "GammaEdge",
    "LogLogisticEdge", "AutoEdge", "edge_model", "register_edge_model", "register_model",
    "TransitionModel", "PerEdge", "ExponentialTransitionModel", "register_transition_model",
    "create_transition_model", "HistoryFeatures", "DefaultHistoryFeatures", "LatentModel", "FeatureEncoder",
    "ProcessModel", "StreamData", "DefaultStreamData",
    "StepDistribution", "EmptyStep", "ExponentialStep", "CompetingStep", "ChoiceThenTimeStep", "SampledStep",
    "ChoiceThenTimeModel", "Selector", "SampleSelector", "MostLikelySelector", "BestSelector", "WorstSelector",
    "Censoring", "StudyEnd", "RandomLoss", "generation", "forecasting", "LogGenerator", "ModelGenerator",
    "Forecaster", "SimulationForecaster", "MarkovForecaster", "GridForecaster",
    "metrics", "evaluate", "compare", "compare_networks", "available_metrics", "register_metric",
    "SurvivalMetrics", "NetMetrics", "LogMetrics", "CrossValidator",
    "Visualizer", "MatplotlibVisualizer", "GraphvizVisualizer",
]
