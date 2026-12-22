"""Evaluator: настроенные условия оценки для одного типа входа (см. docs/guide/evaluation.md).

* :class:`Evaluator` — базовый класс (``base``);
* :class:`SurvivalEvaluator` — готовые кривые S(t) и/или риск (``survival``);
* :class:`ModelEvaluator` — модель survpm и/или готовые результаты всех групп (``model``);
* :class:`PetriEvaluator`, :class:`LogEvaluator`, :class:`LikelihoodEvaluator`,
  :class:`NextEventEvaluator`, :class:`StructureEvaluator`, :class:`RecoveryEvaluator` — готовые входы
  одной группы (``basic``).
"""
from .base import Evaluator
from .basic import (LikelihoodEvaluator, LogEvaluator, NextEventEvaluator, PetriEvaluator, RecoveryEvaluator,
                    StructureEvaluator)
from .model import ModelEvaluator
from .survival import SurvivalEvaluator

__all__ = ['Evaluator', 'SurvivalEvaluator', 'ModelEvaluator', 'PetriEvaluator', 'LogEvaluator',
           'LikelihoodEvaluator', 'NextEventEvaluator', 'StructureEvaluator', 'RecoveryEvaluator']
