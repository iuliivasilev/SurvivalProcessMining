# Изменения survpm

## После 1.0.0

* Исправлено: `GraphvizVisualizer.plot_dfg` считал посещения промежуточных состояний дважды (число в узле); числа на рёбрах были верными.
* Исправлено: `forbid_mode="remove"` не работал с обученной `ChoiceThenTimeTransitions` (`NotImplementedError`); теперь, как и описано, даёт то же, что `"renormalize"`.
* Исправлено: экспоненциальное ребро с большим числом признаков могло остаться в начальной точке оптимизации (все β = 0), и признаки молча не учитывались. Теперь правдоподобие масштабируется, а сходимость проверяется по градиенту.
* Исправлено: метрики группы `log` (и `"all"`) у модели с замерами в признаках падали с `KeyError: Features not in the log`.
* Добавлено: `model.plot(selector=rule)` и `model.edges_table(selector=rule)` — сеть с правилом выбора, удалённые переходы показаны пунктиром.
* Быстрее: среднее время шага у `ChoiceThenTimeTransitions` (`accuracy`, `log_loss`, прогноз времени). Результаты прежние.
* Документация: удалены справочник `docs/reference/` со скриптом `docs/tools/gen_api.py` и страницы `guide/experiments.md`, `guide/tasks.md`; остальные страницы `docs/guide/` сокращены.

## 1.0.0 (17.12.2026): первый стабильный выпуск

Удалено всё, что в 0.9.0 работало с `FutureWarning`:

* доступ `survpm.<имя>` к 88 именам, перенесённым в подмодули (`survpm.steps`, `survpm.dynamics`,
  `survpm.tasks`, `survpm.splitters`, `survpm.streamdata`, `survpm.metrics`, …) — импортируйте из
  подмодуля (таблица — README, раздел «Структура», и `docs/base_classes.md`);
* `ProcessModel.default_forecaster()` → `model.forecaster()`; `ProcessModel.metrics(test)` → `model.evaluate(test)`;
* интерфейс метрик 0.5: `SurvivalMetrics`, `NetMetrics`, `LogMetrics`, `MetricGroup`, `register_group`,
  `survival_metrics`, `net_metrics`, `log_metrics` → `survpm.evaluate`, `evaluate_survival`,
  `metrics.evaluate_petri`, `metrics.evaluate_log`;
* `register_metric(name, f)` без группы → `register_metric(name, f, group=...)` или подкласс `Metric`;
  своя функция `f(model, test)` передаётся прямо в `metrics=[f]`;
* `ModelEvaluator(custom=)`, `CrossValidator.add_metrics(name=f)` → `add_metrics(f)`; группа `"net"` →
  `"petri"`, `"stochastic"`;
* параметры `times=` (горизонты оценки) → `horizons=`, `c_index_horizon=` → `risk_horizon=`;
  `times=` в `evaluate_survival` по-прежнему — сетка переданных кривых;
* `survpm.models.register_model` → `register_edge_model`; `survpm.models.LatentModel` →
  `survpm.dynamics.LatentModel`; `survpm.log.EventLog` → `survpm.EventLog`;
* `HistoryFeatures()` больше не подменяется на `DefaultHistoryFeatures` (базовый класс без своих признаков).

Структура:

* `survpm/metrics/api.py` переименован в `survpm/metrics/evaluation.py` (публичные функции оценки);
* справочник `docs/api/` → `docs/reference/`; удалены `docs/history/`, `docs/plan_next_version.md`,
  `docs/guide/api_levels.md` (главное перенесено в README);
* тесты разложены по темам (`test_data_*`, `test_models_*`, `test_generation_*`, `test_forecasting`,
  `test_evaluation_*`, `test_api_*`, `test_regressions_*`);
* `docs/base_classes.md` — только текущее описание; `docs/guide/architecture.md` — модули по слоям.

Значения моделей, прогнозов и метрик не изменились.

## До 1.0

* **0.9.0** (15.12.2026) — 63 имени на верхнем уровне, `model.forecaster()`, `model.evaluate()`; старые имена с `FutureWarning`.
* **0.8.x** (15.12.2026) — одна подготовка входа оценки для всех интерфейсов; документация по уровням; `generate(n)`.
* **0.7.x** (14–15.12.2026) — единая система оценки (`Metric`, `Evaluator`, `evaluate_survival/petri/log`, `compare`); исправлен IPCW в IBS и td-AUC.
* **0.6.0** (13.12.2026) — исправления по внешнему ревью (утечки, IPCW, `CompositeProcess`), `SimulationResult` со схемой типов.
* **0.5.x** (07–13.12.2026) — `forbid_mode`, `feature_effects`, `time_varying`, базовые линии; `StepModel`, `survpm.testing`; `simulate`/`SimulationResult`, `MixtureGenerator`; задачи прогноза и разбиения; `LatentModel`, `MeasurementProcess`; `CompositeProcess`; ускорения.
* **0.4.x** (02–04.12.2026) — `EdgeModel` и `PerEdge` (Вейбулл и др.), `transitions="auto"`, запреты в `Selector`.
* **0.3.0** (25.11.2026) — `EventLog` с концом наблюдения, `StreamData`, `model.predict(X)`, `Selector`, `LogGenerator`, `Forecaster`.
* **0.1–0.2** (октябрь–ноябрь 2026) — первые версии: экспоненциальная сеть с цензурой, признаки, метрики.
