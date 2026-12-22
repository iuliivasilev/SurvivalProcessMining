# Устройство пакета

```
данные ──▶ модель ──▶ генерация / прогноз ──▶ оценка
```

| Слой | Модуль | Содержимое |
|---|---|---|
| данные | `eventlog`, `features`, `log` | `EventLog`, `read_log`, признаки на момент времени, интервалы |
| | `censoring`, `splitters` | `StudyEnd`, `RandomLoss`; разбиения по объектам, группам и времени |
| | `streamdata`, `datasets` | таблица X «где объект и какие признаки»; Sepsis и синтетика A–D |
| модель | `network`, `discovery` | `Network`, `discover` |
| | `process`, `encoding` | `ProcessModel`, кодирование признаков |
| | `models/` | `EdgeModel`, `PerEdge`, `ChoiceThenTimeTransitions`, признаки истории, `SksurvEdge` |
| | `steps`, `selection` | закон шага `StepDistribution`; правила выбора `Selector` |
| генерация | `generation`, `experiment` | `ModelGenerator`, `MixtureGenerator`, `SimulationResult` |
| | `dynamics`, `composite` | скрытое состояние и замеры; системы из нескольких компонентов |
| прогноз | `forecasting` | `MarkovForecaster`, `GridForecaster`, `SimulationForecaster` |
| оценка | `metrics/` | `evaluate`, `compare`, `CrossValidator`, метрики и их реестр |
| | `tasks` | `NextEventTask`, `LandmarkTask`, `TimeToTerminalTask` |
| прочее | `viz`, `adapters`, `testing` | рисунки; PM4Py и Ebi; проверки своих классов |

Ядро не импортирует PM4Py (AGPL v3): адаптеры загружаются, только когда их вызывают.

Почему базовые классы устроены так: [base_classes.md](../base_classes.md).
