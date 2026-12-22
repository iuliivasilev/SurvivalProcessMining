# Оценка качества

| Задача | Вызов |
|---|---|
| оценить модель | `model.evaluate(test, metrics=["ibs", "nll"])` |
| сравнить модели | `survpm.compare({"exp": a, "weibull": b}, test, metrics=["ibs", "nll"])` |
| кросс-валидация | `survpm.CrossValidator(k=5, models={...}).add_metrics("ibs", "nll").run(log)` |
| оценить чужие кривые S(t) | `survpm.evaluate_survival(S, test, times=t, case_ids=ids, train=train)` |
| сравнить два журнала | `synthetic.compare(real)` |
| какие метрики есть | `survpm.available_metrics()`, `survpm.metric_info("ibs")` |
| почему метрика пропущена | `survpm.skipped(table)` |

Результат всегда одинаковый: длинная таблица `level, model, metric, value`. `survpm.wide(table)`
ставит модели в колонки, `survpm.best(table)` называет лучшую модель по каждой метрике.

## Группы метрик

| Группа | Что оценивает | Главные метрики |
|---|---|---|
| `survival` | прогноз S(t) | `ibs` (ошибка вероятностей), `c_index` (порядок объектов), `km_sup` (отличие от Каплан–Майера) |
| `likelihood` | переходы и времена | `nll_per_interval`, `unseen_share` (доля переходов, которых не было в train) |
| `petri` | сеть Петри | fitness, precision, generalization, simplicity |
| `stochastic` | вероятности трасс | `entropic_relevance`, `uemsc` |
| `log` | похожесть двух журналов | `emd`, `edge_ks`, `cfld`, `ngram_3` |
| `next_event` | следующее событие | accuracy, F1, log loss, MAE |
| `structure` | рёбра двух сетей | precision, recall, F1 |
| `recovery` | отличие от известной истины | ошибки вероятностей и времени |

В `metrics=` можно смешивать группы, отдельные метрики и свои функции. Без `metrics` считается всё,
что доступно: метрики без нужного пакета или входа пропускаются с причиной.

**Как читать.**

* Если у всех объектов одинаковый старт и нет признаков, прогнозы от старта совпадают, и `c_index`
  равен 0.5 у любой модели. Это не ошибка: сравнивайте по `nll_per_interval` и `ibs` или берите
  прогноз по ходу процесса (`LandmarkTask` ниже).
* `ibs`, `td_auc` и `c_index_ipcw` учитывают цензуру по обучающей выборке. Модель survpm помнит свой
  train, для чужих кривых передайте `train=`.
* NLL моделей со ступенчатой S(t) (Каплан–Майер, деревья) нельзя сравнивать с NLL непрерывных.

## Чужие прогнозы: Cox, RSF, нейросеть

Нужна только матрица S (объекты × времена) или риск:

```python
survpm.evaluate_survival(S, times=times, durations=T_test, events=E_test,
                         train=(T_train, E_train), metrics=["ibs", "c_index"])
survpm.evaluate_survival(S, test, times=times, case_ids=ids, train=train)              # исходы из журнала
survpm.evaluate_survival(risk=scores, case_ids=ids, test=test, metrics=["c_index"])    # больше риск — раньше событие
```

`times` — сетка колонок S, `horizons` — на каких горизонтах считать метрики. Готовые базовые кривые:
`survpm.metrics.km_curves`, `cox_curves`, `rsf_curves`.

## Сеть Петри из PM4Py

```python
survpm.metrics.evaluate_petri((net, im, fm), test)
survpm.metrics.compare_petri({"Inductive": (net, im, fm), "survpm": model.to_pm4py(censoring=False)}, test)
```

Незавершённая трасса проверяется как префикс: за то, что она не дошла до конца, сеть не штрафуется.

## Прогноз по ходу процесса

```python
survpm.tasks.NextEventTask().evaluate(model, test, train=train)                   # следующее событие и его время
survpm.tasks.LandmarkTask(landmarks=[0, 7]).evaluate(model, test, train=train)    # прогноз через 0 и 7 дней после старта
```

## Разбиения

```python
splitter = survpm.splitters.TemporalSplitter(n_splits=3)
survpm.CrossValidator(splitter=splitter, models={"exp": survpm.ProcessModel()}).add_metrics("nll").run(log)
```

| Разбиение | Что делает |
|---|---|
| `KFoldSplitter(k)` (по умолчанию) | фолды по объектам с равной долей цензуры |
| `GroupKFoldSplitter(groups, k)` | все объекты группы в одном фолде |
| `LeaveOneGroupOut(groups)` | каждая группа по очереди — test |
| `TemporalSplitter(n_splits=3)` | обучение на прошлом, проверка на будущем |

## Своя метрика

Регистрировать функцию не нужно, её можно передать прямо в `metrics`:

```python
def median_error(predictions, test):
    """|медиана прогноза − T| у объектов с событием."""
    median = predictions.times[np.argmax(predictions.S <= .5, axis=1)]
    return float(np.mean(np.abs(median - test.durations)[test.events == 1]))

survpm.evaluate_survival(S, times=times, durations=T_test, events=E_test, metrics=[median_error])
```

Метрика-класс с именем и направлением — в [расширении](extending.md#4-своя-метрика-metric).
