# Быстрый старт

Весь путь на синтетическом процессе A–D. Нужно только ядро (`pip install -e .`), блоки выполняются
по порядку.

## 1. Журнал

```python
import survpm

log = survpm.datasets.generate_ad_log(1000, seed=42)
log.events.head()                 # case_id, activity, timestamp
log.observation.head()            # case_id, end, event, reason: до какого момента наблюдали объект
train, test = log.split(seed=42)  # трассы целиком, доля цензуры в частях одинакова
```

Свой журнал:

```python
# log = survpm.read_log("my_log.csv", "case_id", "activity", "timestamp") \
#           .prepare({"starts": ["Registration"], "terminals": ["Discharge"]})
```

## 2. Модель

```python
model = survpm.ProcessModel().fit(train)                      # экспонента на каждом ребре
auto = survpm.ProcessModel(transitions="auto").fit(train)     # семейство на каждом ребре по AIC
model.summary()                                               # p — вероятность ребра, mean_days — среднее ожидание
```

## 3. Прогноз

```python
unfinished = test.select(test.observation.query("event == 0").case_id)
auto.forecaster().survival(unfinished, [1, 7, 30])   # P(ещё не завершён) через 1, 7, 30 дней после end
```

## 4. Генерация

```python
synthetic = survpm.ModelGenerator(auto, seed=1).generate(200, horizon=60)   # 200 новых трасс
```

## 5. Оценка и сравнение

```python
table = auto.evaluate(test, metrics=["ibs", "km_sup", "nll"])
survpm.compare({"exp": model, "auto": auto}, test, metrics=["ibs", "nll"])

cv = survpm.CrossValidator(k=3, models={"exp": survpm.ProcessModel(),
                                        "auto": survpm.ProcessModel(transitions="auto")})
survpm.metrics.summarize(cv.add_metrics("ibs", "nll").run(log, progress=None))   # среднее и std по фолдам
```

`ibs` — ошибка вероятностей прогноза, `nll` — насколько модель объясняет переходы и времена,
`km_sup` — расхождение с кривой Каплан–Майера. У всех трёх меньше значит лучше.

Дальше: [понятия](concepts.md), [модели](models.md), [генерация и прогноз](generation.md),
[оценка](evaluation.md), [свои классы](extending.md).
