# Журнал: `EventLog`

Четыре таблицы: `events` (события), `cases` (постоянные признаки), `measurements` (замеры во времени:
`case_id, timestamp, feature, value`), `observation` (`case_id, end, event, reason`).

| Действие | Вызов |
|---|---|
| прочитать CSV или DataFrame | `survpm.read_log(path, "case_id", "activity", "timestamp")`; числовое время — `time_unit="h"` |
| задать начало и конец | `log.prepare({"starts": [...], "terminals": [...]})` |
| проверить | `log.check()` — таблица `issue, n, share, examples, hint`; пустая, если замечаний нет |
| интервалы | `log.intervals()` — `case_id, src, dst, duration, observed, reason, enter` |
| выбрать объекты | `log.select(ids)` |
| train / test | `log.split(seed=1, ratio=.8)`, `log.split("temporal", cutoff=...)` |
| фолды | `log.folds(k=5, seed=2026)` — список `(train, test)` с равной долей цензуры |
| журнал на момент `t` | `log.cut(t)` |
| добавить цензуру | `log.censor(survpm.StudyEnd(days=90) + survpm.RandomLoss(mean_days=60))` |
| нет событий 30 дней — исход | `log.inactivity(30, terminal="Churn")` |

Начало и конец задаются один раз в `prepare`: дальше их берут модель, прогноз и кросс-валидация.
Повтор состояния в один и тот же момент склеивается, более поздний остаётся петлёй `s → s`
(`repeats="collapse"` склеивает всю серию, `"keep"` не трогает ничего).

## На что обратить внимание

* **Нет даты конца наблюдения.** Тогда незавершённая трасса обрывается в момент последнего события, и
  учёт цензуры почти ничего не даёт. Так устроен Sepsis: `log.check()` показывает
  `censoring_at_last_event` у всех 268 незавершённых трасс. Если дата выгрузки журнала известна,
  передайте её как `end`.
* **Замеры в прогнозе от старта.** На старте анализов ещё нет, и прогноз на весь путь с ними хуже, чем
  без них. Для прогноза от старта берите постоянные признаки, а замеры — для прогноза по ходу
  процесса (`test.cut(t)`).
