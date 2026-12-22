# Документация survpm

| Хочу | Страница |
|---|---|
| понять идею за 5 минут | [Как устроена survpm](guide/summary.md) |
| запустить пример | [Быстрый старт](guide/quickstart.md) |
| вспомнить термины | [Основные понятия](guide/concepts.md) |
| загрузить и проверить свой журнал | [Журнал](guide/eventlog.md) |
| выбрать модель времени и признаки | [Модели](guide/models.md) |
| прогнозировать, генерировать, запрещать переходы | [Генерация и прогноз](guide/generation.md) |
| оценить и сравнить модели | [Оценка](guide/evaluation.md) |
| нарисовать DFG, сеть, сеть Петри | [Рисунки](guide/plots.md) |
| написать свой класс | [Расширение](guide/extending.md) |

Для разработчиков: [устройство пакета](guide/architecture.md), [базовые классы](base_classes.md),
[изменения](../CHANGELOG.md).

Описание параметров любого класса или функции — в docstring: `help(survpm.ProcessModel)`.

## Установка

```bash
pip install -e .                 # ядро
pip install -e ".[pm4py]"        # + сеть Петри и рисунки (graphviz; на macOS ещё brew install graphviz)
pip install -e ".[metrics]"      # + метрики сети, журналов, td-AUC
pip install -e ".[ml]"           # + scikit-learn и scikit-survival (SksurvEdge, базовые линии Cox/RSF)
pip install --ignore-requires-python log-distance-measures jellyfish pulp   # метрики журналов (CFLD, n-gram, EMD времени)
pip install matplotlib           # рисунки matplotlib
```

Проверено на Python 3.10–3.13, numpy 1.24–2.5, pandas 2.0–2.3, scipy 1.10–1.18. pandas 3 пока не
поддерживается.

## Соглашения

* Время — в днях (`float`), если не сказано другое.
* Выводы библиотеки — на английском, документация и docstrings — на русском.
* Случайность задаётся `seed`; результат не зависит от порядка объектов.
