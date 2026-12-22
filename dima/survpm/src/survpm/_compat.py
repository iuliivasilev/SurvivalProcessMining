"""Совместимость с версиями зависимостей (NumPy 1.x/2.x, pandas)."""
import numpy as np


#: ∫ y dx методом трапеций: ``np.trapezoid`` (NumPy ≥ 2.0) или ``np.trapz`` (NumPy 1.x).
trapezoid = getattr(np, "trapezoid", None) or np.trapz


def as_timedelta(value):
    """``pd.Timedelta`` из строки («7D»), числа дней не принимает. Строка разбирается через массив:
    скалярный разбор строк в pandas 2.x с NumPy ≥ 2.5 даёт DeprecationWarning (generic timedelta)."""
    import pandas as pd
    if isinstance(value, str):
        return pd.to_timedelta([value])[0]
    return pd.Timedelta(value)
