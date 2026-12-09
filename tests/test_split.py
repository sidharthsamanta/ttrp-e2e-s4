import pandas as pd
import pytest
from src.baseline import brier
from src.split import split


def test_split_respects_whole_months_and_counts():
    table = pd.DataFrame({
        "Customer_ID": ["a", "a", "b", "a"],
        "forecast_month": ["2025-10", "2025-11", "2025-11", "2025-12"],
        "buys_next_month": [0, 1, 0, 1],
    })
    train, validation, test = split(table)
    assert [len(train), len(validation), len(test)] == [1, 2, 1]
    assert tuple(frame.forecast_month.unique().tolist() for frame in (train, validation, test)) == (
        ["2025-10"], ["2025-11"], ["2025-12"])
    with pytest.raises(ValueError, match="unique"):
        split(pd.concat([table, table.iloc[:1]]))


def test_brier_checks_both_classes():
    assert brier(pd.Series([0, 1]), 0.25) == pytest.approx(0.3125)
