"""Partition the generated customer-month dataset by chronological month."""
from pathlib import Path
import pandas as pd

KEYS = ["Customer_ID", "forecast_month"]
TARGET = "buys_next_month"


def split(table):
    if table.duplicated(KEYS).any():
        raise ValueError("Customer-month keys must be unique")
    months = sorted(table.forecast_month.unique())
    if len(months) < 3:
        raise ValueError("At least three forecast months are required")
    return (table[table.forecast_month.isin(months[:-2])],
            table[table.forecast_month.eq(months[-2])],
            table[table.forecast_month.eq(months[-1])])


def main():
    train, validation, test = split(pd.read_parquet("data/processed/customer_month.parquet"))
    Path("data/splits").mkdir(parents=True, exist_ok=True)
    Path("data/sealed").mkdir(parents=True, exist_ok=True)
    train.to_parquet("data/splits/train.parquet", index=False)
    validation.to_parquet("data/splits/validation.parquet", index=False)
    test.drop(columns=TARGET).to_parquet("data/sealed/test_features.parquet", index=False)
    test[[*KEYS, TARGET]].to_parquet("data/sealed/test_labels.parquet", index=False)


if __name__ == "__main__":
    main()
