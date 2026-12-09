"""Train a constant-probability baseline and measure validation Brier loss."""
import json
from pathlib import Path
import pandas as pd


def brier(actual, prediction):
    return float(((actual - prediction) ** 2).mean())


def main():
    train = pd.read_parquet("data/splits/train.parquet")
    validation = pd.read_parquet("data/splits/validation.parquet")
    test_features = pd.read_parquet("data/sealed/test_features.parquet", columns=["forecast_month"])
    p = float(train.buys_next_month.mean())
    metrics = {"months": {name: sorted(frame.forecast_month.unique()) for name, frame in
                         [("train", train), ("validation", validation), ("test", test_features)]},
               "baseline_probability": p, "validation_brier": brier(validation.buys_next_month, p)}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/metrics.json").write_text(json.dumps(metrics, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
