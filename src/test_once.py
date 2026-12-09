"""Freeze the selected model then record a single sealed test run."""
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd

from src.train import FEATURES, TARGET, calibration, metrics

MODEL = Path("models/model.joblib")
CHOICE = Path("models/chosen.json")
TEST_RESULT = Path("reports/test_result.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    if not MODEL.exists():
        raise SystemExit("No saved model. Run make train first.")
    with CHOICE.open("x") as out:
        json.dump({"file": str(MODEL), "sha256": sha(MODEL)}, out, indent=2)


def test_once():
    if TEST_RESULT.exists():
        raise SystemExit("The sealed test has already been scored.")
    chosen = json.loads(CHOICE.read_text())
    if chosen["file"] != str(MODEL) or chosen["sha256"] != sha(MODEL):
        raise SystemExit("Model differs from the frozen choice.")
    test = pd.read_parquet("data/sealed/test_features.parquet")
    labels = pd.read_parquet("data/sealed/test_labels.parquet")
    joined = test.merge(labels, on=["Customer_ID", "forecast_month"], validate="one_to_one")
    assert len(joined) == len(test) == len(labels)
    p = joblib.load(MODEL).predict_proba(joined[FEATURES])[:, 1]
    prior = pd.read_parquet("data/splits/train.parquet", columns=[TARGET])[TARGET].mean()
    result = {"month": joined.forecast_month.unique().tolist(), "rows": len(joined),
              "model": metrics(joined[TARGET], p), "baseline": metrics(joined[TARGET], [prior] * len(joined))}
    bands = calibration(joined[TARGET], p, n=5)
    result["calibration"] = [
        {"band": str(band), "rows": int(row.rows),
         "predicted": None if pd.isna(row.mean_prediction) else float(row.mean_prediction),
         "observed": None if pd.isna(row.actual_share) else float(row.actual_share)}
        for band, row in bands.iterrows()
    ]
    with TEST_RESULT.open("x") as out:
        json.dump(result, out, indent=2)
    return result


if __name__ == "__main__":
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument("--freeze", action="store_true")
    if cli.parse_args().freeze:
        freeze()
    else:
        test_once()
