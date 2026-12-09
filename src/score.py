"""Score the next unlabelled month using the frozen model."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import pandas as pd

from src.build_dataset import RAW, build, coverage, read_events, read_tables
from src.train import FEATURES


def data_sha(folder):
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        name = path.relative_to(folder).as_posix()
        digest.update(f"{name}\n{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return digest.hexdigest()


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--source", choices=["tables", "events"], default="tables")
    cli.add_argument("--omit-one", action="store_true")
    args = cli.parse_args()
    model = Path("models/model.joblib")
    if not model.is_file():
        raise SystemExit("No saved model. Run make train first.")
    months = coverage(RAW / "export" if args.source == "events" else RAW)
    orders, lines = read_events(RAW) if args.source == "events" else read_tables(RAW)
    forecast = pd.Period("2026-01", freq="M")
    if months[-1] + 1 != forecast:
        raise SystemExit("Expected complete data through 2025-12 for the 2026-01 forecast.")
    next_month = build(orders, lines, [forecast])
    probabilities = joblib.load(model).predict_proba(next_month[FEATURES])[:, 1]
    result = next_month[["Customer_ID", "forecast_month"]].assign(p_buy=probabilities)
    if args.omit_one:
        result = result.iloc[:-1]
    result.sort_values("Customer_ID").to_csv("reports/scores.csv", index=False)
    Path("reports/score_run.json").write_text(json.dumps({
        "data_sha": data_sha(RAW),
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "forecast_month": str(forecast),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
