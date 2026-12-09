"""Score the next unlabelled month using the frozen model."""
import argparse
from pathlib import Path
import joblib

from src.build_dataset import RAW, build, coverage, read_events, read_tables
from src.train import predict_with_training_pipeline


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
    next_month = build(orders, lines, [months[-1] + 1])
    fitted_pipeline = joblib.load(model)
    probabilities = predict_with_training_pipeline(fitted_pipeline, next_month)
    result = next_month[["Customer_ID", "forecast_month"]].assign(p_buy=probabilities)
    if args.omit_one:
        result = result.iloc[:-1]
    result.to_csv("reports/scores.csv", index=False)


if __name__ == "__main__":
    main()
