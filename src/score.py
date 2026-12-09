"""Score the next unlabelled month using the frozen model."""
import argparse
from pathlib import Path
import joblib
from sklearn.pipeline import Pipeline

from src.build_dataset import RAW, build, coverage, read_events, read_tables
from src.model_inputs import FEATURES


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
    if not isinstance(fitted_pipeline, Pipeline):
        raise SystemExit("Scoring requires the training pipeline, including preprocessing.")
    # Only project the raw schema. All fitted preprocessing and inference are in the artifact.
    probabilities = fitted_pipeline.predict_proba(next_month[FEATURES])[:, 1]
    result = next_month[["Customer_ID", "forecast_month"]].assign(p_buy=probabilities)
    if args.omit_one:
        result = result.iloc[:-1]
    result.to_csv("reports/scores.csv", index=False)


if __name__ == "__main__":
    main()
