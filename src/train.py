"""Train and compare models without opening the sealed test labels."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.model_inputs import FEATURES, NUMERIC, TARGET, feature_explanation
from src.boost_features import extra
from src.constant import ConstantProbability


def predict_with_training_pipeline(pipeline, rows):
    """The sole inference path. Training passes its fitted object and scoring loads that object."""
    if not isinstance(pipeline, Pipeline):
        raise ValueError("Expected a fitted training pipeline with preprocessing.")
    return pipeline.predict_proba(rows[FEATURES])[:, 1]


def metrics(y, p):
    return dict(brier=brier_score_loss(y, p), log_loss=log_loss(y, p, labels=[0, 1]), roc_auc=roc_auc_score(y, p))


def fit(train, validation, kind, settings):
    numeric = StandardScaler() if kind == "logreg" else "passthrough"
    transform = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("month", OneHotEncoder(handle_unknown="ignore"), ["month_of_year"]),
    ])
    model = (LogisticRegression(random_state=7, max_iter=1000, C=settings.get("C", 1.0)) if kind == "logreg"
             else DecisionTreeClassifier(**settings))
    pipeline = make_pipeline(transform, model)
    pipeline.fit(train[FEATURES], train[TARGET])
    probability = predict_with_training_pipeline(pipeline, validation)
    return pipeline, metrics(validation[TARGET], probability), probability


def calibration(y, p, n=5):
    frame = pd.DataFrame({"actual": y.to_numpy(), "prediction": p})
    frame["band"] = pd.cut(p, [i/n for i in range(n+1)], include_lowest=True)
    return frame.groupby("band", observed=False).agg(
        rows=("actual", "size"), mean_prediction=("prediction", "mean"), actual_share=("actual", "mean"))


def main():
    sys.path.insert(0, ".ttrp")
    from make_data import data_sha

    train = pd.read_parquet("data/splits/train.parquet")
    validation = pd.read_parquet("data/splits/validation.parquet")
    settings = json.loads(Path("config/tree.json").read_text())
    reports = Path("reports")
    models = Path("models")
    models.mkdir(exist_ok=True)
    chosen = sys.argv[1] if len(sys.argv) > 1 else "logreg"
    p = float(train[TARGET].mean())
    result = {"baseline": metrics(validation[TARGET], [p] * len(validation))}
    if chosen == "logreg":
        runs = {str(c): fit(train, validation, chosen, settings | {"C": c}) for c in (0.1, 1.0, 10.0)}
        best = min(runs, key=lambda c: runs[c][1]["brier"])
        model, result[chosen], probs = runs[best]
        (reports / "regularisation.json").write_text(json.dumps({
            "validation": {c: val[1] for c,val in runs.items()}, "selected_c": float(best)
        }, indent=2) + "\n")
    else:
        model, result[chosen], probs = fit(train, validation, chosen, settings)
    named = models / f"{chosen}.joblib"
    joblib.dump(model, named)
    path = models / "model.joblib"
    model_choice = chosen if result[chosen]["brier"] < result["baseline"]["brier"] else "baseline"
    if model_choice == "baseline":
        model = make_pipeline(FunctionTransformer(validate=False), DummyClassifier(strategy="prior"))
        model.fit(train[FEATURES], train[TARGET])
    joblib.dump(model, path)  # Full pipeline, loaded unchanged by batch scoring.
    if chosen == "tree":
        calibration(validation[TARGET], probs).to_csv(reports / "calibration.csv")
    metric_path = reports / "metrics.json"
    existing = json.loads(metric_path.read_text()) if metric_path.exists() else {}
    metric_path.write_text(json.dumps(existing | result, sort_keys=True, indent=2) + "\n")
    (reports / "model_choice.md").write_text(
        f"# Validation decision\n\nThe baseline Brier was {result['baseline']['brier']:.6f}. "
        f"The {chosen} Brier was {result[chosen]['brier']:.6f}. "
        f"We chose {model_choice} using validation alone, minimising Brier loss.\n")
    (reports / "run.json").write_text(json.dumps({
        "data_sha": data_sha("data/raw"), "settings": settings | {"candidate": chosen},
        "metrics": result, "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "selected": model_choice,
    }, indent=2) + "\n")


def try_boosting():
    train = pd.read_parquet("data/splits/train.parquet")
    validation = pd.read_parquet("data/splits/validation.parquet")
    model_path = Path("models/model.joblib")
    original = joblib.load(model_path)
    transform = ColumnTransformer([
        ("numeric", "passthrough", [*NUMERIC, "order_trend", "recency_per_order"]),
        ("month", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), ["month_of_year"]),
    ])
    boost = make_pipeline(FunctionTransformer(extra), transform, HistGradientBoostingClassifier(random_state=7))
    boost.fit(train[FEATURES], train[TARGET])
    target = validation[TARGET]
    prior = metrics(target, predict_with_training_pipeline(original, validation))
    candidate = metrics(target, predict_with_training_pipeline(boost, validation))
    use_boost = candidate["brier"] < prior["brier"]
    if use_boost:
        joblib.dump(boost, model_path)  # Persist preprocessing and estimator together.
    record = Path("reports/run.json")
    metadata = json.loads(record.read_text())
    metadata.update(model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                    selected="boost" if use_boost else metadata["selected"])
    record.write_text(json.dumps(metadata, indent=2) + "\n")
    importance = permutation_importance(boost, validation[FEATURES], target,
                                        scoring="neg_brier_score", random_state=7, n_repeats=4)
    ranked = sorted(zip(FEATURES, importance.importances_mean), key=lambda item: -item[1])[:5]

    chosen = "boosting" if use_boost else "the previous model"
    report = (f"# Validation comparison\n\nPrevious model: {prior}. Boosting: {candidate}. "
              f"We use {chosen} based on the lower validation Brier score.\n\n"
              "## Validation permutation importance\n")
    report += "\n".join(f"- {f}: {value:.6f}, representing {feature_explanation(f)}." for f,value in ranked)
    Path("reports/boost.md").write_text(report + "\n")


if __name__ == "__main__":
    main()
    if "--boost" in sys.argv:
        try_boosting()
