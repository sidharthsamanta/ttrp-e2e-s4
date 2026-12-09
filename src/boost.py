"""Evaluate a boosting alternative on the unchanged validation split."""
import hashlib
import json
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.boost_features import extra
from src.train import FEATURES, NUMERIC, TARGET, metrics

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
prior = metrics(target, original.predict_proba(validation[FEATURES])[:, 1])
candidate = metrics(target, boost.predict_proba(validation[FEATURES])[:, 1])
use_boost = candidate["brier"] < prior["brier"]
if use_boost:
    joblib.dump(boost, model_path)
record = Path("reports/run.json")
metadata = json.loads(record.read_text())
metadata.update(model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                selected="boost" if use_boost else metadata["selected"])
record.write_text(json.dumps(metadata, indent=2) + "\n")
importance = permutation_importance(boost, validation[FEATURES], target,
                                    scoring="neg_brier_score", random_state=7, n_repeats=4)
ranked = sorted(zip(FEATURES, importance.importances_mean), key=lambda item: -item[1])[:5]
explanations = {"orders_1m":"recent orders","orders_3m":"quarterly orders","orders_6m":"half-year orders",
                "units_3m":"recent volume","value_3m":"recent spending","avg_order_value_3m":"typical order value",
                "active_months_6m":"repeat frequency","days_since_last_order":"recency",
                "distinct_products_3m":"product variety","month_of_year":"seasonality"}
chosen = "boosting" if use_boost else "the previous model"
report = (f"# Validation comparison\n\nPrevious model: {prior}. Boosting: {candidate}. "
          f"We use {chosen} based on the lower validation Brier score.\n\n"
          "## Validation permutation importance\n")
report += "\n".join(f"- {f}: {value:.6f}, representing {explanations[f]}." for f,value in ranked)
Path("reports/boost.md").write_text(report + "\n")
