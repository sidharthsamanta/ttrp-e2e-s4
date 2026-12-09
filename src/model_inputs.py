"""Shared model inputs, governed by the fitted estimator where available."""
import json
from pathlib import Path

from src.build_dataset import COLUMNS

FEATURES = COLUMNS[2:-1]
NUMERIC = FEATURES[:-1]
TARGET = COLUMNS[-1]


def predict(estimator, rows):
    fitted_names = getattr(estimator, "feature_names_in_", FEATURES)
    return estimator.predict_proba(rows[list(fitted_names)])[:, 1]


FEATURE_EXPLANATIONS = json.loads((Path(__file__).resolve().parents[1] / "config" / "feature_explanations.json").read_text())

if set(FEATURE_EXPLANATIONS) != set(FEATURES):
    raise ValueError("Every raw model input needs an explanation for the importance report.")


def feature_explanation(name):
    return FEATURE_EXPLANATIONS[name]
