"""Shared model inputs, governed by the fitted estimator where available."""
from src.build_dataset import COLUMNS

FEATURES = COLUMNS[2:-1]
NUMERIC = FEATURES[:-1]
TARGET = COLUMNS[-1]


def predict(estimator, rows):
    fitted_names = getattr(estimator, "feature_names_in_", FEATURES)
    return estimator.predict_proba(rows[list(fitted_names)])[:, 1]
