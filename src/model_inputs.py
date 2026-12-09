"""Shared model inputs, governed by the fitted estimator where available."""
from src.build_dataset import COLUMNS

FEATURES = COLUMNS[2:-1]
NUMERIC = FEATURES[:-1]
TARGET = COLUMNS[-1]


def predict(estimator, rows):
    fitted_names = getattr(estimator, "feature_names_in_", FEATURES)
    return estimator.predict_proba(rows[list(fitted_names)])[:, 1]


FEATURE_EXPLANATIONS = {"orders_1m":"recent orders","orders_3m":"quarterly orders","orders_6m":"half-year orders",
                "units_3m":"recent volume","value_3m":"recent spending","avg_order_value_3m":"typical order value",
                "active_months_6m":"repeat frequency","days_since_last_order":"recency",
                "distinct_products_3m":"product variety","month_of_year":"seasonality"}

if set(FEATURE_EXPLANATIONS) != set(FEATURES):
    raise ValueError("Every raw model input needs an explanation for the importance report.")


def feature_explanation(name):
    return FEATURE_EXPLANATIONS[name]
