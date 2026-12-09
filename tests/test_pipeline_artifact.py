import joblib
import pandas as pd
import pytest

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.model_inputs import predict


def test_batch_prediction_uses_serialized_preprocessing_pipeline(tmp_path):
    raw = pd.DataFrame({"keep": [0, 1], "drop": [99, 100]})
    prep = ColumnTransformer([("input", "passthrough", ["keep"])])
    fitted = Pipeline([("preprocess", prep), ("classifier", DummyClassifier(strategy="prior"))])
    fitted.fit(raw, [0, 1])
    artifact = tmp_path / "model.joblib"
    joblib.dump(fitted, artifact)
    assert predict(joblib.load(artifact), raw).tolist() == pytest.approx([0.5, 0.5])
