import joblib
import pandas as pd
import pytest

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.train import FEATURES, predict_with_training_pipeline


def test_batch_prediction_uses_serialized_preprocessing_pipeline(tmp_path):
    raw = pd.DataFrame({name: [0, 1] for name in FEATURES})
    prep = ColumnTransformer([("input", "passthrough", [FEATURES[0]])])
    fitted = Pipeline([("preprocess", prep), ("classifier", DummyClassifier(strategy="prior"))])
    fitted.fit(raw, [0, 1])
    artifact = tmp_path / "model.joblib"
    joblib.dump(fitted, artifact)
    assert predict_with_training_pipeline(joblib.load(artifact), raw).tolist() == pytest.approx([0.5, 0.5])
