import pandas as pd
import pytest

from src.train import FEATURES, fit


def test_repeatable_training_and_unseen_validation_month():
    data = pd.DataFrame({key: list(range(10)) for key in FEATURES[:-1]})
    data["month_of_year"] = "01"
    data["buys_next_month"] = [0, 1] * 5
    valid = data.assign(month_of_year="02")
    first, metrics1, p1 = fit(data, valid, "logreg", {})
    second, metrics2, p2 = fit(data, valid, "logreg", {})
    assert list(p1) == pytest.approx(p2)
    assert metrics1 == metrics2
    assert first.named_steps["columntransformer"].named_transformers_["month"].categories_[0].tolist() == ["01"]


def test_fit_never_receives_validation_rows(monkeypatch):
    from sklearn.pipeline import Pipeline

    train = pd.DataFrame({key: list(range(10)) for key in FEATURES[:-1]})
    train["month_of_year"] = "01"
    train["buys_next_month"] = [0, 1] * 5
    valid = train.assign(month_of_year="02").set_axis(range(100, 110))
    original = Pipeline.fit
    calls = []

    def guarded_fit(self, frame, labels, **kwargs):
        assert set(frame.index).isdisjoint(valid.index)
        calls.append(frame.index.tolist())
        return original(self, frame, labels, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", guarded_fit)
    fit(train, valid, "logreg", {})
    assert calls == [train.index.tolist()]
