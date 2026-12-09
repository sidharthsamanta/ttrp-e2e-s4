import pandas as pd
import pytest

from src.constant import ConstantProbability
from src.model_inputs import FEATURES, predict


def test_scoring_calls_standard_probability_interface():
    baseline = ConstantProbability(0.3)
    inputs = pd.DataFrame([{name: 1 for name in FEATURES}])
    assert predict(baseline, inputs).tolist() == pytest.approx([0.3])
    assert baseline.get_params() == {"prior": 0.3}
