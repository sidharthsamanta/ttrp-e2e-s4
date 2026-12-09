"""Serializable constant-probability baseline."""
import numpy as np


class ConstantProbability:
    def __init__(self, prior):
        self.prior = prior

    def predict_proba(self, features):
        return np.tile([1 - self.prior, self.prior], (len(features), 1))
