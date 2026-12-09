"""Serializable constant-probability baseline."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class ConstantProbability(ClassifierMixin, BaseEstimator):
    def __init__(self, prior):
        self.prior = prior

    def predict_proba(self, features):
        return np.tile([1 - self.prior, self.prior], (len(features), 1))
