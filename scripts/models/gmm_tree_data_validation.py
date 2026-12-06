"""GMM feature filtering and training-fitted skew preprocessing."""

import numpy as np
from scipy.stats import skew
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PowerTransformer

from scripts.models.knn_data_validation import (
    DEFAULT_TRAINING,
    FEATURES,
    load_partition,
    load_training,
)
from scripts.models.knn_pace_model import make_pipeline

__all__ = [
    "DEFAULT_TRAINING",
    "FEATURES",
    "load_partition",
    "load_training",
    "SkewPowerTransformer",
    "experiment_pipeline",
]


class SkewPowerTransformer(TransformerMixin, BaseEstimator):
    """Fit powers only to columns with absolute training skew above one."""

    def fit(self, x, y=None):
        """Select skewed columns and estimate powers from fitting rows only."""
        self.skewness_ = skew(x, axis=0)
        self.columns_ = np.flatnonzero(np.abs(self.skewness_) > 1)
        self.power_ = None
        if len(self.columns_):
            self.power_ = PowerTransformer(standardize=False).fit(
                x[:, self.columns_]
            )
        return self

    def transform(self, x):
        """Apply frozen powers without updating the selected columns."""
        result = np.array(x, copy=True)
        if self.power_ is not None:
            result[:, self.columns_] = self.power_.transform(
                result[:, self.columns_]
            )
        return result


def experiment_pipeline(k):
    """Insert training-fitted selective power transformation before scaling."""
    pipeline = make_pipeline(k)
    numeric = pipeline.named_steps["preprocess"].transformer_list[0][1]
    numeric.steps.insert(1, ("power", SkewPowerTransformer()))
    return pipeline
