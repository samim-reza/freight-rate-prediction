"""Two-stage model of log(rate per mile).

Stage 1, a ridge regression, holds everything that changes over time. It can extrapolate,
which a tree model cannot: trees only repeat values they saw in training.
Stage 2, a small gradient-boosted model, corrects what is left using only features that do
not change over time (place, distance, weight, equipment), so it cannot distort the forecast.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer

from features import STATIC, structured_matrix


class RateModel:
    def __init__(self, use_trees: bool = True, seed: int = 0):
        self.use_trees = use_trees
        self.spline = SplineTransformer(n_knots=8, degree=3, extrapolation="linear")
        self.linear = Ridge(alpha=1e-2)
        self.trees = lgb.LGBMRegressor(
            n_estimators=250, learning_rate=0.03, num_leaves=31, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
            objective="regression_l1", random_state=seed, n_jobs=-1, verbose=-1,
        )

    def _inputs(self, df: pd.DataFrame) -> np.ndarray:
        return np.hstack([self.spline.transform(df[["log_distance"]]), structured_matrix(df)])

    def fit(self, df: pd.DataFrame) -> "RateModel":
        target = np.log(df["posted_rate"] / df["distance"])
        self.spline.fit(df[["log_distance"]])
        self.linear.fit(self._inputs(df), target)
        if self.use_trees:
            self.trees.fit(df[STATIC], target - self.linear.predict(self._inputs(df)))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        log_rpm = self.linear.predict(self._inputs(df))
        if self.use_trees:
            log_rpm = log_rpm + self.trees.predict(df[STATIC])
        return np.exp(log_rpm) * df["distance"].to_numpy()
