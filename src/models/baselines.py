from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
#this si where i do the computing for my baseline that I mention in my report
@dataclass
class GlobalMeanBaseline:
    threshold: float = 4.0
    def fit(self, ratings: pd.DataFrame) -> GlobalMeanBaseline:
        self.global_mean_ = float(ratings["rating"].mean())
        self.like_rate_ = float((ratings["rating"] >= self.threshold).mean())
        self.majority_class_ = int(self.like_rate_ >= 0.5)
        return self
    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return np.full(len(frame), self.majority_class_, dtype=int)
    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        prob_like = self.like_rate_
        return np.column_stack([np.full(len(frame), 1 - prob_like), np.full(len(frame), prob_like)])


def train_baseline_models(
    train_ratings: pd.DataFrame,
    train_x: pd.DataFrame,
    train_y: pd.Series,
    feature_cols: list[str],
):
    x_train = train_x[feature_cols].values
    models: dict[str, object] = {
        "global_mean": GlobalMeanBaseline().fit(train_ratings),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
                ),
            ]
        ),
        "naive_bayes": GaussianNB(),
    }
    models["logistic_regression"].fit(x_train, train_y)
    models["naive_bayes"].fit(x_train, train_y)
    return models
