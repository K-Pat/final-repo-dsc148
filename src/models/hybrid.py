from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from surprise import SVD, Dataset, Reader
from surprise.trainset import Trainset

#my hybrid model
@dataclass
class HybridRecommender:
    n_factors: int = 50
    n_epochs: int = 20
    lr_all: float = 0.005
    reg_all: float = 0.02
    include_content: bool = True
    include_genres: bool = True
    random_state: int = 42
    svd_model_: SVD | None = field(default=None, init=False)
    classifier_: Pipeline | None = field(default=None, init=False)
    trainset_: Trainset | None = field(default=None, init=False)
    user_index_: dict[int, int] = field(default_factory=dict, init=False)
    item_index_: dict[int, int] = field(default_factory=dict, init=False)

    def _build_trainset(self, ratings: pd.DataFrame) -> Trainset:
        reader = Reader(rating_scale=(1, 5))
        data = Dataset.load_from_df(ratings[["user_id", "movie_id", "rating"]], reader)
        return data.build_full_trainset()

    def fit(
        self,
        train_ratings: pd.DataFrame,
        train_features: pd.DataFrame,
        train_labels: pd.Series,
        feature_cols: list[str],
    ):
        self.trainset_ = self._build_trainset(train_ratings)
        self.svd_model_ = SVD(
            n_factors=self.n_factors,
            n_epochs=self.n_epochs,
            lr_all=self.lr_all,
            reg_all=self.reg_all,
            random_state=self.random_state,
        )
        self.svd_model_.fit(self.trainset_)

        self.user_index_ = {
            self.trainset_.to_raw_uid(idx): idx for idx in range(self.trainset_.n_users)
        }
        self.item_index_ = {
            self.trainset_.to_raw_iid(idx): idx for idx in range(self.trainset_.n_items)
        }

        latent_features = self._latent_features(train_features)
        if self.include_content:
            design_matrix = np.hstack([latent_features, train_features[feature_cols].values])
        else:
            design_matrix = latent_features

        self.classifier_ = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=self.random_state),
                ),
            ]
        )
        self.classifier_.fit(design_matrix, train_labels)
        return self

    def _latent_features(self, frame: pd.DataFrame):
        if self.svd_model_ is None:
            raise RuntimeError("Model must be fit before generating latent features.")

        user_latent = []
        item_latent = []
        bias_terms = []

        for user_id, movie_id in zip(frame["user_id"], frame["movie_id"], strict=True):
            if user_id in self.user_index_ and movie_id in self.item_index_:
                inner_uid = self.user_index_[user_id]
                inner_iid = self.item_index_[movie_id]
                user_latent.append(self.svd_model_.pu[inner_uid])
                item_latent.append(self.svd_model_.qi[inner_iid])
                bias_terms.append(
                    [
                        self.svd_model_.bu[inner_uid],
                        self.svd_model_.bi[inner_iid],
                        self.svd_model_.trainset.global_mean,
                    ]
                )
            else:
                user_latent.append(np.zeros(self.n_factors))
                item_latent.append(np.zeros(self.n_factors))
                bias_terms.append([0.0, 0.0, self.svd_model_.trainset.global_mean])

        user_latent_arr = np.vstack(user_latent)
        item_latent_arr = np.vstack(item_latent)
        bias_arr = np.asarray(bias_terms)
        return np.hstack([user_latent_arr, item_latent_arr, bias_arr])

    def predict_proba(self, frame: pd.DataFrame, feature_cols: list[str]):
        if self.classifier_ is None:
            raise RuntimeError("Model must be fit before prediction.")
        latent_features = self._latent_features(frame)
        if self.include_content:
            design_matrix = np.hstack([latent_features, frame[feature_cols].values])
        else:
            design_matrix = latent_features
        return self.classifier_.predict_proba(design_matrix)

    def predict(self, frame: pd.DataFrame, feature_cols: list[str]):
        probabilities = self.predict_proba(frame, feature_cols)[:, 1]
        return (probabilities >= 0.5).astype(int)

    def build_utility_matrix(self, ratings: pd.DataFrame):
        user_ids = sorted(ratings["user_id"].unique())
        movie_ids = sorted(ratings["movie_id"].unique())
        user_map = {user_id: idx for idx, user_id in enumerate(user_ids)}
        movie_map = {movie_id: idx for idx, movie_id in enumerate(movie_ids)}
        rows= ratings["user_id"].map(user_map).values
        cols= ratings["movie_id"].map(movie_map).values
        data= ratings["rating"].values
        matrix = csr_matrix(
            (data, (rows, cols)),
            shape=(len(user_ids), len(movie_ids)),
        )
        return matrix
def train_hybrid_model(
    train_ratings: pd.DataFrame,
    train_features: pd.DataFrame,
    train_labels: pd.Series,
    feature_cols: list[str],
    n_factors: int = 50,
    include_content: bool = True,
    include_genres: bool = True,
):
    model = HybridRecommender(
        n_factors=n_factors,
        include_content=include_content,
        include_genres=include_genres,
    )
    if not include_genres:
        genre_cols = [col for col in feature_cols if col.startswith("genre_") or col.startswith("user_genre_")]
        feature_cols = [col for col in feature_cols if col not in genre_cols]
    return model.fit(train_ratings, train_features, train_labels, feature_cols)
