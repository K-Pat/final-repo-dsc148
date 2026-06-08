from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.load import GENRES
#retun a panda df
def add_binary_label(ratings: pd.DataFrame, threshold: float = 4.0):
    labeled = ratings.copy()
    labeled["like"] = (labeled["rating"] >= threshold).astype(int)
    return labeled

def compute_user_movie_stats(ratings: pd.DataFrame):
    user_stats = (
        ratings.groupby("user_id")["rating"]
        .agg(user_mean_rating="mean", user_rating_count="count", user_rating_std="std")
        .reset_index()
    )
    user_stats["user_rating_std"] = user_stats["user_rating_std"].fillna(0.0)
    movie_stats = (
        ratings.groupby("movie_id")["rating"]
        .agg(movie_mean_rating="mean", movie_rating_count="count", movie_rating_std="std")
        .reset_index()
    )
    movie_stats["movie_rating_std"] = movie_stats["movie_rating_std"].fillna(0.0)
    movie_stats["movie_popularity_rank"] = movie_stats["movie_rating_count"].rank(
        ascending=False, method="dense"
    )
    return user_stats, movie_stats
def compute_user_genre_affinity(ratings: pd.DataFrame, movies: pd.DataFrame) -> pd.DataFrame:
    genre_cols = [f"genre_{genre}" for genre in GENRES]
    merged = ratings.merge(movies[["movie_id"] + genre_cols], on="movie_id", how="left")
    rows: list[dict[str, float | int]] = []
    for user_id, group in merged.groupby("user_id"):
        row: dict[str, float | int] = {"user_id": user_id}
        for genre, col in zip(GENRES, genre_cols, strict=True):
            genre_ratings = group.loc[group[col] == 1, "rating"]
            row[f"user_genre_{genre}_mean"] = genre_ratings.mean() if len(genre_ratings) else np.nan
        rows.append(row)
    affinity= pd.DataFrame(rows)
    global_mean =ratings["rating"].mean()
    affinity_cols= [col for col in affinity.columns if col.startswith("user_genre_")]
    affinity[affinity_cols] = affinity[affinity_cols].fillna(global_mean)
    return affinity
def split_data(
    ratings: pd.DataFrame,
    test_size: float = 0.1,
    val_size: float = 0.1,
    random_state: int = 42,
):
    train_val, test = train_test_split(
        ratings,
        test_size=test_size,
        random_state=random_state,
        stratify=ratings["like"],
    )
    relative_val_size = val_size / (1 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=train_val["like"],
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def build_feature_matrix(
    frame: pd.DataFrame,
    movies: pd.DataFrame,
    user_stats: pd.DataFrame,
    movie_stats: pd.DataFrame,
    user_genre_affinity: pd.DataFrame,
    users: pd.DataFrame | None = None,
    include_genres: bool = True,
    include_user_demo: bool = True,
):
    genre_cols = [f"genre_{genre}" for genre in GENRES]
    affinity_cols = [f"user_genre_{genre}_mean" for genre in GENRES]
    merged = (
        frame.merge(user_stats, on="user_id", how="left")
        .merge(movie_stats, on="movie_id", how="left")
        .merge(user_genre_affinity, on="user_id", how="left")
        .merge(movies[["movie_id", "release_year"] + genre_cols], on="movie_id", how="left")
    )
    if users is not None and include_user_demo:
        merged = merged.merge(users, on="user_id", how="left")
        merged["gender_M"] = (merged["gender"] == "M").astype(int)
        demo_cols = ["age", "occupation", "gender_M"]
    else:
        demo_cols = []

    feature_cols = [
        "user_mean_rating",
        "user_rating_count",
        "user_rating_std",
        "movie_mean_rating",
        "movie_rating_count",
        "movie_rating_std",
        "movie_popularity_rank",
        "release_year",
    ]
    if include_genres:
        feature_cols.extend(genre_cols)
        feature_cols.extend(affinity_cols)
    feature_cols.extend(demo_cols)
    global_mean = user_stats["user_mean_rating"].mean()
    merged[feature_cols] = merged[feature_cols].fillna(global_mean)
    return merged, feature_cols
