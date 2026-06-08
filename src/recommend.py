from __future__ import annotations

import pandas as pd

from src.features.build import build_feature_matrix
def recommend_for_user(
    user_id: int,
    artifacts: dict,
    top_k: int = 5,
) -> pd.DataFrame:
    hybrid = artifacts["hybrid"]
    movies = artifacts["movies"]
    train= artifacts["train"]
    feature_cols = artifacts["feature_cols"]
    user_stats= artifacts["user_stats"]
    movie_stats= artifacts["movie_stats"]
    user_genre_affinity = artifacts["user_genre_affinity"]
    users = artifacts["users"]
    seen = set(train.loc[train["user_id"] == user_id, "movie_id"])
    candidates = movies[~movies["movie_id"].isin(seen)].copy()
    candidates = candidates.merge(movie_stats, on="movie_id", how="left")
    candidates = candidates.sort_values("movie_rating_count", ascending=False).head(500)
    candidates["user_id"] = user_id
    candidate_x, _ = build_feature_matrix(
        candidates[["user_id", "movie_id"]],
        movies,
        user_stats,
        movie_stats,
        user_genre_affinity,
        users,
    )
    candidates["prob_like"] = hybrid.predict_proba(candidate_x, feature_cols)[:, 1]
    return candidates.nlargest(top_k, "prob_like")[["movie_id", "title", "genres", "prob_like"]]


def cold_start_recommendations(
    selected_genres: list[str],
    artifacts: dict,
    top_k: int = 5,
) -> pd.DataFrame:
    movies = artifacts["movies"]
    movie_stats = artifacts["movie_stats"]
    merged = movies.merge(movie_stats, on="movie_id", how="left")

    mask = False
    for genre in selected_genres:
        mask = mask | merged["genres"].str.contains(genre, regex=False)

    filtered = merged[mask].copy()
    filtered = filtered.sort_values(["movie_mean_rating", "movie_rating_count"], ascending=False)
    return filtered.head(top_k)[["movie_id", "title", "genres", "movie_mean_rating", "movie_rating_count"]]
def predict_movie_for_user(user_id: int, movie_id: int, artifacts: dict) -> float:
    hybrid = artifacts["hybrid"]
    feature_cols = artifacts["feature_cols"]
    movies = artifacts["movies"]
    user_stats = artifacts["user_stats"]
    movie_stats = artifacts["movie_stats"]
    user_genre_affinity = artifacts["user_genre_affinity"]
    users = artifacts["users"]

    frame = pd.DataFrame({"user_id": [user_id], "movie_id": [movie_id]})
    features, _ = build_feature_matrix(
        frame, movies, user_stats, movie_stats, user_genre_affinity, users
    )
    return float(hybrid.predict_proba(features, feature_cols)[0, 1])
