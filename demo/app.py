from __future__ import annotations

import sys
from pathlib import Path

import joblib
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.load import GENRES  
from src.recommend import ( 
    cold_start_recommendations,
    predict_movie_for_user,
    recommend_for_user,
)

def load_demo_artifacts() -> dict:
    models_dir = ROOT / "models"
    demo_path = models_dir / "demo_artifacts.joblib"
    if demo_path.exists():
        return joblib.load(demo_path)
    hybrid= joblib.load(models_dir / "hybrid.joblib")
    meta = joblib.load(models_dir / "demo_metadata.joblib")
    return {"hybrid": hybrid, **meta}


@st.cache_resource
def load_artifacts():
    models_dir = ROOT / "models"
    if not (models_dir / "hybrid.joblib").exists() and not (models_dir / "demo_artifacts.joblib").exists():
        st.error("Model artifacts not found. Run: `python scripts/train_models.py`")
        st.stop()
    return load_demo_artifacts()


def main() -> None:
    st.set_page_config(page_title="MovieLens Recommender", page_icon="🎬", layout="wide")
    st.title("Movie Rating Prediction Demo")
    st.caption("DSC148 Final Project — Hybrid Collaborative Filtering on MovieLens 1M")

    artifacts = load_artifacts()
    movies = artifacts["movies"]
    train = artifacts["train"]

    mode = st.sidebar.selectbox("Mode", ["Warm-start recommendations", "Cold-start by genre", "Movie lookup"])

    if mode == "Warm-start recommendations":
        user_id = st.sidebar.number_input("MovieLens User ID", min_value=1, max_value=6040, value=1)
        history = train[train["user_id"] == user_id].merge(movies[["movie_id", "title"]], on="movie_id")
        st.subheader(f"User {user_id} rating history")
        if history.empty:
            st.warning("No ratings found for this user in the training set.")
        else:
            st.dataframe(history[["title", "rating"]].sort_values("rating", ascending=False), use_container_width=True)

        st.subheader("Top recommended unseen movies")
        recs = recommend_for_user(int(user_id), artifacts)
        st.dataframe(recs, use_container_width=True)
        st.bar_chart(recs.set_index("title")["prob_like"])

    elif mode == "Cold-start by genre":
        selected = st.sidebar.multiselect("Preferred genres", GENRES, default=["Comedy", "Drama"])
        if not selected:
            st.info("Select at least one genre.")
        else:
            st.subheader("Popular highly-rated movies in selected genres")
            recs = cold_start_recommendations(selected, artifacts)
            st.dataframe(recs, use_container_width=True)

    else:
        user_id = st.sidebar.number_input("User ID", min_value=1, max_value=6040, value=1)
        titles = movies["title"].tolist()
        selected_title = st.selectbox("Movie title", titles)
        movie_id = int(movies.loc[movies["title"] == selected_title, "movie_id"].iloc[0])
        prob = predict_movie_for_user(int(user_id), movie_id, artifacts)
        st.metric("Predicted P(like)", f"{prob:.1%}")
        st.write(f"Will user **{user_id}** like **{selected_title}**?")
        st.progress(min(max(prob, 0.0), 1.0))


if __name__ == "__main__":
    main()
