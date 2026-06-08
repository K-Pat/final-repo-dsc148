from pathlib import Path

import pandas as pd
GENRES = [
    "Action",
    "Adventure",
    "Animation",
    "Children's",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]
def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]
def load_movielens(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    root = get_project_root()
    data_path = data_dir or root / "data" / "ml-1m"
    ratings = pd.read_csv(
        data_path / "ratings.dat",
        sep="::",
        engine="python",
        header=None,
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    movies = pd.read_csv(
        data_path / "movies.dat",
        sep="::",
        engine="python",
        header=None,
        names=["movie_id", "title", "genres"],
        encoding="latin-1",
    )
    users = pd.read_csv(
        data_path / "users.dat",
        sep="::",
        engine="python",
        header=None,
        names=["user_id", "gender", "age", "occupation", "zip_code"],
    )
    ratings["timestamp"] = pd.to_datetime(ratings["timestamp"], unit="s")
    movies["release_year"] = movies["title"].str.extract(r"\((\d{4})\)").astype(float)
    for genre in GENRES:
        movies[f"genre_{genre}"] = movies["genres"].str.contains(genre, regex=False).astype(int)

    return ratings, movies, users
