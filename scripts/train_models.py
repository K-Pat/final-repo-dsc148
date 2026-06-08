from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.load import load_movielens  
from src.evaluation.metrics import classification_metrics, mcnemar_test, paired_bootstrap_auc  
from src.features.build import (  
    add_binary_label,
    build_feature_matrix,
    compute_user_genre_affinity,
    compute_user_movie_stats,
    split_data,
)
from src.models.baselines import train_baseline_models  
from src.models.hybrid import HybridRecommender, train_hybrid_model  
def evaluate_model(
    model,
    frame: pd.DataFrame,
    labels: pd.Series,
    feature_cols: list[str],
    name: str,
):
    if isinstance(model, HybridRecommender):
        prob = model.predict_proba(frame, feature_cols)[:, 1]
        pred = model.predict(frame, feature_cols)
    elif name == "global_mean":
        prob = model.predict_proba(frame)[:, 1]
        pred = model.predict(frame)
    else:
        x = frame[feature_cols].values
        prob = model.predict_proba(x)[:, 1]
        pred = model.predict(x)
    metrics = classification_metrics(labels.values, pred, prob)
    return {"model": name, **metrics, "pred": pred, "prob": prob}
def main():
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    ratings, movies, users = load_movielens()
    labeled = add_binary_label(ratings)
    train, val, test = split_data(labeled)
    user_stats, movie_stats = compute_user_movie_stats(train)
    user_genre_affinity = compute_user_genre_affinity(train, movies)
    train_x, feature_cols = build_feature_matrix(
        train, movies, user_stats, movie_stats, user_genre_affinity, users
    )
    val_x, _ = build_feature_matrix(val, movies, user_stats, movie_stats, user_genre_affinity, users)
    test_x, _ = build_feature_matrix(test, movies, user_stats, movie_stats, user_genre_affinity, users)
    baselines = train_baseline_models(train, train_x, train["like"], feature_cols)

    best_k = 50
    best_auc = -1.0
    k_results = []
    for k in [20, 50, 100]:
        candidate = train_hybrid_model(train, train_x, train["like"], feature_cols, n_factors=k)
        val_metrics = evaluate_model(candidate, val_x, val["like"], feature_cols, f"hybrid_k{k}")
        k_results.append({"k": k, **{key: val_metrics[key] for key in ["accuracy", "f1", "roc_auc"]}})
        if val_metrics["roc_auc"] > best_auc:
            best_auc = val_metrics["roc_auc"]
            best_k = k

    hybrid = train_hybrid_model(train, train_x, train["like"], feature_cols, n_factors=best_k)
    hybrid_mf_only = HybridRecommender(n_factors=best_k, include_content=False)
    hybrid_mf_only.fit(train, train_x, train["like"], feature_cols)

    no_genre_cols = [
        col for col in feature_cols if not col.startswith("genre_") and not col.startswith("user_genre_")
    ]
    hybrid_no_genres = train_hybrid_model(
        train, train_x, train["like"], no_genre_cols, n_factors=best_k, include_genres=False
    )

    all_results = []
    for name, model in {**baselines, "hybrid": hybrid}.items():
        result = evaluate_model(model, test_x, test["like"], feature_cols, name)
        all_results.append({k: v for k, v in result.items() if k not in {"pred", "prob"}})

    ablation_results = [
        evaluate_model(hybrid, test_x, test["like"], feature_cols, "hybrid_full"),
        evaluate_model(hybrid_mf_only, test_x, test["like"], feature_cols, "mf_only"),
        evaluate_model(baselines["logistic_regression"], test_x, test["like"], feature_cols, "content_only"),
        evaluate_model(hybrid_no_genres, test_x, test["like"], no_genre_cols, "no_genres"),
    ]

    hybrid_pred = evaluate_model(hybrid, test_x, test["like"], feature_cols, "hybrid")
    lr_pred = evaluate_model(baselines["logistic_regression"], test_x, test["like"], feature_cols, "lr")
    significance = {
        "mcnemar_vs_lr": mcnemar_test(test["like"].values, hybrid_pred["pred"], lr_pred["pred"]),
        "bootstrap_auc_vs_lr": paired_bootstrap_auc(
            test["like"].values,
            hybrid_pred["prob"],
            lr_pred["prob"],
        ),
    }
    demo_artifacts = {
        "hybrid": hybrid,
        "user_stats": user_stats,
        "movie_stats": movie_stats,
        "user_genre_affinity": user_genre_affinity,
        "feature_cols": feature_cols,
        "movies": movies,
        "users": users,
        "train": train[["user_id", "movie_id", "rating"]],
    }
    joblib.dump(hybrid, models_dir / "hybrid.joblib")
    joblib.dump(demo_artifacts, models_dir / "demo_artifacts.joblib")
    summary = {
        "test_results": all_results,
        "k_tuning": k_results,
        "best_k": best_k,
        "ablation": [{k: v for k, v in r.items() if k not in {"pred", "prob"}} for r in ablation_results],
        "significance": significance,
    }
    (models_dir / "results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
