from __future__ import annotations

import numpy as np
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = float("nan")
    return metrics
def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict[str, float]:
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b_count = np.sum(correct_a & ~correct_b)
    c_count = np.sum(~correct_a & correct_b)
    if b_count + c_count == 0:
        return {"statistic": 0.0, "p_value": 1.0, "b_count": float(b_count), "c_count": float(c_count)}
    statistic = (abs(b_count - c_count) - 1) ** 2 / (b_count + c_count)
    p_value = 1 - chi2.cdf(statistic, df=1)
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "b_count": float(b_count),
        "c_count": float(c_count),
    }
def paired_bootstrap_auc(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 1000,
    random_state: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(random_state)
    n_samples= len(y_true)
    diffs = []
    for i in range(n_boot):
        idx = rng.integers(0, n_samples, n_samples)
        y_sample = y_true[idx]
        if len(np.unique(y_sample)) < 2:
            continue
        auc_a = roc_auc_score(y_sample, prob_a[idx])
        auc_b = roc_auc_score(y_sample, prob_b[idx])
        diffs.append(auc_a - auc_b)
    diffs_arr = np.asarray(diffs)
    if len(diffs_arr) == 0:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_value": float("nan")}
    mean_diff = float(np.mean(diffs_arr))
    ci_low, ci_high= np.percentile(diffs_arr, [2.5, 97.5])
    p_value = float(2 * min(np.mean(diffs_arr <= 0), np.mean(diffs_arr >= 0)))
    return {
        "mean_diff": mean_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
    }
