"""Model-agnostic explanation and validation tools that complement the neuron-level tests.

* :func:`partial_dependence` - partial-dependence (PD) and ICE curves of the network output.
* :func:`neuron_mutual_information` - mutual information between each hidden neuron and the response.
* :func:`calibration_report` - reliability table, ECE and Brier score of predicted probabilities.
* :func:`conformal_predict` - split-conformal prediction sets (classification) or intervals (regression).
* :func:`linear_cka` - centred kernel alignment between two sets of representations.
* :func:`compare_models` - paired test that two fitted networks differ in loss/accuracy on the same data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ._utils import as_rng, per_sample_loss


# ---------------------------------------------------------------------------------------------
def _output(adapter, X, target=None):
    if adapter.task == "classification":
        P = adapter.predict_proba(X)
        if target is None:
            target = 1 if P.shape[1] == 2 else int(np.argmax(P.mean(0)))
        return P[:, int(target)]
    out = adapter.predict(X)
    return out if out.ndim == 1 else out[:, 0]


def partial_dependence(adapter, X, feature, grid=None, n_grid: int = 20, target=None, ice: bool = False):
    """Partial dependence of the network output on one feature.

    ``feature`` is a column index. ``target`` is the class column index (classification; default the
    positive class of a binary problem, otherwise the most probable class on average).
    Returns a DataFrame ``grid, mean, lower, upper`` (pointwise 5-95 % band of the ICE curves); with
    ``ice=True`` returns ``(df, ice_matrix)`` where the matrix has one row per observation.
    """
    X = np.asarray(X, float)
    if grid is None:
        grid = np.quantile(X[:, feature], np.linspace(0.02, 0.98, n_grid))
    grid = np.asarray(grid, float)
    curves = np.empty((X.shape[0], len(grid)))
    Xg = X.copy()
    for k, v in enumerate(grid):
        Xg[:, feature] = v
        curves[:, k] = _output(adapter, Xg, target)
    df = pd.DataFrame({"grid": grid, "mean": curves.mean(0),
                       "lower": np.quantile(curves, 0.05, axis=0), "upper": np.quantile(curves, 0.95, axis=0)})
    return (df, curves) if ice else df


# ---------------------------------------------------------------------------------------------
def neuron_mutual_information(H, y, task: str = "classification", n_neighbors: int = 3, random_state=0) -> pd.DataFrame:
    """Mutual information (nats) between each hidden neuron and the response, with its rank."""
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

    H = np.asarray(H, float)
    f = mutual_info_classif if task == "classification" else mutual_info_regression
    mi = f(H, np.asarray(y), n_neighbors=n_neighbors, random_state=random_state)
    df = pd.DataFrame({"neuron": np.arange(H.shape[1]), "mutual_information": mi})
    df["rank"] = df["mutual_information"].rank(ascending=False, method="min").astype(int)
    return df


# ---------------------------------------------------------------------------------------------
def calibration_report(adapter, X, y, n_bins: int = 10) -> dict:
    """Reliability of predicted class probabilities.

    Returns ``{"ece", "brier", "table"}``: expected calibration error of the top-class confidence,
    the multiclass Brier score and the per-bin table (confidence, accuracy, count).
    """
    if adapter.task != "classification":
        raise ValueError("calibration_report is only defined for classification")
    P = adapter.predict_proba(np.asarray(X, float))
    classes = np.asarray(adapter.classes_)
    y = np.asarray(y)
    idx = np.searchsorted(classes, y) if np.all(np.sort(classes) == classes) else np.array([list(classes).index(v) for v in y])
    conf, pred = P.max(1), P.argmax(1)
    correct = (pred == idx).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    rows, ece = [], 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            gap = abs(conf[m].mean() - correct[m].mean())
            ece += m.mean() * gap
            rows.append({"bin": k, "confidence": conf[m].mean(), "accuracy": correct[m].mean(), "count": int(m.sum())})
    onehot = np.eye(P.shape[1])[idx]
    return {"ece": float(ece), "brier": float(np.mean(np.sum((P - onehot) ** 2, axis=1))), "table": pd.DataFrame(rows)}


# ---------------------------------------------------------------------------------------------
def conformal_predict(adapter, X_cal, y_cal, X_new, alpha: float = 0.1):
    """Split-conformal prediction with marginal coverage >= ``1 - alpha``.

    Classification: returns a list of label arrays (prediction sets) built from the score
    ``1 - p(true class)``. Regression: returns ``(lower, upper)`` arrays from absolute residuals.
    Calibration data must be disjoint from the data used to train the network.
    """
    X_cal, X_new = np.asarray(X_cal, float), np.asarray(X_new, float)
    y_cal = np.asarray(y_cal)
    n = len(y_cal)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    if adapter.task == "classification":
        classes = np.asarray(adapter.classes_)
        idx = np.array([list(classes).index(v) for v in y_cal])
        scores = 1.0 - adapter.predict_proba(X_cal)[np.arange(n), idx]
        q = np.quantile(scores, level, method="higher")
        P = adapter.predict_proba(X_new)
        return [classes[1.0 - P[i] <= q] for i in range(len(X_new))]
    pred = adapter.predict(X_cal)
    pred = pred if pred.ndim == 1 else pred[:, 0]
    q = np.quantile(np.abs(y_cal - pred), level, method="higher")
    new = adapter.predict(X_new)
    new = new if new.ndim == 1 else new[:, 0]
    return new - q, new + q


# ---------------------------------------------------------------------------------------------
def linear_cka(A, B) -> float:
    """Linear centred kernel alignment (Kornblith et al., 2019) between representations ``A`` and ``B``
    of the same observations; 1 means identical up to rotation/scale, 0 means unrelated."""
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    A = A - A.mean(0)
    B = B - B.mean(0)
    hsic = np.linalg.norm(A.T @ B, "fro") ** 2
    den = np.linalg.norm(A.T @ A, "fro") * np.linalg.norm(B.T @ B, "fro")
    return float(hsic / den) if den > 0 else 0.0


# ---------------------------------------------------------------------------------------------
def compare_models(adapter_a, adapter_b, X, y, B: int = 2000, level: float = 0.95, rng=None) -> dict:
    """Paired comparison of two networks on the same evaluation data.

    Bootstrap interval and p-value for the mean per-sample loss difference ``loss_A - loss_B`` (negative
    favours A) and, for classification, an exact McNemar test on the discordant predictions.
    """
    rng = as_rng(rng)
    X = np.asarray(X, float)
    y = np.asarray(y)
    task = adapter_a.task

    def loss(a):
        if task == "classification":
            return per_sample_loss(a.predict_proba(X), y, "classification", a.classes_)
        return per_sample_loss(a.predict(X), y, "regression")

    d = loss(adapter_a) - loss(adapter_b)
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(B)])
    lo, hi = np.quantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    centred = boots - boots.mean()
    p = float((1 + np.sum(np.abs(centred) >= abs(d.mean()))) / (B + 1))
    out = {"mean_loss_difference": float(d.mean()), "lower": float(lo), "upper": float(hi), "p_value": p}
    if task == "classification":
        ca, cb = adapter_a.predict(X) == y, adapter_b.predict(X) == y
        n10, n01 = int(np.sum(ca & ~cb)), int(np.sum(~ca & cb))
        out["mcnemar"] = {"a_only_correct": n10, "b_only_correct": n01,
                          "p_value": float(stats.binomtest(n10, n10 + n01, 0.5).pvalue) if n10 + n01 > 0 else 1.0}
    return out
