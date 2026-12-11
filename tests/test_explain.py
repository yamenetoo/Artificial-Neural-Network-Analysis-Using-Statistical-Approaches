import warnings
import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

import annstat as A

warnings.filterwarnings("ignore")


@pytest.fixture(scope="module")
def clf():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xr, ytr, yr = train_test_split(X, y, test_size=0.5, random_state=0, stratify=y)
    Xc, Xte, yc, yte = train_test_split(Xr, yr, test_size=0.5, random_state=1, stratify=yr)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xc, Xte = sc.transform(Xtr), sc.transform(Xc), sc.transform(Xte)
    m = MLPClassifier(hidden_layer_sizes=(8,), max_iter=3000, random_state=0).fit(Xtr, ytr)
    return A.SklearnMLPAdapter(m), Xtr, ytr, Xc, yc, Xte, yte


@pytest.fixture(scope="module")
def reg():
    X, y = load_diabetes(return_X_y=True)
    Xtr, Xr, ytr, yr = train_test_split(X, y, test_size=0.5, random_state=0)
    Xc, Xte, yc, yte = train_test_split(Xr, yr, test_size=0.5, random_state=1)
    m = MLPRegressor(hidden_layer_sizes=(8,), max_iter=5000, random_state=0).fit(Xtr, ytr)
    return A.SklearnMLPAdapter(m), Xtr, ytr, Xc, yc, Xte, yte


def test_partial_dependence_shape_and_range(clf):
    a, Xtr, ytr, *_ = clf
    df, ice = A.partial_dependence(a, Xtr, 0, n_grid=8, ice=True)
    assert len(df) == 8 and ice.shape == (len(Xtr), 8)
    assert ((df["mean"] >= 0) & (df["mean"] <= 1)).all()
    assert (df["lower"] <= df["mean"] + 1e-12).all() and (df["mean"] <= df["upper"] + 1e-12).all()


def test_partial_dependence_regression(reg):
    a, Xtr, *_ = reg
    df = A.partial_dependence(a, Xtr, 2, n_grid=5)
    assert df["mean"].notna().all()


def test_mutual_information(clf):
    a, Xtr, ytr, *_ = clf
    df = A.neuron_mutual_information(a.hidden(Xtr), ytr)
    assert len(df) == a.n_hidden and (df["mutual_information"] >= 0).all()
    assert df["rank"].min() == 1


def test_calibration(clf):
    a, Xtr, ytr, Xc, yc, Xte, yte = clf
    r = A.calibration_report(a, Xte, yte, n_bins=5)
    assert 0 <= r["ece"] <= 1 and 0 <= r["brier"] <= 2
    assert r["table"]["count"].sum() == len(yte)


def test_conformal_classification_coverage(clf):
    a, Xtr, ytr, Xc, yc, Xte, yte = clf
    sets = A.conformal_predict(a, Xc, yc, Xte, alpha=0.1)
    cover = np.mean([yte[i] in sets[i] for i in range(len(yte))])
    assert cover >= 0.85


def test_conformal_regression_coverage(reg):
    a, Xtr, ytr, Xc, yc, Xte, yte = reg
    lo, hi = A.conformal_predict(a, Xc, yc, Xte, alpha=0.1)
    assert np.all(lo <= hi)
    assert np.mean((yte >= lo) & (yte <= hi)) >= 0.80


def test_cka_properties():
    rng = np.random.default_rng(0)
    A0 = rng.normal(size=(200, 5))
    Q, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    assert A.linear_cka(A0, A0) == pytest.approx(1.0)
    assert A.linear_cka(A0, 3 * A0 @ Q) == pytest.approx(1.0)
    assert A.linear_cka(A0, rng.normal(size=(200, 5))) < 0.2


def test_compare_models_identical_and_different(clf):
    a, Xtr, ytr, Xc, yc, Xte, yte = clf
    same = A.compare_models(a, a, Xte, yte, B=200, rng=0)
    assert same["mean_loss_difference"] == 0 and same["mcnemar"]["p_value"] == 1.0
    weak = A.SklearnMLPAdapter(MLPClassifier(hidden_layer_sizes=(1,), max_iter=5, random_state=0).fit(Xtr, ytr))
    r = A.compare_models(weak, a, Xte, yte, B=300, rng=0)
    assert r["mean_loss_difference"] > 0 and r["lower"] <= r["mean_loss_difference"] <= r["upper"]
