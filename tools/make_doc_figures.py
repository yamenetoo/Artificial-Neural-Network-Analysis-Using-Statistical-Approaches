"""Generate the figures used in the documentation (breast-cancer MLP). Run: python tools/make_doc_figures.py"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import annstat as A
from annstat import plots

warnings.filterwarnings("ignore")
out = Path(__file__).resolve().parents[1] / "docs" / "assets"
d = load_breast_cancer()
Xtr, Xr, ytr, yr = train_test_split(d.data, d.target, test_size=0.5, random_state=0, stratify=d.target)
Xc, Xte, yc, yte = train_test_split(Xr, yr, test_size=0.5, random_state=1, stratify=yr)
sc = StandardScaler().fit(Xtr)
Xtr, Xc, Xte = sc.transform(Xtr), sc.transform(Xc), sc.transform(Xte)
net = MLPClassifier(hidden_layer_sizes=(12,), max_iter=3000, random_state=0).fit(Xtr, ytr)
a = A.SklearnMLPAdapter(net)
rep = A.StatisticalTuner(net).analyze(Xtr, ytr, Xte, yte, reduction_ks=[2, 3, 4, 6, 8, 12], n_boot=300, n_perm=50)

fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
plots.importance_bars(rep.ablation, ax[0, 0]); ax[0, 0].set_title("Ablation importance of hidden neurons")
plots.hidden_correlation_heatmap(a.hidden(Xte), ax[0, 1]); ax[0, 1].set_title("Hidden-neuron correlation")
plots.reduction_curve(rep.reduction, ax[0, 2]); ax[0, 2].set_title("Compression: accuracy vs neurons kept")
inp = rep.inputs.sort_values("loss_increase", ascending=False).head(8)
ax[1, 0].barh([d.feature_names[int(str(f)[1:])] if str(f).startswith("x") else str(f) for f in inp["feature"]][::-1],
              inp["loss_increase"][::-1], color="tab:green")
ax[1, 0].set_title("Input permutation test (top 8)"); ax[1, 0].set_xlabel("loss increase")
j = int(rep.inputs.sort_values("loss_increase", ascending=False).index[0])
pd_, ice = A.partial_dependence(a, Xte, j, n_grid=25, ice=True)
ax[1, 1].plot(pd_["grid"], ice[:40].T, color="gray", alpha=.25, lw=.7); ax[1, 1].plot(pd_["grid"], pd_["mean"], lw=2.5, color="tab:blue")
ax[1, 1].set_title(f"PD (bold) and ICE (grey): {d.feature_names[j]}"); ax[1, 1].set_xlabel("standardised value"); ax[1, 1].set_ylabel("P(benign)")
cal = A.calibration_report(a, Xte, yte, n_bins=6)["table"]
ax[1, 2].plot([0.5, 1], [0.5, 1], "k--", lw=.8); ax[1, 2].plot(cal["confidence"], cal["accuracy"], "o-")
ax[1, 2].set_title("Reliability diagram"); ax[1, 2].set_xlabel("confidence"); ax[1, 2].set_ylabel("accuracy")
fig.tight_layout(); fig.savefig(out / "overview.png", dpi=130)
print(rep.to_markdown()[:300])
