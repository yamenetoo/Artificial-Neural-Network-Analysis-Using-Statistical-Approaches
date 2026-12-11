# Reproducing the paper

Scripts in `experiments/` regenerate the experiments and tables of `paper/main.tex`:

| Script | Experiment |
|---|---|
| `e1_ci_coverage.py` | coverage of intervals and the exact law of the CLT-of-replicates mistake |
| `e2_bootstrap_schemes.py` | retraining bootstrap schemes |
| `e3_multiplicity.py` | multiplicity with correlated neurons |
| `e4_reduction.py`, `e6_baselines.py` | compression versus baselines |
| `e5_case_studies.py` | Iris and IDC case studies |
| `e7_torch_deep.py` | PyTorch adapter on a CNN and a deep MLP |
| `e8_bound.py` | error-bound check |
| `e9_cifar.py`, `gpu_suite.py` | GPU experiments, CIFAR-10 |
| `e10_significance.py` | Friedman, Nemenyi, Wilcoxon-Holm |

Colab notebooks are in `notebooks/`. The original notebooks `Git_IrIsModel.ipynb` and `Git_IDCModel.ipynb` are kept unchanged.
