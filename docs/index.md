# annstat

**annstat** opens the black box of a trained feed-forward neural network with classical statistics:
confidence intervals, hypothesis tests with multiplicity control, bootstrap, surrogate models and
principled compression. It works on **any hidden-layer count**, on **classification and regression**, and
on **scikit-learn, PyTorch and Keras** models through a tiny adapter.

It generalises the companion code of *Statistical tuning of artificial neural network*
(Al-Mohamad, Bevrani & Haydari, [arXiv:2409.16426](https://arxiv.org/abs/2409.16426)).

![overview](assets/overview.png)

```python
import annstat as A
report = A.StatisticalTuner(fitted_mlp).analyze(X_train, y_train, X_test, y_test, reduction_ks=[3, 5, 8])
print(report.to_markdown())
```

## What you get

| Question | Tool |
|---|---|
| How accurate is the network, with an honest interval? | `binomial_ci`, `bootstrap_metric`, `accuracy_intervals` |
| Which **inputs** does it really use? | `permutation_input_test`, `partial_dependence` |
| Which **hidden neurons** matter, and are they redundant? | `ablation_importance`, `class_separation_tests`, `contribution_tests`, `redundancy_summary`, `neuron_mutual_information` |
| What does the hidden layer say about the response? | `fit_multinomial_logit`, `fit_ols`, `drop_one_lr_tests` |
| Can the network be **smaller** without retraining? | `compress_lsc`, `reduction_path`, `make_cluster_model`, `make_pca_model` |
| Are the probabilities and sets **trustworthy**? | `calibration_report`, `conformal_predict` |
| Do two networks differ? Do two methods differ? | `compare_models`, `linear_cka`, `friedman_test`, `compare_methods` |
| Everything in one call | `StatisticalTuner(...).analyze(...)` |

Every family of p-values is multiplicity-adjusted (Holm, Benjamini–Hochberg, Benjamini–Yekutieli)
by default. See the [full methods table](methods.md).

## Design principles

1. **Honest statistics.** Intervals are valid by construction; known pitfalls of the original notebooks are documented and fixed.
2. **Framework-agnostic.** One adapter interface; scikit-learn works out of the box.
3. **No retraining needed** for compression: least-squares compensation gives a genuinely narrower network.
4. **Tested and reproducible.** Automated tests on Python 3.10–3.13, and every figure of the paper has a script.
