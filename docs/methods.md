# All methods in one table

Status: **P** = in the paper (arXiv:2409.16426) and generalised here, **N** = new in annstat.

| # | Area | Method | Function | Purpose | Status |
|---|---|---|---|---|---|
| 1 | Framing | Network as nonparametric regression | `ModelAdapter` | Basis for inference | P |
| 2 | Inputs | Input permutation test (BH) | `permutation_input_test` | Which inputs are used | P/N |
| 3 | Inputs | Partial dependence and ICE | `partial_dependence` | Shape of each effect | N |
| 4 | Performance | Wilson / Clopper–Pearson interval | `binomial_ci` | Honest accuracy interval | N |
| 5 | Performance | Bootstrap (3 schemes) | `bootstrap_metric`, `accuracy_intervals` | Any metric, any scheme | P/N |
| 6 | Performance | CLT-of-replicates (reproduction only) | `clt_ci`, `bootstrap_interval` | Reproduce the notebooks | P |
| 7 | Neurons | Class separation (Kruskal–Wallis, correlation) | `class_separation_tests` | Neuron/response association | P |
| 8 | Neurons | Paired-bootstrap ablation | `ablation_importance` | Neuron importance with CI | N |
| 9 | Neurons | Contribution tests (Friedman/Wilcoxon, Mann–Whitney) | `contribution_tests` | Compare contributions to logits | P/N |
| 10 | Neurons | Redundancy (rank, dead, correlated) | `redundancy_summary` | Detect redundant neurons | N |
| 11 | Neurons | Mutual information | `neuron_mutual_information` | Nonlinear dependence | N |
| 12 | Surrogate | Multinomial logit with Wald/LR/AIC/BIC | `fit_multinomial_logit` | Statistical model of hidden layer | P |
| 13 | Surrogate | Drop-one LR tests | `drop_one_lr_tests` | Which neurons the surrogate needs | N |
| 14 | Surrogate | OLS with robust errors | `fit_ols` | Regression networks | N |
| 15 | Surrogate | Fidelity | `fidelity` | Surrogate vs network | N |
| 16 | Reduction | Neuron clustering | `make_cluster_model` | Group similar neurons | P |
| 17 | Reduction | PCA of neurons | `make_pca_model` | Leading components | P |
| 18 | Reduction | Least-squares compensated pruning | `compress_lsc`, `select_qr` | Narrower network, no retraining | N |
| 19 | Reduction | Baselines: ThiNet, OBS, merging, leverage, magnitude | `annstat.baselines` | Benchmarks | N |
| 20 | Reduction | Reduction path | `reduction_path` | Accuracy vs width | N |
| 21 | Validation | Calibration (ECE, Brier) | `calibration_report` | Probability quality | N |
| 22 | Validation | Split-conformal sets/intervals | `conformal_predict` | Guaranteed coverage | N |
| 23 | Validation | Linear CKA | `linear_cka` | Compare representations | N |
| 24 | Validation | Paired model comparison + McNemar | `compare_models` | Do two networks differ? | N |
| 25 | Comparison | Friedman, Nemenyi, Wilcoxon–Holm | `friedman_test`, `nemenyi_cd`, `compare_methods` | Compare methods over datasets | N |
| 26 | Multiplicity | Bonferroni, Holm, BH, BY | `annstat.multitest.adjust` | Control errors across many tests | N |
| 27 | Report | One-call audit | `StatisticalTuner` | Everything at once | N |
| 28 | Frameworks | sklearn, PyTorch, Keras, any | `SklearnMLPAdapter`, `from_torch`, `from_keras`, `FunctionalAdapter` | Use any network | N |

!!! info "Roadmap"
    Planned: SHAP/LIME wrappers, Sobol sensitivity, influence functions per neuron, Banach-space pruning criteria,
    information criteria for whole networks.
