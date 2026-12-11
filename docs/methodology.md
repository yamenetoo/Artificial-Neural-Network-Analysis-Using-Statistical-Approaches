# Concepts and methodology

## The network as a regression model

For a network with last hidden layer \(h(x)\in\mathbb R^k\) and output layer \((W,b)\), the prediction is
\(\hat y(x)=\sigma(W^\top h(x)+b)\). The hidden layer is a **learned feature map**, so the network is a
(parametric-in-\(h\), nonparametric-in-\(x\)) regression, and standard statistical tools apply to the
fitted \(h\): tests of association with the response, surrogate regressions, ablation, clustering and PCA.

## Pipeline

1. **Performance with an honest interval** – Wilson/Clopper–Pearson for accuracy, three bootstrap schemes for any metric.
2. **Input significance** – permuting a feature and testing whether the loss rises (model reliance).
3. **Neuron significance** – Kruskal–Wallis (classification) or correlation (regression) between each neuron and the response; paired bootstrap ablation.
4. **Contribution tests** – do neurons contribute differently to the output logits? (Friedman/Wilcoxon, Holm.)
5. **Surrogate** – a multinomial logit (or OLS) on the hidden neurons gives Wald intervals, a likelihood-ratio test, McFadden \(R^2\), AIC/BIC.
6. **Compression** – cluster/PCA of neurons, or **least-squares compensated pruning**: keep a subset \(S\) and absorb every removed neuron \(P\) through \(h_P\approx B_0+B_S h_S\); the new head is \(W_S+B_SW_P\). Exact when the removed neurons are affine in the kept ones.
7. **Validation** – calibration, conformal prediction, comparison of two networks.

## Multiplicity

Each family of neuron or input tests is adjusted by default (BH for exploratory screens, Holm where
family-wise control is needed). Disable or change with the `correction` argument.

!!! warning "Known pitfall of the original notebooks"
    Do not use `clt_ci` on bootstrap replicates as a confidence interval for accuracy. Its half-width is
    \(t\,s/\sqrt B\) and shrinks with the number of replicates; the real coverage is roughly
    \(2\Phi(1.96/\sqrt B)-1\) (about 5 % for \(B=1000\)). Use `binomial_ci` or `bootstrap_metric`.

!!! note "Honest compression accounting"
    `cluster` and `pca` reductions shrink the output head but still need all \(k\) neurons at inference
    (`n_neurons_needed` stays \(k\)); only `compress_lsc` removes neurons that must be computed.
