# Hidden-neuron tests

```python
H, (W, b) = a.hidden(Xte), a.head()

A.class_separation_tests(H, yte)                    # Kruskal-Wallis per neuron, BH-adjusted, effect size
A.ablation_importance(a, Xte, yte, mode="zero")     # paired bootstrap loss increase per neuron
A.contribution_tests(H, W)                          # omnibus + pairwise (3+ classes)
A.redundancy_summary(H)                             # effective rank, dead neurons, correlated pairs
A.neuron_mutual_information(H, yte)                 # nonlinear dependence with the response
```

- **Ablation** removes one neuron (`zero` or `mean`) and tests whether the loss rises, with a paired bootstrap interval. Neurons whose ablation is *not* significant are pruning candidates.
- **Redundancy** reports the effective rank, the participation ratio, dead neurons and highly correlated pairs.
- **Contribution tests** compare \(h_k w_{kj}\) across output columns; `paired=False` reproduces the notebooks' Mann–Whitney tests, Holm-adjusted.

Plots: `hidden_correlation_heatmap`, `neuron_dendrogram`, `importance_bars`, `reduction_curve` in `annstat.plots`.
