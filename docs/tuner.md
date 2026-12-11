# The one-call audit

```python
tuner = A.StatisticalTuner(net, alpha=0.05, level=0.95, seed=0)
report = tuner.analyze(Xtr, ytr, Xte, yte,
                       n_boot=500, n_perm=100, reduction_ks=[3, 5, 8],
                       feature_names=names, class_names=classes)
report.to_markdown()
report.ablation, report.inputs, report.reduction, report.suggestions
```

`suggestions["weak_neurons"]` are neurons whose individual ablation does not significantly raise the loss;
`suggestions["dead_neurons"]` never activate. They are the natural candidates for pruning.
