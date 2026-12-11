# التدقيق بنداء واحد

```python
tuner = A.StatisticalTuner(net, alpha=0.05, level=0.95, seed=0)
report = tuner.analyze(Xtr, ytr, Xte, yte,
                       n_boot=500, n_perm=100, reduction_ks=[3, 5, 8],
                       feature_names=names, class_names=classes)
report.to_markdown()
report.ablation, report.inputs, report.reduction, report.suggestions
```

`suggestions["weak_neurons"]` هي العصبونات التي لا ترفع إزالتها المنفردة الخسارة بدلالة إحصائية؛ و`suggestions["dead_neurons"]` لا تنشط أبداً. وهي المرشحة الطبيعية للتقليم.
