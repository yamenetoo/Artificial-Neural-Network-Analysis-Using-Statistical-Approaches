# Performance intervals

```python
A.binomial_ci(successes=130, n=140, method="wilson")      # or "clopper-pearson"
A.accuracy_intervals(a, Xte, yte, level=0.95, B=1000)     # several valid intervals at once
A.bootstrap_metric(a, Xte, yte, scheme="resample_eval", B=500)
```

| Scheme | What is resampled | Needs `refit_fn` |
|---|---|---|
| `resample_eval` | the evaluation set | no |
| `oob_retrain` | train on a bootstrap sample, score out-of-bag | yes |
| `retrain` | retrain and score on a fixed test set | yes |

`CI` objects expose `estimate`, `lower`, `upper`, `level`.
