# Compression and pruning

```python
path = A.reduction_path(a, Xtr, ytr, Xte, yte, ks=[2, 4, 6, 8],
                        methods=("lsc_qr", "lsc_importance", "cluster_mean", "pca"))
```

| Method | Idea | Removes neurons? |
|---|---|---|
| `lsc_qr` | pivoted-QR subset + least-squares compensation | **yes** |
| `lsc_importance` | subset by ablation importance + compensation | **yes** |
| `lsc_medoid` | cluster medoids + compensation | **yes** |
| `cluster_mean` | cluster neurons, replace by group mean, refit head | no |
| `pca` | leading principal components, refit head | no |
| `thinet`, `obs`, `merge`, `lsc_leverage`, `weight_norm` | baselines in `annstat.baselines` | varies |

```python
keep = A.select_qr(a.hidden(Xtr), 6)
small = A.compress_lsc(a.hidden(Xtr), *a.head(), keep, "classification", a.classes_)
small.predict(a.hidden(Xte)); small.n_neurons_needed
```

No retraining is needed, and the result is exact whenever the removed neurons are affine functions of the kept ones.
