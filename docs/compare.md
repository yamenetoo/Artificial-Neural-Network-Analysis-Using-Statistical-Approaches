# Comparing methods and models

```python
A.compare_models(a1, a2, Xte, yte)        # paired bootstrap on the loss difference + McNemar
```

Across datasets or seeds:

```python
scores = pd.DataFrame(...)               # rows = datasets, columns = methods
A.friedman_test(scores)                  # omnibus
A.nemenyi_cd(k=5, n_blocks=12)           # critical difference
A.pairwise_wilcoxon(scores, control="lsc_qr")      # Holm-adjusted
A.compare_methods(scores)                # all of the above
```
