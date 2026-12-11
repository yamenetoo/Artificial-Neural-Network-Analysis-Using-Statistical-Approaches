# Input significance

```python
df = A.permutation_input_test(a, Xte, yte, n_perm=200, feature_names=names)
df.sort_values("loss_increase", ascending=False).head()
```

**Null:** the trained network does not use feature \(j\). Permuting the column breaks its relation to the response;
the p-value is \((1+\#\{\text{permuted loss}\le\text{base loss}\})/(R+1)\), adjusted by Benjamini–Hochberg.
This tests the *fitted model's reliance*, not the population relation; with strongly correlated inputs permutation
creates unrealistic samples.

```python
gridded = A.partial_dependence(a, Xte, feature=3, n_grid=25)          # PD curve
gridded, ice = A.partial_dependence(a, Xte, 3, ice=True)               # + individual curves
```
