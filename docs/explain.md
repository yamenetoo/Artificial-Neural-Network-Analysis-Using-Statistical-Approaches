# Explanation and validation

```python
A.partial_dependence(a, X, feature=2)               # PD / ICE
A.neuron_mutual_information(H, y)
A.calibration_report(a, Xte, yte, n_bins=10)        # {"ece", "brier", "table"}
sets = A.conformal_predict(a, X_cal, y_cal, X_new, alpha=0.1)   # prediction sets
lo, hi = A.conformal_predict(a_reg, X_cal, y_cal, X_new, alpha=0.1)  # regression intervals
A.linear_cka(a1.hidden(X), a2.hidden(X))            # representation similarity
```

**Conformal prediction** is split-conformal: calibration data must be disjoint from the training data.
Classification sets use the score \(1-\hat p(\text{true class})\); regression intervals use absolute residuals.
Marginal coverage is at least \(1-\alpha\).

**CKA** (Kornblith et al., 2019) is 1 for identical representations up to rotation and scale, near 0 for unrelated ones.
