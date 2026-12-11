# Logistic surrogate

```python
sur = A.fit_multinomial_logit(a.hidden(Xtr), ytr, a.classes_)
sur.summary()                               # McFadden R2, AIC, BIC, likelihood-ratio test
A.fidelity(sur.predict(H), a.predict(Xte), yte)
A.drop_one_lr_tests(a.hidden(Xtr), ytr)     # which neurons the surrogate needs
A.fit_ols(a.hidden(Xtr), ytr_regression)    # regression version, robust (HC) errors
```

The surrogate is a Newton-Raphson maximum-likelihood fit (NumPy/SciPy, tiny ridge against quasi-separation)
with Wald confidence intervals. *Fidelity* measures how well the surrogate reproduces the network, not the truth.
