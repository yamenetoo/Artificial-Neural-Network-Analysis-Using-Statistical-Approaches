# فترات الأداء

```python
A.binomial_ci(successes=130, n=140, method="wilson")      # أو "clopper-pearson"
A.accuracy_intervals(a, Xte, yte, level=0.95, B=1000)     # عدة فترات صحيحة معاً
A.bootstrap_metric(a, Xte, yte, scheme="resample_eval", B=500)
```

| المخطط | ما الذي يُعاد سحبه | يحتاج `refit_fn` |
|---|---|---|
| `resample_eval` | مجموعة التقييم | لا |
| `oob_retrain` | تدريب على عينة bootstrap والتقييم على الباقي | نعم |
| `retrain` | إعادة التدريب والتقييم على مجموعة اختبار ثابتة | نعم |

كائنات `CI` تعرض `estimate` و`lower` و`upper` و`level`.
