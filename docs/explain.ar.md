# الشرح والتحقق

```python
A.partial_dependence(a, X, feature=2)               # PD / ICE
A.neuron_mutual_information(H, y)
A.calibration_report(a, Xte, yte, n_bins=10)        # {"ece", "brier", "table"}
sets = A.conformal_predict(a, X_cal, y_cal, X_new, alpha=0.1)        # مجموعات تنبؤ
lo, hi = A.conformal_predict(a_reg, X_cal, y_cal, X_new, alpha=0.1)  # فترات الانحدار
A.linear_cka(a1.hidden(X), a2.hidden(X))            # تشابه التمثيلات
```

**التنبؤ المطابق (Conformal)** من نوع split: يجب أن تكون بيانات المعايرة منفصلة عن بيانات تدريب الشبكة. تستخدم مجموعات التصنيف الدرجة \(1-\hat p(\text{الفئة الحقيقية})\)، وتستخدم فترات الانحدار القيم المطلقة للبواقي. التغطية الهامشية لا تقل عن \(1-\alpha\).

**CKA** (Kornblith وآخرون، 2019) تساوي 1 للتمثيلات المتطابقة حتى الدوران والتحجيم، وتقارب 0 لغير المرتبطة.
