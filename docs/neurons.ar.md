# اختبارات العصبونات المخفية

```python
H, (W, b) = a.hidden(Xte), a.head()

A.class_separation_tests(H, yte)                    # Kruskal-Wallis لكل عصبون مع تعديل BH وحجم الأثر
A.ablation_importance(a, Xte, yte, mode="zero")     # ارتفاع الخسارة بـ bootstrap مزدوج لكل عصبون
A.contribution_tests(H, W)                          # اختبار شامل + مقارنات زوجية (3 فئات فأكثر)
A.redundancy_summary(H)                             # الرتبة الفعالة والعصبونات الميتة والمترابطة
A.neuron_mutual_information(H, yte)                 # اعتماد غير خطي مع الاستجابة
```

- **الإزالة (Ablation)** تحذف عصبوناً (`zero` أو `mean`) وتختبر ارتفاع الخسارة بفترة bootstrap مزدوجة. العصبونات التي لا تكون إزالتها دالّة إحصائياً مرشحة للتقليم.
- **التكرار** يعرض الرتبة الفعالة ونسبة المشاركة والعصبونات الميتة والأزواج شديدة الارتباط.
- **اختبارات المساهمة** تقارن \(h_k w_{kj}\) بين أعمدة المخرجات؛ و`paired=False` يعيد إنتاج اختبارات Mann–Whitney في الدفاتر الأصلية مع تعديل Holm.

الرسوم: `hidden_correlation_heatmap` و`neuron_dendrogram` و`importance_bars` و`reduction_curve` في `annstat.plots`.
