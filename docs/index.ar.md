# annstat

تفتح **annstat** "الصندوق الأسود" للشبكة العصبية المدرَّبة بأدوات الإحصاء الكلاسيكي: فترات الثقة، واختبارات الفرضيات مع ضبط التعدد، وإعادة المعاينة (bootstrap)، والنماذج البديلة، والضغط المبني على أساس نظري. تعمل على **أي عدد من الطبقات المخفية**، وعلى **التصنيف والانحدار**، وعلى نماذج **scikit-learn وPyTorch وKeras** عبر محوّل (adapter) صغير.

تعمّم الحزمة الشيفرة المرافقة لورقة *Statistical tuning of artificial neural network*
(Al-Mohamad وBevrani وHaydari، [arXiv:2409.16426](https://arxiv.org/abs/2409.16426)).

![overview](assets/overview.png)

```python
import annstat as A
report = A.StatisticalTuner(fitted_mlp).analyze(X_train, y_train, X_test, y_test, reduction_ks=[3, 5, 8])
print(report.to_markdown())
```

## ماذا تقدّم الحزمة

| السؤال | الأداة |
|---|---|
| ما دقة الشبكة، مع فترة ثقة صادقة؟ | `binomial_ci` و`bootstrap_metric` و`accuracy_intervals` |
| أي **المدخلات** تستخدمها الشبكة فعلاً؟ | `permutation_input_test` و`partial_dependence` |
| أي **العصبونات المخفية** مهمة، وهل هي مكررة؟ | `ablation_importance` و`class_separation_tests` و`contribution_tests` و`redundancy_summary` و`neuron_mutual_information` |
| ماذا تقول الطبقة المخفية عن الاستجابة؟ | `fit_multinomial_logit` و`fit_ols` و`drop_one_lr_tests` |
| هل يمكن جعل الشبكة **أصغر** دون إعادة تدريب؟ | `compress_lsc` و`reduction_path` و`make_cluster_model` و`make_pca_model` |
| هل الاحتمالات والمجموعات **موثوقة**؟ | `calibration_report` و`conformal_predict` |
| هل تختلف شبكتان؟ هل تختلف طريقتان؟ | `compare_models` و`linear_cka` و`friedman_test` و`compare_methods` |
| كل شيء في نداء واحد | `StatisticalTuner(...).analyze(...)` |

تُضبط كل عائلة من قيم p للتعدد افتراضياً (Holm وBenjamini–Hochberg وBenjamini–Yekutieli). راجع [جدول الطرق الكامل](methods.md).

## مبادئ التصميم

1. **إحصاء صادق.** الفترات صحيحة بالبناء، وأخطاء دفاتر الملاحظات الأصلية موثقة ومصحَّحة.
2. **مستقلة عن الإطار.** واجهة محوّل واحدة، وscikit-learn يعمل مباشرة.
3. **ضغط دون إعادة تدريب.** التعويض بالمربعات الصغرى يعطي شبكة أضيق فعلاً.
4. **مختبَرة وقابلة لإعادة الإنتاج.** اختبارات آلية على Python 3.10–3.13، ولكل شكل في الورقة سكربت.
