# كل الطرق في جدول واحد

الحالة: **P** = في الورقة (arXiv:2409.16426) ومعمَّمة هنا، **N** = جديدة في annstat.

| # | المحور | الطريقة | الدالة | الغرض | الحالة |
|---|---|---|---|---|---|
| 1 | الإطار | الشبكة كانحدار لامعلمي | `ModelAdapter` | أساس الاستدلال | P |
| 2 | المدخلات | اختبار تبديل المدخلات (BH) | `permutation_input_test` | أي المدخلات تُستخدم | P/N |
| 3 | المدخلات | الاعتماد الجزئي وICE | `partial_dependence` | شكل أثر كل مدخل | N |
| 4 | الأداء | فترة Wilson / Clopper–Pearson | `binomial_ci` | فترة دقة صادقة | N |
| 5 | الأداء | Bootstrap (3 مخططات) | `bootstrap_metric` و`accuracy_intervals` | أي مقياس وأي مخطط | P/N |
| 6 | الأداء | CLT على المكررات (للمطابقة فقط) | `clt_ci` و`bootstrap_interval` | إعادة إنتاج الدفاتر الأصلية | P |
| 7 | العصبونات | فصل الفئات (Kruskal–Wallis، الارتباط) | `class_separation_tests` | ارتباط العصبون بالاستجابة | P |
| 8 | العصبونات | الإزالة المزدوجة بـ bootstrap | `ablation_importance` | أهمية العصبون مع فترة ثقة | N |
| 9 | العصبونات | اختبارات المساهمة (Friedman/Wilcoxon، Mann–Whitney) | `contribution_tests` | مقارنة المساهمة في اللوغاريتمات | P/N |
| 10 | العصبونات | التكرار (الرتبة، الميتة، المترابطة) | `redundancy_summary` | كشف العصبونات المكررة | N |
| 11 | العصبونات | المعلومات المتبادلة | `neuron_mutual_information` | اعتماد غير خطي | N |
| 12 | النموذج البديل | لوجستي متعدد الحدود (Wald/LR/AIC/BIC) | `fit_multinomial_logit` | نموذج إحصائي للطبقة المخفية | P |
| 13 | النموذج البديل | اختبارات LR بحذف عصبون | `drop_one_lr_tests` | ما يحتاجه النموذج البديل | N |
| 14 | النموذج البديل | OLS بأخطاء متينة | `fit_ols` | شبكات الانحدار | N |
| 15 | النموذج البديل | الأمانة (Fidelity) | `fidelity` | البديل مقابل الشبكة | N |
| 16 | الضغط | تجميع العصبونات | `make_cluster_model` | جمع المتشابه | P |
| 17 | الضغط | PCA للعصبونات | `make_pca_model` | المركّبات الرئيسية | P |
| 18 | الضغط | تقليم بتعويض المربعات الصغرى | `compress_lsc` و`select_qr` | شبكة أضيق دون إعادة تدريب | N |
| 19 | الضغط | خطوط أساس: ThiNet وOBS ودمج وleverage وmagnitude | `annstat.baselines` | مقارنات مرجعية | N |
| 20 | الضغط | مسار الضغط | `reduction_path` | الدقة مقابل العرض | N |
| 21 | التحقق | المعايرة (ECE وBrier) | `calibration_report` | جودة الاحتمالات | N |
| 22 | التحقق | تنبؤ مطابق (split) | `conformal_predict` | تغطية مضمونة | N |
| 23 | التحقق | CKA الخطي | `linear_cka` | مقارنة التمثيلات | N |
| 24 | التحقق | مقارنة نموذجين + McNemar | `compare_models` | هل تختلف شبكتان؟ | N |
| 25 | المقارنة | Friedman وNemenyi وWilcoxon–Holm | `friedman_test` و`nemenyi_cd` و`compare_methods` | مقارنة الطرق عبر مجموعات بيانات | N |
| 26 | التعدد | Bonferroni وHolm وBH وBY | `annstat.multitest.adjust` | ضبط الخطأ عبر اختبارات كثيرة | N |
| 27 | التقرير | تدقيق بنداء واحد | `StatisticalTuner` | كل شيء معاً | N |
| 28 | الأطر | sklearn وPyTorch وKeras وأي إطار | `SklearnMLPAdapter` و`from_torch` و`from_keras` و`FunctionalAdapter` | استخدام أي شبكة | N |

!!! info "خارطة الطريق"
    مخطط له: أغلفة SHAP/LIME، وحساسية Sobol، ودوال التأثير (influence) لكل عصبون، ومعايير تقليم في فضاء Banach، ومعايير معلومات للشبكة كاملة.
