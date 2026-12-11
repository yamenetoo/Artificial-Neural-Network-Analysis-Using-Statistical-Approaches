# مقارنة الطرق والنماذج

```python
A.compare_models(a1, a2, Xte, yte)        # bootstrap مزدوج على فرق الخسارة + McNemar
```

عبر مجموعات بيانات أو بذور عشوائية:

```python
scores = pd.DataFrame(...)               # الصفوف = مجموعات البيانات، الأعمدة = الطرق
A.friedman_test(scores)                  # الاختبار الشامل
A.nemenyi_cd(k=5, n_blocks=12)           # الفرق الحرج
A.pairwise_wilcoxon(scores, control="lsc_qr")      # مع تعديل Holm
A.compare_methods(scores)                # كل ما سبق
```
