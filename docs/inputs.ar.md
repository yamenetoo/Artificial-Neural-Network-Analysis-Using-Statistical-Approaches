# أهمية المدخلات

```python
df = A.permutation_input_test(a, Xte, yte, n_perm=200, feature_names=names)
df.sort_values("loss_increase", ascending=False).head()
```

**الفرضية الصفرية:** الشبكة المدرَّبة لا تستخدم السمة \(j\). يكسر تبديل العمود علاقته بالاستجابة؛ وقيمة p هي \((1+\#\{\text{الخسارة المبدَّلة}\le\text{الخسارة الأصلية}\})/(R+1)\) مع تعديل Benjamini–Hochberg.
هذا يختبر *اعتماد النموذج المقدَّر*، لا العلاقة في المجتمع؛ ومع مدخلات شديدة الارتباط ينتج التبديل عينات غير واقعية.

```python
gridded = A.partial_dependence(a, Xte, feature=3, n_grid=25)          # منحنى الاعتماد الجزئي
gridded, ice = A.partial_dependence(a, Xte, 3, ice=True)               # + المنحنيات الفردية
```
