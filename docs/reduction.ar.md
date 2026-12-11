# الضغط والتقليم

```python
path = A.reduction_path(a, Xtr, ytr, Xte, yte, ks=[2, 4, 6, 8],
                        methods=("lsc_qr", "lsc_importance", "cluster_mean", "pca"))
```

| الطريقة | الفكرة | تُزيل عصبونات؟ |
|---|---|---|
| `lsc_qr` | مجموعة جزئية بـ QR المحوري + تعويض بالمربعات الصغرى | **نعم** |
| `lsc_importance` | مجموعة جزئية حسب أهمية الإزالة + تعويض | **نعم** |
| `lsc_medoid` | ممثلو العناقيد + تعويض | **نعم** |
| `cluster_mean` | تجميع العصبونات واستبدال كل مجموعة بمتوسطها وإعادة ضبط الرأس | لا |
| `pca` | المركّبات الأساسية الرئيسية وإعادة ضبط الرأس | لا |
| `thinet` و`obs` و`merge` و`lsc_leverage` و`weight_norm` | خطوط أساس في `annstat.baselines` | تختلف |

```python
keep = A.select_qr(a.hidden(Xtr), 6)
small = A.compress_lsc(a.hidden(Xtr), *a.head(), keep, "classification", a.classes_)
small.predict(a.hidden(Xte)); small.n_neurons_needed
```

لا حاجة لإعادة التدريب، والنتيجة دقيقة حين تكون العصبونات المحذوفة دوالّ تآلفية في المحتفَظ بها.
