# إعادة إنتاج الورقة

تعيد السكربتات في `experiments/` توليد تجارب `paper/main.tex` وجداولها:

| السكربت | التجربة |
|---|---|
| `e1_ci_coverage.py` | تغطية الفترات والقانون الدقيق لخطأ CLT على المكررات |
| `e2_bootstrap_schemes.py` | مخططات bootstrap مع إعادة التدريب |
| `e3_multiplicity.py` | التعدد مع عصبونات مترابطة |
| `e4_reduction.py` و`e6_baselines.py` | الضغط مقابل خطوط الأساس |
| `e5_case_studies.py` | دراستا حالة Iris وIDC |
| `e7_torch_deep.py` | محوّل PyTorch على CNN وMLP عميقة |
| `e8_bound.py` | فحص حد الخطأ |
| `e9_cifar.py` و`gpu_suite.py` | تجارب GPU وCIFAR-10 |
| `e10_significance.py` | Friedman وNemenyi وWilcoxon-Holm |

دفاتر Colab في `notebooks/`. دفترا Iris وIDC الأصليان `Git_IrIsModel.ipynb` و`Git_IDCModel.ipynb` محفوظان دون تغيير.
