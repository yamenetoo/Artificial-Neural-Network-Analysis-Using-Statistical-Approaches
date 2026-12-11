# التثبيت وأول تدقيق

```bash
pip install annstat              # numpy, scipy, pandas, scikit-learn, matplotlib
pip install "annstat[torch]"     # محوّل PyTorch (اختياري)
pip install "annstat[keras]"     # محوّل Keras (اختياري)
```

## تدقيق شبكة في خمسة أسطر

```python
import warnings; warnings.filterwarnings("ignore")
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import annstat as A

d = load_breast_cancer()
Xtr, Xte, ytr, yte = train_test_split(d.data, d.target, test_size=0.3, random_state=1, stratify=d.target)
sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
net = MLPClassifier(hidden_layer_sizes=(12,), max_iter=3000, random_state=0).fit(Xtr, ytr)

report = A.StatisticalTuner(net).analyze(Xtr, ytr, Xte, yte, reduction_ks=[3, 6, 9],
                                         feature_names=d.feature_names)
print(report.to_markdown())
```

يضم التقرير: فترات الدقة، وارتباط العصبونات بالاستجابة، وأهمية الإزالة (ablation) لكل عصبون (bootstrap مزدوج بتعديل BH)، والتكرار (الرتبة الفعالة والعصبونات الميتة والمترابطة)، واختبارات تبديل المدخلات، والنموذج اللوجستي البديل، ومسار الضغط، وقائمة **العصبونات المرشحة للحذف**.

## اللبنات الأساسية

```python
a = A.SklearnMLPAdapter(net)                  # غلّف مرة واحدة وأعد الاستخدام
H = a.hidden(Xte)                             # تنشيطات آخر طبقة مخفية
W, b = a.head()                               # طبقة المخرجات
A.ablation_importance(a, Xte, yte)            # أي العصبونات مهم؟
small = A.compress_lsc(a.hidden(Xtr), W, b, A.select_qr(a.hidden(Xtr), 5), "classification", a.classes_)
print((small.predict(H) == yte).mean())       # دقة الشبكة ذات 5 عصبونات
```
