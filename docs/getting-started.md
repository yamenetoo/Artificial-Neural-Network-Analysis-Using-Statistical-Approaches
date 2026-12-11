# Installation and first audit

```bash
pip install annstat              # numpy, scipy, pandas, scikit-learn, matplotlib
pip install "annstat[torch]"     # optional PyTorch adapter
pip install "annstat[keras]"     # optional Keras adapter
```

## Audit a network in five lines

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

The report lists accuracy intervals, neuron/response association, ablation importance of each neuron
(paired bootstrap, BH-adjusted), redundancy (effective rank, dead and correlated neurons),
input permutation tests, a logistic surrogate, the compression path, and a list of
**pruning candidates**.

## Building blocks

```python
a = A.SklearnMLPAdapter(net)                  # wrap once, reuse everywhere
H = a.hidden(Xte)                             # last hidden layer activations
W, b = a.head()                               # output layer
A.ablation_importance(a, Xte, yte)            # which neurons matter?
small = A.compress_lsc(a.hidden(Xtr), W, b, A.select_qr(a.hidden(Xtr), 5), "classification", a.classes_)
print((small.predict(H) == yte).mean())       # accuracy of the 5-neuron network
```
