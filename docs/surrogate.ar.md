# النموذج اللوجستي البديل

```python
sur = A.fit_multinomial_logit(a.hidden(Xtr), ytr, a.classes_)
sur.summary()                               # McFadden R2 وAIC وBIC واختبار نسبة الأرجحية
A.fidelity(sur.predict(H), a.predict(Xte), yte)
A.drop_one_lr_tests(a.hidden(Xtr), ytr)     # أي العصبونات يحتاجها النموذج البديل
A.fit_ols(a.hidden(Xtr), ytr_regression)    # نسخة الانحدار بأخطاء متينة (HC)
```

النموذج البديل تقدير أرجحية عظمى بطريقة Newton-Raphson (NumPy/SciPy مع حد ridge صغير ضد الفصل شبه التام) مع فترات ثقة Wald. تقيس *الأمانة (fidelity)* مدى إعادة النموذج البديل إنتاجَ الشبكة، لا الحقيقة.
