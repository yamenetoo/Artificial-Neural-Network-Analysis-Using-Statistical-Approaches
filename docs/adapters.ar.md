# المحوّلات (Adapters)

تحتاج كل التحليلات إلى ثلاثة أشياء من الشبكة: تنشيطات آخر طبقة مخفية، وطبقة المخرجات `(W, b)`، ونوع المهمة. يوفّرها المحوّل.

=== "scikit-learn"

    ```python
    a = A.SklearnMLPAdapter(fitted_mlp)     # MLPClassifier أو MLPRegressor بأي عمق
    ```

=== "PyTorch"

    ```python
    a = A.from_torch(model, hidden_module=model.act, head_module=model.out,
                     task="classification", classes=[0, 1, 2])
    ```
    `hidden_module` هو الوحدة التي **مخرجها** آخر طبقة مخفية بعد دالة التنشيط.

=== "Keras"

    ```python
    a = A.from_keras(model, hidden_layer="dense_1", task="classification", classes=[0, 1])
    ```

=== "أي إطار آخر"

    ```python
    a = A.FunctionalAdapter(hidden_fn=lambda X: features(X), W=W, b=b, task="regression")
    ```

رأس المخرجات الثنائي ذو اللوجيت الواحد يُحوَّل تلقائياً إلى عمودين. مرّر `refit_fn` لتفعيل مخططات bootstrap مع إعادة التدريب.

!!! note
    مسار scikit-learn مغطّى بالاختبارات الآلية. جُرِّب محوّل PyTorch على شبكة CNN وشبكة MLP بثلاث طبقات مخفية، ولم يُشغَّل محوّل Keras بعد في CI.
