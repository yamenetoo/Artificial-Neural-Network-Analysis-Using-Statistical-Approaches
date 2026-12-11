# Adapters

All analyses need three things from a network: the last-hidden-layer activations, the output layer
`(W, b)` and the task. An adapter provides them.

=== "scikit-learn"

    ```python
    a = A.SklearnMLPAdapter(fitted_mlp)     # MLPClassifier or MLPRegressor, any depth
    ```

=== "PyTorch"

    ```python
    a = A.from_torch(model, hidden_module=model.act, head_module=model.out,
                     task="classification", classes=[0, 1, 2])
    ```
    `hidden_module` is the module whose **output** is the post-activation last hidden layer.

=== "Keras"

    ```python
    a = A.from_keras(model, hidden_layer="dense_1", task="classification", classes=[0, 1])
    ```

=== "Anything else"

    ```python
    a = A.FunctionalAdapter(hidden_fn=lambda X: features(X), W=W, b=b, task="regression")
    ```

Binary single-logit heads are symmetrised automatically. Pass `refit_fn` to enable the retraining
bootstrap schemes.

!!! note
    The scikit-learn path is covered by the automated tests. The PyTorch adapter was exercised on a CNN
    and a 3-hidden-layer MLP; the Keras adapter has not yet been run in CI.
