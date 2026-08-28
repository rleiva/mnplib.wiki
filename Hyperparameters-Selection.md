# Hyperparameter Selection

Nescience measures how well a dataset, a target variable, and a model work together to provide an adequate description of a learning problem.

In `mnplib` nescience is decomposed into four components:

* **Deficiency**, which measures how much relevant target information is missing from the selected input representation.
* **Surplus**, which measures how much information in the selected representation is unrelated to the target.
* **Inaccuracy**, which measures the discrepancy between the observed target values and the model predictions.
* **Surfeit**, which measures unnecessary complexity in the model description.

This makes nescience useful not only for model evaluation, but also for model selection and hyperparameter selection. A model with excellent predictive performance is not always the best model according to the Minimum Nescience Principle. If the model requires an unnecessarily complex description, or if it relies on a poor representation of the target, its total nescience may still be high.

The goal is to find the model configuration that achieves the best balance between representation quality, prediction quality, and model simplicity.

## Hyperparameter Search

In this example, we train a `DecisionTreeClassifier` on the `digits` dataset. We are interested in selecting the value of the hyperparameter `max_depth`, which controls the maximum depth of the tree.

A shallow tree may be too simple and produce inaccurate predictions. A very deep tree may fit the training data too closely and produce a more complex model description. Nescience provides a way to compare these alternatives using a single criterion.

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X, y = load_digits(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=1,
)
```

We now train one decision tree for each candidate value of `max_depth`.

```python
depths = range(1, 21)

models = []

for depth in depths:

    tree = DecisionTreeClassifier(
        max_depth=depth,
        min_samples_leaf=5,
        random_state=1,
    )

    tree.fit(X_train, y_train)

    models.append(tree)
```

In ordinary machine learning workflows, these models could be compared using test accuracy or cross-validation. In `mnplib`, we can also evaluate them using nescience.

The exact evaluation workflow depends on the model artifacts available in the library. In version 2, higher-level AutoML components evaluate candidate models using the four nescience components: deficiency, surplus, inaccuracy, and surfeit.

A typical result table contains columns such as:

```python
[
    "candidate",
    "nescience",
    "deficiency",
    "surplus",
    "inaccuracy",
    "surfeit",
    "native_estimator_score",
    "hyperparameters",
]
```

The candidate with the lowest nescience is the preferred model according to the Minimum Nescience Principle.

## Manual Comparison with a Result Table

The following example illustrates the type of table we want to obtain when comparing hyperparameter values.

```python
import pandas as pd

rows = []

for depth, model in zip(depths, models):

    predictions = model.predict(X_test)

    rows.append(
        {
            "max_depth": depth,
            "test_accuracy": model.score(X_test, y_test),
            "n_leaves": model.get_n_leaves(),
            "tree_depth": model.get_depth(),
        }
    )

results = pd.DataFrame(rows)

results
```

This table gives a conventional view of the hyperparameter search. It shows how accuracy and tree size change as `max_depth` increases.

A nescience-based table extends this idea by adding the information-theoretic components:

```python
results[
    [
        "max_depth",
        "nescience",
        "deficiency",
        "surplus",
        "inaccuracy",
        "surfeit",
        "test_accuracy",
    ]
]
```

The preferred value of `max_depth` is the one with the lowest `nescience`, not necessarily the one with the highest training accuracy.

## Hyperparameter Selection with AutoML

In `mnplib` version 2, the recommended way to perform model selection is to use the AutoML estimators when possible.

For classification problems, use `NescienceClassifier`:

```python
from mnplib.classifier import NescienceClassifier

model = NescienceClassifier(
    random_state=1,
)

model.fit(X_train, y_train)
```

The selected model can be inspected with:

```python
model.get_model()
```

The nescience components of the selected model can be obtained with:

```python
model.components()
```

The evaluated candidates can be inspected with:

```python
results = model.results_dataframe()

results
```

For example:

```python
results[
    [
        "candidate",
        "family",
        "hyperparameters",
        "nescience",
        "deficiency",
        "surplus",
        "inaccuracy",
        "surfeit",
        "native_estimator_score",
        "selected_features",
        "n_features_selected",
    ]
]
```

This table allows us to understand why a model was selected. A candidate may have very good predictive accuracy but high surfeit. Another candidate may be slightly less accurate but much simpler. The Minimum Nescience Principle selects the candidate that best balances all components.

## Comparing with Cross-Validation

Cross-validation estimates how well a model is expected to generalize to unseen data. It is a very useful and widely used method.

Nescience answers a different question. It asks how adequate a representation-description pair is, taking into account the selected data representation, the model predictions, and the complexity of the model description.

The following code computes a conventional cross-validation curve for the same `max_depth` values:

```python
from sklearn.model_selection import cross_val_score

cross_validation_error = []

for depth in depths:

    tree = DecisionTreeClassifier(
        max_depth=depth,
        min_samples_leaf=5,
        random_state=1,
    )

    scores = cross_val_score(
        tree,
        X,
        y,
        cv=10,
    )

    cross_validation_error.append(1.0 - scores.mean())
```

We can visualize the result:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4))

plt.plot(
    list(depths),
    cross_validation_error,
    marker="o",
    label="Cross-validation error",
)

plt.xlabel("max_depth")
plt.ylabel("Error")
plt.title("Cross-validation error by tree depth")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

A nescience curve can be plotted in the same way when the candidate results include a `nescience` column:

```python
plt.figure(figsize=(8, 4))

plt.plot(
    results["max_depth"],
    results["nescience"],
    marker="o",
    label="Nescience",
)

plt.xlabel("max_depth")
plt.ylabel("Nescience")
plt.title("Nescience by tree depth")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

Both approaches can be useful. Cross-validation focuses on predictive generalization. Nescience focuses on the adequacy of the whole representation-description pair.

In practice, it is often useful to compare both views. A good model should usually have low predictive error, low inaccuracy, low surfeit, and a reliable representation of the target.

## Interpretation

Nescience-based hyperparameter selection should not be understood as a replacement for every validation method. Instead, it provides a complementary way to evaluate model configurations.

A hyperparameter setting can be problematic for different reasons:

* It may produce high **deficiency**, because the selected representation does not contain enough target-relevant information.
* It may produce high **surplus**, because the representation contains too much target-irrelevant information.
* It may produce high **inaccuracy**, because the model predictions are poor.
* It may produce high **surfeit**, because the model description is unnecessarily complex.

The preferred hyperparameter setting is the one that minimizes the overall nescience of the model. This makes the selection criterion more informative than predictive performance alone.

For example, a very deep decision tree may achieve low training error, but it may also have high surfeit because its description contains many unnecessary branches. A shallower tree may have slightly higher inaccuracy but much lower surfeit, making it preferable according to the Minimum Nescience Principle.

This is the central idea of hyperparameter selection with `mnplib`: choose the model configuration that provides the best balance between predictive adequacy, representational adequacy, and descriptive simplicity.

For more uses of the `Nescience` class see the following blog entries:

* Evolution of Nescience (TBD)
* Model Selection with Nescience (TBD)
* Hyperparameters Grid search with Nescience (TBD)

