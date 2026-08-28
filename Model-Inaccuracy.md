# Inaccuracy

Inaccuracy measures the discrepancy between the observed target values and the predictions produced by a model.

In conventional machine learning, model quality is often summarized with task-specific metrics such as accuracy, mean squared error, F1 score, or \(R^2\). These metrics are useful, but they are not always directly comparable across different types of problems. Inaccuracy provides a normalized information-based measure of predictive error. It estimates how difficult it is to reconstruct the real target values from the predictions, and how difficult it is to reconstruct the predictions from the real target values.

Another way to interpret inaccuracy is as the amount of correction required to fix the errors made by the model. A model with low inaccuracy produces predictions that contain most of the relevant information in the target. A model with high inaccuracy produces predictions that are far from the observed target values.

In `mnplib`, inaccuracy is one of the four components of nescience:

- **Deficiency**, which measures how much relevant target information is missing from the features used by the model.
- **Surplus**, which measures how much information in those features is unrelated to the target.
- **Inaccuracy**, which measures the discrepancy between predicted and observed target values.
- **Surfeit**, which measures unnecessary complexity in the model description.

The `Inaccuracy` class and the `inaccuracy_score()` functional interface allow you to compute the inaccuracy of a set of predictions with respect to a target vector.

## Model Evaluation

For this example, we train a `DecisionTreeClassifier` to classify the `digits` dataset. The dataset contains 8 × 8 grayscale images of handwritten digits. Each observation has 64 numeric features, and the target identifies one of ten digit classes.

We first load the dataset and split it into training and test subsets:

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

Now we fit a decision tree. We use `min_samples_leaf=5` to avoid very small leaves and reduce the risk of overfitting.

```python
tree = DecisionTreeClassifier(
    min_samples_leaf=5,
    random_state=1,
)

tree.fit(X_train, y_train)
```

The model can now be evaluated using ordinary accuracy:

```python
accuracy = tree.score(X_test, y_test)

print(f"Test accuracy: {accuracy:.4f}")
```

Accuracy measures the fraction of correctly classified observations. Inaccuracy measures the information discrepancy between the real target values and the predictions.

```python
from mnplib.inaccuracy import inaccuracy_score

predictions = tree.predict(X_test)

model_inaccuracy = inaccuracy_score(
    y_test,
    predictions,
)

print(f"Test inaccuracy: {model_inaccuracy:.4f}")
```

Lower values are better. A value close to zero means that the predictions are very close to the target values from the point of view of the empirical code-length approximation used by `mnplib`.

## Training Inaccuracy and Test Inaccuracy

It is often useful to compare the inaccuracy on the training data and on an external test set.

```python
train_predictions = tree.predict(X_train)
test_predictions = tree.predict(X_test)

train_inaccuracy = inaccuracy_score(
    y_train,
    train_predictions,
)

test_inaccuracy = inaccuracy_score(
    y_test,
    test_predictions,
)

print(f"Training inaccuracy: {train_inaccuracy:.4f}")
print(f"Test inaccuracy:     {test_inaccuracy:.4f}")
```

If the training inaccuracy is much lower than the test inaccuracy, the model may be overfitting the training data. This is analogous to comparing training and test accuracy, but inaccuracy has the advantage of being expressed on the same normalized scale as the other nescience components.

## Inaccuracy of Predictions

The inaccuracy metric works directly with predictions. This means that it can be used with any model, not only with models implemented in scikit-learn.

For example, once you have a vector of predictions:

```python
predictions = tree.predict(X_test)
```

you can compute its inaccuracy directly:

```python
prediction_inaccuracy = inaccuracy_score(
    y_test,
    predictions,
)

print(f"Prediction inaccuracy: {prediction_inaccuracy:.4f}")
```

This is the recommended workflow when using external models, custom algorithms, saved predictions, or models implemented outside scikit-learn.

## Regression Example

Inaccuracy can also be applied to regression problems. In this case, numeric target values and numeric predictions are discretized before empirical code lengths are computed.

The following example uses the diabetes regression dataset included with scikit-learn:

```python
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from mnplib.inaccuracy import inaccuracy_score

X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=1,
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

regression_inaccuracy = inaccuracy_score(
    y_test,
    predictions,
    n_bins="auto",
)

print(f"Regression inaccuracy: {regression_inaccuracy:.4f}")
```

For numeric targets, the choice of discretization resolution matters. The default `"auto"` option selects a reasonable number of bins from the sample size. This makes the metric easy to use in ordinary workflows while keeping the empirical representation finite.

## Comparing Models

Inaccuracy can be used to compare several models trained on the same task.

```python
from sklearn.tree import DecisionTreeClassifier

leaf_sizes = [1, 2, 5, 10, 20]

rows = []

for min_samples_leaf in leaf_sizes:

    model = DecisionTreeClassifier(
        min_samples_leaf=min_samples_leaf,
        random_state=1,
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    rows.append(
        {
            "min_samples_leaf": min_samples_leaf,
            "accuracy": model.score(X_test, y_test),
            "inaccuracy": inaccuracy_score(y_test, predictions),
        }
    )
```

The results can be displayed as a table:

```python
import pandas as pd

results = pd.DataFrame(rows)

results
```

A model with higher accuracy will often have lower inaccuracy, but the two quantities should not be interpreted as identical. Accuracy counts exact classification hits. Inaccuracy measures the information discrepancy between the target vector and the prediction vector.

## Inaccuracy in AutoML

In `mnplib` version 2, inaccuracy is also used internally by the AutoML estimators.

For example, `NescienceClassifier` and `NescienceRegressor` evaluate candidate models using several components at the same time:

```python
from mnplib.classifier import NescienceClassifier

model = NescienceClassifier(random_state=1)
model.fit(X_train, y_train)

components = model.components()

components
```

The returned dictionary contains the nescience components of the selected model:

```python
{
    "deficiency": ...,
    "surplus": ...,
    "inaccuracy": ...,
    "surfeit": ...,
}
```

You can also inspect all evaluated candidates:

```python
results = model.results_dataframe()

results[
    [
        "candidate",
        "nescience",
        "deficiency",
        "surplus",
        "inaccuracy",
        "surfeit",
        "native_estimator_score",
    ]
]
```

This table helps explain why a candidate was selected. A model with very low inaccuracy is not always the best model according to the Minimum Nescience Principle. It may use a poor representation of the target, or it may require an unnecessarily complex model description. The selected model is the one that achieves the best balance among all nescience components.

## Interpretation

Inaccuracy should be interpreted as a measure of predictive discrepancy.

- Low inaccuracy means that the predictions preserve most of the information contained in the target.
- High inaccuracy means that the predictions fail to reconstruct the target adequately.
- A model with low training inaccuracy and much higher test inaccuracy may be overfitting.
- A model with moderately higher inaccuracy may still be preferable if it has much lower surplus or surfeit.

Inaccuracy is therefore not a replacement for all conventional evaluation metrics. Instead, it provides an information-based component that can be combined with miscoding and surfeit to evaluate models according to the Minimum Nescience Principle.

For more information about the inaccuracy class see the following blog entries:

 * Score vs. Inaccuracy (TBD)
 * Influence of the Shape of Errors (TBD)
 * Dealing with Imbalanced Datasets (TBD)
