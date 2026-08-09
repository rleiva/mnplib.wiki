# Auto Classification

The `NescienceClassifier` class provides an AutoML-style approach to supervised classification based on the [*[minimum nescience principle](https://www.amazon.com/dp/B0GZH1FZ9J)*].

Rather than selecting a model solely according to predictive accuracy, it evaluates each candidate using four components:

* **Deficiency**, which measures how much relevant target information is missing from the features used by the model.
* **Surplus**, which measures how much information in those features is unrelated to the target.
* **Inaccuracy**, which measures the discrepancy between the predicted and observed target values.
* **Surfeit**, which measures unnecessary complexity or redundancy in the model description.

These components are aggregated into a single nescience value, and the candidate with the lowest nescience is selected.

The classifier can therefore perform three related tasks:

1. Compare different families of classification models.
2. Compare alternative hyperparameter configurations within each family.
3. Account for the subset of features actually used by each candidate.

A major advantage of this approach is its computational efficiency. Many AutoML systems obtain strong predictive performance by training large numbers of models, repeatedly evaluating them through cross-validation, and combining several of them into an ensemble. Although effective, this process can require substantial computing time and memory.

`NescienceClassifier` follows a more economical strategy:

* It selects a **single model** rather than constructing an ensemble.
* It does not require internal cross-validation to rank fitted candidates, because model selection is based directly on nescience.
* It can use a **greedy search strategy** to explore hyperparameter configurations, retaining changes that reduce nescience instead of exhaustively evaluating every possible combination.

These design choices reduce the number of models that must be fitted and evaluated. As a result, `NescienceClassifier` can be substantially faster than AutoML workflows based on exhaustive search, repeated cross-validation, and model ensembles, particularly when the candidate space is large.

The final result is a conventional fitted scikit-learn estimator rather than a complex ensemble or proprietary prediction pipeline. The selected model can therefore be inspected, interpreted, reused, further tuned, exported, or deployed independently of `mnplib`.

## Handwritten Digit Classification

This tutorial applies `NescienceClassifier` to the handwritten-digits dataset included with scikit-learn.

The dataset contains 8 × 8 grayscale images of handwritten digits. Each observation has 64 numeric features representing the intensity of the pixels, and the target identifies one of ten digit classes.

### Loading and splitting the data

First, load the dataset and reserve part of it for external evaluation:

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=1,
)
```

The stratified split preserves approximately the same class distribution in the training and test subsets.

`NescienceClassifier` does not create an internal training and validation split because such a split is not required by its model-selection principle. The theory of nescience addresses overfitting directly by evaluating not only predictive inaccuracy but also irrelevant input information and unnecessary model complexity. It can therefore fit and compare candidate models using the complete representation supplied to `fit()`, rather than reserving part of the available data for internal validation. The test subset created above remains useful as an independent external check of the selected model’s generalization performance.

### Fitting the classifier

Create and fit the automatic classifier:

```python
from mnplib.classifier import NescienceClassifier

model = NescienceClassifier(random_state=1)
model.fit(X_train, y_train)
```

During fitting, the classifier:

1. Fits every candidate estimator on the training data.
2. Generates predictions for the training representation.
3. Determines which features each candidate uses.
4. Produces a canonical textual description of each fitted model.
5. Computes deficiency, surplus, inaccuracy, surfeit, and total nescience.
6. Selects the candidate with the lowest nescience.

To display the results of each candidate while fitting, enable verbose output:

```python
model = NescienceClassifier(
    random_state=1,
    verbose=1,
)

model.fit(X_train, y_train)
```

### Evaluating the selected model

The `score()` method returns the native score of the selected scikit-learn classifier. For the currently supported classifiers, this is conventional classification accuracy:

```python
test_accuracy = model.score(X_test, y_test)
selected_model = model.get_model()

print(f"Test accuracy: {test_accuracy:.4f}")
print(f"Selected candidate: {model.best_candidate_name_}")
print(f"Selected model type: {selected_model.estimator}")
print(f"Training nescience: {model.nescience_score():.4f}")
```

A representative result is:

```text
Test accuracy: 0.9689
Selected candidate: logistic_C_1
Selected model type: LogisticRegression(max_iter=1000, penalty=None, random_state=1)
Training nescience: 0.5786
```

The exact result may vary slightly across versions of Python, scikit-learn, and `mnplib`.

Two different quantities are reported:

* **Test accuracy** measures predictive performance on observations that were not used to fit or select the model. Higher values are better.
* **Training nescience** measures the overall quality of the selected model with respect to the training representation. Lower values are better.

They should not be interpreted as equivalent metrics.

### Making predictions

The `NescienceClassifier` behaves like a regular scikit-learn classifier:

```python
predictions = model.predict(X_test)

print(predictions[:10])
```

When the selected estimator supports probability estimates, they can be obtained with:

```python
probabilities = model.predict_proba(X_test)
```

Not every classifier implements `predict_proba()`. If the selected estimator does not support it, `NescienceClassifier` raises an `AttributeError`.

## Inspecting the Selected Model

A key difference between `mnplib` and many conventional AutoML systems is that `NescienceClassifier` selects one explicit model rather than constructing an ensemble of several estimators.

This makes the result easier to inspect, interpret, reuse, and extend. The selected estimator is returned through the public `get_model()` method:

```python
selected_model = model.get_model()

print(selected_model)
print(type(selected_model))
```

It is also stored in the fitted `model_` attribute:

```python
type(model.model_)
```

Using `get_model()` is generally preferable in application code because it expresses the intended public interface more clearly.

Once retrieved, the estimator can be used as any other fitted scikit-learn model:

```python
selected_model.predict(X_test)
selected_model.get_params()
```

## Inspecting the Candidate Search

The `results_dataframe()` method returns a summary of every evaluated candidate:

```python
results = model.results_dataframe()

print(results)
```

The resulting table contains columns such as:

* `candidate`
* `model_type`
* `nescience`
* `estimator_score`
* `deficiency`
* `surplus`
* `inaccuracy`
* `surfeit`
* `n_features_in_use`
* `description_length`

For a more compact comparison:

```python
columns = [
    "candidate",
    "model_type",
    "nescience",
    "estimator_score",
    "deficiency",
    "surplus",
    "inaccuracy",
    "surfeit",
]

print(results[columns])
```

The table is sorted by increasing nescience, so the selected candidate appears in the first row.

This information is useful for understanding why a model was selected. For example, a highly accurate model may not be chosen if it requires excessive descriptive complexity or uses many irrelevant features.

## Examining the Nescience Components

The four components of the selected model can be obtained directly:

```python
components = model.components()

print(components)
```

A possible result is:

```python
{
    "deficiency": 0.0,
    "surplus": 0.69,
    "inaccuracy": 0.12,
    "surfeit": 0.81,
}
```

The dominant component indicates the principal weakness of the model:

* High deficiency suggests that the model does not use enough relevant information.
* High surplus suggests that the model uses information unrelated to the target.
* High inaccuracy indicates poor agreement between predictions and observations.
* High surfeit indicates an unnecessarily complex or redundant model description.

The `explain()` method provides a higher-level interpretation:

```python
explanation = model.explain()

print(explanation["dominant_component"])
print(explanation["profile"])
print(explanation["recommendation"])
```

## Configuring the Candidate Models

By default, the current implementation evaluates several configurations from two model families:

### Logistic regression

* `LogisticRegression(C=0.1)`
* `LogisticRegression(C=1.0)`
* `LogisticRegression(C=10.0)`

### Decision trees

* `DecisionTreeClassifier(max_depth=2)`
* `DecisionTreeClassifier(max_depth=3)`
* `DecisionTreeClassifier(max_depth=5)`
* Unrestricted `DecisionTreeClassifier`

The default search space is deliberately small and interpretable. It is intended to demonstrate minimum-nescience model selection without introducing the computational and descriptive complexity of a large AutoML search.

## Providing Custom Candidates

A custom candidate set can be supplied as a dictionary mapping names to scikit-learn estimators:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

candidates = {
    "logistic_regularized": LogisticRegression(
        C=0.1,
        max_iter=1000,
        random_state=1,
    ),
    "logistic_standard": LogisticRegression(
        C=1.0,
        max_iter=1000,
        random_state=1,
    ),
    "small_tree": DecisionTreeClassifier(
        max_depth=3,
        random_state=1,
    ),
    "larger_tree": DecisionTreeClassifier(
        max_depth=8,
        random_state=1,
    ),
}

model = NescienceClassifier(
    candidates=candidates,
    random_state=1,
)

model.fit(X_train, y_train)
```

Custom candidates must be compatible with the `mnplib` model-adapter and serialization layer. A candidate that cannot be converted into the explicit feature subset, prediction vector, and model description required by the nescience calculation cannot be evaluated correctly.

## Selecting the Aggregation Method

The four nescience components can be aggregated in different ways:

```python
model = NescienceClassifier(
    aggregation="euclidean",
    random_state=1,
)
```

Available aggregation methods include:

* `euclidean`
* `arithmetic`
* `geometric`
* `harmonic`
* `maximum`
* `addition`
* `product`

The Euclidean aggregation is used by default.

Component weights can also be adjusted:

```python
model = NescienceClassifier(
    weights={
        "deficiency": 1.0,
        "surplus": 1.0,
        "inaccuracy": 2.0,
        "surfeit": 1.0,
    },
    random_state=1,
)
```

This configuration assigns greater importance to predictive inaccuracy. Changing the aggregation method or weights changes the model-selection criterion and should therefore be justified by the objectives of the application.

## Reproducibility

For reproducible results:

* Set `random_state` in `train_test_split()`.
* Set `random_state` in `NescienceClassifier`.
* Use deterministic candidate estimators where possible.
* Record the versions of Python, scikit-learn, NumPy, and `mnplib`.
* Keep the training and test subsets unchanged when comparing experiments.

## Interpretation and Limitations

`NescienceClassifier` selects a model using the training representation supplied to `fit()`. It does not use test accuracy or cross-validation accuracy as its selection criterion.

The held-out test subset should therefore remain untouched until the final model has been selected. Repeatedly modifying the candidate search after inspecting test performance would indirectly use the test data for model selection and could produce an optimistic estimate of generalization performance.

For rigorous empirical studies, it may also be useful to compare:

* Minimum-nescience selection.
* Cross-validation-based selection.
* Test-set accuracy.
* Training time.
* Prediction time.
* Model-description length.
* Number of features used.

Nescience should be understood as a model-selection principle that balances representation quality, predictive agreement, and descriptive economy. It complements conventional predictive metrics rather than replacing the need for external validation.

## Further Reading

The following articles will provide additional examples and empirical comparisons:

* *A Comparison of Time and Accuracy in AutoML Libraries* — forthcoming.
* *AutoML for Financial Data* — forthcoming.

## Supported Models

The following families of models are currently supported for the auto-classification part:

* [MultinomialNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html)
* [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
* [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
* [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
