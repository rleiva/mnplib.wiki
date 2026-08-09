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

print(selected_model.estimator)
```

Once retrieved, the estimator can be used as any other fitted scikit-learn model:

```python
selected_model.estimator.get_params()
```

## Inspecting the Candidate Search

The `results_dataframe()` method returns a summary of every evaluated candidate:

```python
results = model.results_dataframe()

results
```

The resulting table contains columns such as:

* `candidate`
* `model_type`
* `nescience`
* `native_estimator_score`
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

results[columns]
```

The table is sorted by increasing nescience, so the selected candidate appears in the first row.

| candidate | model_type | nescience | estimator_score | deficiency | surplus | inaccuracy | surfeit
-- | -- | -- | -- | -- | -- | -- | --
logistic_regression_prefix_20 | LogisticRegression | 0.540889 | 0.947290 | 0.200217 | 0.814152 | 0.109430 | 0.674787
logistic_regression_prefix_22 | LogisticRegression | 0.541959 | 0.964365 | 0.187799 | 0.816878 | 0.078448 | 0.682762
logistic_regression_prefix_19 | LogisticRegression | 0.542061 | 0.943578 | 0.204846 | 0.812695 | 0.115921 | 0.677826
logistic_regression_prefix_18 | LogisticRegression | 0.542872 | 0.939124 | 0.214600 | 0.810530 | 0.130233 | 0.677399
logistic_regression_prefix_24 | LogisticRegression | 0.543290 | 0.968077 | 0.181979 | 0.817994 | 0.068195 | 0.688312
... | ... | ... | ... | ... | ... | ... | ...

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
