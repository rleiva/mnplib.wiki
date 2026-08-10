# Auto Regression

The `NescienceRegressor` class provides an AutoML-style approach to supervised regression based on the [*minimum nescience principle*](https://www.amazon.com/dp/B0GZH1FZ9J).

Rather than selecting a model solely according to predictive accuracy, it evaluates each candidate using four components:

* **Deficiency**, which measures how much relevant target information is missing from the features used by the model.
* **Surplus**, which measures how much information in those features is unrelated to the target.
* **Inaccuracy**, which measures the discrepancy between the predicted and observed target values.
* **Surfeit**, which measures unnecessary complexity or redundancy in the model description.

These components are aggregated into a single nescience value, and the candidate with the lowest nescience is selected.

The regressor can therefore perform three related tasks:

1. Compare different families of regression models.
2. Compare alternative hyperparameter configurations within each family.
3. Account for the subset of features selected by each candidate.

A major advantage of this approach is its computational efficiency. Many AutoML systems obtain strong predictive performance by training large numbers of models, repeatedly evaluating them through cross-validation, and combining several of them into an ensemble. Although effective, this process can require substantial computing time and memory.

`NescienceRegressor` follows a more economical strategy:

* It selects a **single model** rather than constructing an ensemble.
* It does not require internal cross-validation to rank fitted candidates, because model selection is based directly on nescience.
* It can use a **greedy or bounded search strategy** to explore feature subsets, model families, and candidate configurations without exhaustively evaluating every possible combination.

These design choices reduce the number of models that must be fitted and evaluated. As a result, `NescienceRegressor` can be substantially faster than AutoML workflows based on exhaustive search, repeated cross-validation, and model ensembles, particularly when the candidate space is large.

The final result is a conventional fitted scikit-learn estimator rather than a complex ensemble or proprietary prediction pipeline. The selected model can therefore be inspected, interpreted, reused, further tuned, exported, or deployed independently of `mnplib`.

## Regression of Diabetes Progression

This tutorial applies `NescienceRegressor` to the diabetes dataset included with scikit-learn.

The dataset contains 442 observations and 10 numeric features related to diabetes progression. The target is a continuous measure of disease progression one year after baseline.

### Loading and splitting the data

First, load the dataset and reserve part of it for external evaluation:

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=1,
)
```

`NescienceRegressor` does not create an internal training and validation split because such a split is not required by its model-selection principle. The theory of nescience addresses overfitting directly by evaluating not only predictive inaccuracy but also irrelevant input information and unnecessary model complexity. It can therefore fit and compare candidate models using the complete representation supplied to `fit()`, rather than reserving part of the available data for internal validation. The test subset created above remains useful as an independent external check of the selected model’s generalization performance.

### Fitting the regressor

Create and fit the automatic regressor:

```python
from mnplib.regressor import NescienceRegressor

model = NescienceRegressor(random_state=1)
model.fit(X_train, y_train)
```

During fitting, the regressor:

1. Fits every candidate estimator on the training data.
2. Generates predictions for the training representation.
3. Determines which features each candidate uses.
4. Produces a canonical textual description of each fitted model.
5. Computes deficiency, surplus, inaccuracy, surfeit, and total nescience.
6. Selects the candidate with the lowest nescience.

To display the results of each candidate while fitting, enable verbose output:

```python
model = NescienceRegressor(
    random_state=1,
    verbose=1,
)

model.fit(X_train, y_train)
```

### Evaluating the selected model

The `score()` method returns the native score of the selected scikit-learn regressor. For the currently supported regressors, this is usually the coefficient of determination, (R^2):

```python
test_r2 = model.score(X_test, y_test)
selected_model = model.get_model()

print(f"Test R²: {test_r2:.4f}")
print(f"Selected candidate: {model.best_candidate_name_}")
print(f"Selected model type: {selected_model.estimator}")
print(f"Training nescience: {model.nescience_score():.4f}")
```

A representative result is:

```text
Test R²: -0.3560
Selected candidate: linear_svr_prefix_6
Selected model type: LinearSVR(max_iter=5000, random_state=1)
Training nescience: 0.6587
```

The exact result may vary across versions of Python, scikit-learn, and `mnplib`.

Two different quantities are reported:

* **Test R²** measures conventional predictive performance on observations that were not used to fit or select the model. Higher values are better.
* **Training nescience** measures the overall quality of the selected model with respect to the training representation. Lower values are better.

They should not be interpreted as equivalent metrics.

### Making predictions

The `NescienceRegressor` behaves like a regular scikit-learn regressor:

```python
predictions = model.predict(X_test)

print(predictions[:10])
```

The predictions are numerical values produced by the selected fitted regressor.

## Inspecting the Selected Model

A key difference between `mnplib` and many conventional AutoML systems is that `NescienceRegressor` selects one explicit model rather than constructing an ensemble of several estimators.

This makes the result easier to inspect, interpret, reuse, and extend. The selected estimator is returned through the public `get_model()` method:

```python
selected_model = model.get_model()

print(selected_model.estimator)
```

Once retrieved, the estimator can be used as any other fitted scikit-learn model:

```python
selected_model.estimator.get_params()
```

The selected model also has a canonical textual representation generated by `mnplib`:

```python
print(model.model_string())
```

For example, a linear regression model is represented as a compact executable prediction function, while a decision-tree regressor is represented as a collection of nested `if` / `else` rules.

## Inspecting Any Candidate Model

The selected model is not the only candidate that can be inspected. The `candidate_model_description()` method returns the textual description and length diagnostics for any evaluated candidate:

```python
results = model.results_dataframe()

candidate = results.iloc[0]["candidate"]
description = model.candidate_model_description(candidate)

print(description["model_length"])
print(description["model_compressed_length"])
print(description["surfeit"])
print(description["model_string"])
```

The returned dictionary contains information such as:

* `candidate`
* `family`
* `model_type`
* `model_string`
* `model_length`
* `model_compressed_length`
* `surfeit`

This is useful when comparing two candidates with similar predictive performance but different descriptive complexity.

## Inspecting the Candidate Search

The `results_dataframe()` method returns a summary of every evaluated candidate:

```python
results = model.results_dataframe()

results
```

The resulting table contains columns such as:

* `candidate`
* `family`
* `model_type`
* `hyperparameters`
* `nescience`
* `native_estimator_score`
* `deficiency`
* `surplus`
* `inaccuracy`
* `surfeit`
* `selected_features`
* `n_features_selected`
* `description_length`
* `support_level`

For a more compact comparison:

```python
columns = [
    "candidate",
    "model_type",
    "nescience",
    "native_estimator_score",
    "deficiency",
    "surplus",
    "inaccuracy",
    "surfeit",
]

results[columns]
```

The table is sorted by increasing nescience, so the selected candidate appears in the first row.

| candidate                  | model_type            | nescience | native_estimator_score | deficiency | surplus  | inaccuracy | surfeit  |
| -------------------------- | --------------------- | --------- | ---------------------- | ---------- | -------- | ---------- | -------- |
| linear_regression_prefix_5 | LinearRegression      | 0.666900  | 0.514300               | 0.214200   | 0.701400 | 0.438800   | 0.313200 |
| linear_regression_prefix_6 | LinearRegression      | 0.671500  | 0.517900               | 0.207600   | 0.724800 | 0.436100   | 0.317500 |
| decision_tree_alpha_12     | DecisionTreeRegressor | 0.684100  | 0.582700               | 0.301900   | 0.690500 | 0.389700   | 0.354200 |
| linear_regression_prefix_4 | LinearRegression      | 0.689300  | 0.481200               | 0.238700   | 0.678100 | 0.459600   | 0.305800 |
| mlp_state_7                | MLPRegressor          | 0.702400  | 0.601500               | 0.260100   | 0.731300 | 0.374900   | 0.443300 |
| ...                        | ...                   | ...       | ...                    | ...        | ...      | ...        | ...      |

This information is useful for understanding why a model was selected. For example, a model with a higher (R^2) may not be chosen if it requires excessive descriptive complexity or uses many irrelevant features.

## Examining the Nescience Components

The four components of the selected model can be obtained directly:

```python
components = model.components()

print(components)
```

A possible result is:

```python
{
    "deficiency": 0.21,
    "surplus": 0.70,
    "inaccuracy": 0.44,
    "surfeit": 0.31,
}
```

The dominant component indicates the principal weakness of the model:

* High deficiency suggests that the model does not use enough relevant information.
* High surplus suggests that the model uses information unrelated to the target.
* High inaccuracy indicates poor agreement between predictions and observed values.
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

The following families of models are currently supported for the auto-regression part:

* [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
* [DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)
* [MLPRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html)

Additional regression families may be added in future versions as long as they can be represented through explicit candidate artifacts: selected features, predictions, and a canonical textual model description.
