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

You can perform an analysis of the result by:

```python
from mnplib.reporting import format_analysis

print(format_analysis(model.explain()))
```

```text
Auto-Classification Analysis
===========================================================================
Selected candidate  decision_tree_classifier_prefix_2_ccp_6_alpha_0.0269295
Model family                                       decision_tree_classifier
Model type                                           DecisionTreeClassifier
Evaluated samples                                                      1347
Numeric bins                                                             13
Selected count                                                            2
Selected features                                                  x21, x33
Subset reliability                                                 Reliable

Nescience                                                            0.6074
Deficiency                                                           0.5698
Surplus                                                              0.7299
Inaccuracy                                                           0.7467
Surfeit                                                              0.2471

Candidate evaluation
---------------------------------------------------------------------------
Data                                                          Training data
Accuracy                                                             28.36%

Hyperparameters
---------------------------------------------------------------------------
ccp_alpha                                              0.026929517357603336

Aggregation
---------------------------------------------------------------------------
Method                                                            euclidean
Weights                    deficiency=1, surplus=1, inaccuracy=1, surfeit=1
===========================================================================
```

The score() method returns the native score of the selected scikit-learn classifier. For the currently supported classifiers, this is conventional classification accuracy:

```python
test_accuracy = model.score(X_test, y_test)
```

The exact result may vary slightly across versions of Python, scikit-learn, and mnplib.

Two different quantities are reported:

* Test accuracy measures predictive performance on observations that were not used to fit or select the model. Higher values are better.
* Training nescience measures the overall quality of the selected model with respect to the training representation. Lower values are better.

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
```

```text
DecisionTreeClassifier(ccp_alpha=0.026929517357603336, random_state=1)
```

Once retrieved, the estimator can be used as any other fitted scikit-learn model:

```python
selected_model.get_params()
```

```text
{'ccp_alpha': 0.026929517357603336,
 'class_weight': None,
 'criterion': 'gini',
 'max_depth': None,
 'max_features': None,
 'max_leaf_nodes': None,
 'min_impurity_decrease': 0.0,
 'min_samples_leaf': 1,
 'min_samples_split': 2,
 'min_weight_fraction_leaf': 0.0,
 'monotonic_cst': None,
 'random_state': 1,
 'splitter': 'best'}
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
    "deficiency",
    "surplus",
    "inaccuracy",
    "surfeit",
]

results[columns]
```

The table is sorted by increasing nescience, so the selected candidate appears in the first row.

```text
candidate    model_type    nescience    deficiency    surplus    inaccuracy    surfeit
decision_tree_classifier_prefix_2_ccp_6_alpha_...    DecisionTreeClassifier    0.607441   0.569821    0.729854    0.746670    0.247059
decision_tree_classifier_prefix_3_ccp_7_alpha_...    DecisionTreeClassifier    0.607441   0.569821    0.729854    0.746670    0.247059
decision_tree_classifier_prefix_3_ccp_6_alpha_...    DecisionTreeClassifier    0.630809   0.550544    0.720985    0.666940    0.569170
decision_tree_classifier_prefix_2_ccp_5_alpha_...    DecisionTreeClassifier    0.634075   0.569821    0.729854    0.682670    0.533654
... 
```

This information is useful for understanding why a model was selected. For example, a highly accurate model may not be chosen if it requires excessive descriptive complexity or uses many irrelevant features.

## Examining the Nescience Components

The four components of the selected model can be obtained directly:

```python
components = model.components()

print(components)
```

```text
{'deficiency': 0.5698206042543714, 'surplus': 0.72985374406389, 'inaccuracy': 0.7466700198380961, 'surfeit': 0.24705882352941178}
```

The dominant component indicates the principal weakness of the model:

* High deficiency suggests that the model does not use enough relevant information.
* High surplus suggests that the model uses information unrelated to the target.
* High inaccuracy indicates poor agreement between predictions and observations.
* High surfeit indicates an unnecessarily complex or redundant model description.

The `explain()` method provides a higher-level interpretation:

```python
explanation = model.explain()
explanation
```

```text
{'deficiency': 0.5698206042543714,
 'surplus': 0.72985374406389,
 'miscoding': 0.72985374406389,
 'is_reliable': True,
 'failure_reason': None,
 'resolved_n_bins': 13,
 'n_samples': 1347,
 'n_observed_joint_states': 327,
 'mean_joint_occupancy': 4.1192660550458715,
 'n_singleton_joint_states': 159,
 'singleton_fraction': 0.48623853211009177,
 'mask': array([False, False, False, False, False, False, False, False, False,
        False, False, False, False, False, False, False, False, False,
        False, False, False,  True, False, False, False, False, False,
        False, False, False, False, False, False,  True, False, False,
        False, False, False, False, False, False, False, False, False,
        False, False, False, False, False, False, False, False, False,
        False, False, False, False, False, False, False, False, False,
        False]),
 'n_selected_features': 2,
 'selected_features': [21, 33],
 'selected_feature_names': ['x21', 'x33'],
 'redundancy_weights': array([0.96714903, 0.96714903]),
 'feature_weights': array([4685.67706174, 3225.58462001]),
 'nescience': 0.6074405710778741,
 'aggregation': 'euclidean',
 'weights': {'deficiency': np.float64(1.0),
  'surplus': np.float64(1.0),
  'inaccuracy': np.float64(1.0),
  'surfeit': np.float64(1.0)},
 'inaccuracy': 0.7466700198380961,
 'surfeit': 0.24705882352941178,
 'dominant_component': 'inaccuracy',
 'profile': 'poor_input_representation',
 'profile_explanation': 'The selected input representation is both insufficient for the target and rich in target-irrelevant information.',
 'recommendation': 'Dominant source of nescience: inaccuracy (0.7467). Improve the learner: tune hyperparameters, change the model class, improve training, handle imbalance, or check whether the predictive task is well specified.',
 'candidate': 'decision_tree_classifier_prefix_2_ccp_6_alpha_0.0269295',
 'model_type': 'DecisionTreeClassifier',
 'family': 'decision_tree_classifier',
 'hyperparameters': {'ccp_alpha': 0.026929517357603336},
 'task': 'classification',
 'native_estimator_score': 0.2835931700074239,
 'evaluation_context': 'training'}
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
