# Feature Selection

The `Miscoding` class provides a supervised feature-selection method based on the concept of **miscoding**.

Given a dataset $X = {x_1, \ldots, x_p}$ composed of $p$ features and a target variable $y$, the miscoding of a feature $x_j$ measures how adequate that feature is as a representation of the target. A useful feature should contain information that helps describe or predict $y$, but it should not contain excessive information unrelated to $y$.

This is the main difference between miscoding and many conventional feature-selection criteria. The objective is not only to identify features that are statistically associated with the target, but also to penalize features that introduce unnecessary or irrelevant information. Irrelevant information expands the search space of the learning problem and gives the algorithm more opportunities to fit accidental structure. Unless the model class or training procedure explicitly suppresses such information, this often leads to longer training times, less stable estimates, and unnecessarily complex models.

In `mnplib`, feature selection is based on two complementary ideas:

* **Deficiency**, which measures how much relevant information about the target is missing from the selected features.
* **Surplus**, which measures how much information in the selected features is unrelated to the target.

A good subset of features should therefore have both low deficiency and low surplus. Low deficiency means that the selected features contain enough relevant information about the target. Low surplus means that they do not introduce much information unrelated to the target. The goal is not to prefer small datasets or minimal representations by default. A large set of features is acceptable if the additional information is relevant. What miscoding penalizes is not information itself, but target-irrelevant information that makes the representation less adequate for the learning problem.

The `Miscoding` class can be used to:

1. Estimate the relevance of individual features.
2. Rank features according to their miscoding with respect to the target.
3. Select a compact subset of features for a supervised learning problem.
4. Support the feature-selection stage of nescience-based AutoML workflows.

## Feature Relevance

Let us generate a synthetic classification dataset composed of 1,000 samples and 20 numerical features. Only 4 of those features are informative.

```python
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=1000,
    n_features=20,
    n_informative=4,
    n_redundant=0,
    n_repeated=0,
    n_classes=10,
    n_clusters_per_class=1,
    flip_y=0,
    class_sep=3.0,
    random_state=1,
)
```

The following code fits the `Miscoding` class and computes the miscoding of each feature with respect to the target:

```python
from mnplib.miscoding import Miscoding

miscoding = Miscoding()
miscoding.fit(X, y)

feature_analysis = miscoding.feature_analysis()
feature_analysis
```

The array `feature_analysis` contains one value per feature. Lower values indicate that the corresponding feature is a better representation of the target.

```text
feature_index	feature_name	is_numeric	code_length_bits	deficiency	surplus		miscoding
9		x9		True		3570.639746		0.658005	0.681827	0.681827
7		x7		True		3719.709971		0.678302	0.712704	0.712704
15		x15		True		3785.557897		0.684247	0.722919	0.722919
2		x2		True		3660.118901		0.711977	0.738590	0.738590
16		x16		True		3583.153873		0.958165	0.961215	0.961215
5		x5		True		3627.489583		0.960170	0.963525	0.963525
...
```

The array feature_analysis contains one row per feature. Lower values of the quantity miscoding indicate that the corresponding feature is a better representation of the target.

The first positions of this ranking correspond to the features with the lowest miscoding and, therefore, the most relevant features according to the Minimum Nescience Principle. They correspond to the informative attributes of the synthetic dataset.

## Plotting Feature Miscoding

The feature miscoding values can be visualized directly:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 4))
plt.bar(feature_analysis['feature_index'], feature_analysis['miscoding'])
plt.xlabel("Feature")
plt.ylabel("Miscoding")
plt.title("Feature miscoding with respect to the target")
plt.show()
```

Features with lower miscoding are better candidates for inclusion in a supervised model.

![Miscoding of Gaussian Blobs](https://github.com/rleiva/mnplib/blob/master/images/MiscodingGaussianBlobs.png)

This interpretation is different from correlation or mutual information alone. A feature may contain some information about the target but also include a large amount of unrelated information. Miscoding penalizes that surplus information because it makes the representation less adequate.

## Selecting a Subset of Features

The `Miscoding` class can also be used to select a subset of features.

```python
import numpy as np

selected_features = miscoding.select_features()
feature_analysis[selected_features]

selected_analysis = feature_analysis.loc[
    feature_analysis["feature_index"].isin(
        np.flatnonzero(selected_features)
    )
]
selected_analysis
```

```text
feature_index	feature_name	is_numeric	code_length_bits	deficiency	surplus		miscoding
9		x9		True		3570.639746		0.658005	0.681827	0.681827
7		x7		True		3719.709971		0.678302	0.712704	0.712704
15		x15		True		3785.557897		0.684247	0.722919	0.722919
```

To analyze the selected features together as a subset, use:

```python
from mnplib.reporting import format_analysis

report = miscoding.subset_analysis(selected_features)
print(format_analysis(report))
```

```text
Miscoding Analysis
========================================
Samples                             1000
Numeric bins                           9
Selected count                         3
Selected features            x7, x9, x15
Subset reliability              Reliable

Deficiency                        0.0866
Surplus                           0.5852
Miscoding                         0.5852
========================================
```

The selected subset can then be used to train a conventional machine-learning model:

```python
X_selected = X[:, selected_features]
```

The objective is to obtain a representation that is smaller, more focused, and more adequate for the target variable. This can reduce training time, improve interpretability, and lower the risk of using irrelevant information.

For example:

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

X_selected = X[:, selected_features]

X_train, X_test, y_train, y_test = train_test_split(
    X_selected,
    y,
    test_size=0.25,
    stratify=y,
    random_state=1,
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy:.4f}")
```

The selected features can therefore be used independently of the rest of `mnplib`. The output of `Miscoding` is compatible with standard scikit-learn workflows.

## Feature Selection in AutoML

Feature selection is also one of the core mechanisms used by the AutoML estimators in `mnplib`.

For example, `NescienceClassifier` and `NescienceRegressor` evaluate candidate models using explicit model artifacts:

* the subset of features used by the candidate;
* the predictions generated by the fitted model;
* the textual representation of the model.

The selected feature subset contributes directly to the miscoding component of nescience. A candidate that uses too few relevant features may have high deficiency. A candidate that uses many irrelevant features may have high surplus. The best candidate is not necessarily the one that uses the largest number of features, nor the one that gives the best training score, but the one that achieves the lowest overall nescience.

## Why Miscoding-Based Feature Selection?

Many feature-selection methods focus on only one side of the problem.

Some methods try to identify features that are strongly associated with the target. Others try to remove redundant features. Miscoding combines both concerns in a single framework.

A good feature subset should satisfy two conditions:

1. It should preserve the information needed to describe the target.
2. It should avoid introducing information unrelated to the target.

This makes miscoding especially useful when the objective is not only predictive performance, but also interpretability, compactness, and robustness.

## Practical Interpretation

The miscoding value should be interpreted as a measure of representational inadequacy.

* A **low miscoding** feature is a good representation of the target.
* A **high miscoding** feature is a poor representation of the target.
* A subset with **high deficiency** does not contain enough relevant information.
* A subset with **high surplus** contains too much irrelevant information.
* A good subset balances both requirements.

In practice, miscoding-based feature selection can be used before training a model, as part of a nescience-based AutoML workflow, or as an exploratory tool to understand which variables are most useful for representing a target.

## Further Reading

The following articles will provide additional examples and empirical comparisons:

* *Miscoding of Random Distributions* — forthcoming.
* *Correlation vs Miscoding* — forthcoming.
* *Optimal Feature Selection* — forthcoming.
* *Miscoding of Models* — forthcoming.
