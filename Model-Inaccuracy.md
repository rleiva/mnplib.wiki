# Inaccuracy

Given a dataset X, a target variable y, and a model m, the _inaccuracy_ of m measures the distance between real and predicted values, that is, how difficult is to reconstruct y given the predictions of m, and the other way around. Another interpretation of the concept inaccuracy would be as the effort (measured as the length of a computer program) required to fix the errors made by the model m.

The `Inaccuracy` class allow us to compute the inaccuracy of a model given a dataset and a target variable.

## Model Evaluation

For this example, we are going to train a `DecisionTreeClassifier` to classify the `digits` dataset using a `min_samples_leaf` of 5 to avoid overfitting.

```python
from sklearn.datasets import load_digits
from sklearn.tree import DecisionTreeClassifier

X, y = load_digits(return_X_y=True)

tree = DecisionTreeClassifier(
    min_samples_leaf=5,
    random_state=1,
)
tree.fit(X, y)
```

With the following code we can compute the inaccuracy of this model, that is, the quality of the predictions made by the model.

```python
from mnplib.inaccuracy import Inaccuracy

metric = Inaccuracy()
metric.fit(X, y)

model_inaccuracy = metric.inaccuracy_model(tree)

print(f"Model inaccuracy: {model_inaccuracy:.4f}")
```

For more information about the inaccuracy class see the following blog entries:

 * Score vs. Inaccuracy (TBD)
 * Influence of the Shape of Errors (TBD)
 * Dealing with Imbalanced Datasets (TBD)

## Inaccuracy of Predictions

The class `Inaccuracy` can also work directly with a set of predictions, instead of using a model. This allow us to compute the inaccuracy of models not implemented by `scikit-learn`.

```python
from mnplib.inaccuracy import inaccuracy_score

predictions = tree.predict(X)
prediction_inaccuracy = inaccuracy_score(y, predictions)

print(f"Prediction inaccuracy: {prediction_inaccuracy:.4f}")
```

As it was expected, both methods provide the same result.

## Mathematical Formulation

Let's **X** be a dataset, **y** the target variable , m a model, and **ŷ** = m(**X**) the predicted values of m given **X**. We define the inaccuracy of the model m for the target values **y**, as:

![Feature Miscoding](https://github.com/rleiva/fastautoml/blob/master/images/math_inaccuracy.png)

If **x** is a qualitative vector (either a feature or the target variable) taking values from a set labels **G** = {g<sub>1</sub>, ..., g<sub>l</sub>}, the Kolmogorov complexity of **x** can be approximated by:

![Kolmogorov Compression](https://github.com/rleiva/fastautoml/blob/master/images/math_kolmogorovcompression.png)

If **x** is a quantitative vector, it has to be discretized first.