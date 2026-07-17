# Auto Classification

The `NescienceClassifier` class automatically select the best model for a classification problem. In particular, it computes the optimal subset of features, select the best family of models (see below for a list of currently supported families of models), and the best hyperparameters for the model selected.

## Classification of Digits

In this example we are going to apply our auto classification class to the problem of recognize hand written digits, that is, the `digits` dataset included with `sckit-learn`. 

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=1)
```

Fit the automatic minimum-nescience classifier.

```python
from mnplib.classifier import NescienceClassifier

model = NescienceClassifier(random_state=1)
model.fit(X_train, y_train)
```

Compute the Conventional classification accuracy on the test subset, and # Retrieve the selected scikit-learn estimator.

```python
test_accuracy = model.score(X_test, y_test)
selected_model = model.get_model()

print(f"Test accuracy: {test_accuracy:.4f}")
print(f"Selected candidate: {model.best_candidate_name_}")
print(f"Selected model type: {type(selected_model).__name__}")
print(f"Training nescience: {model.nescience_score():.4f}")
```

The results obtained are:

```
Test accuracy: 0.9689
Selected candidate: logistic_C_1
Selected model type: LogisticRegression
Training nescience: 0.5786
```

A key difference between the `mnplib` library and other AutoML libraries is that we return one single model as the best possible model, instead of an ensamble of models. In this sense, the data scientst can reuse the results of the `NescienceClassifier` and continue with the analysis. The selected estimator is also available through the fitted attribute:

```python
type(model.model_)
```

For more information about how to select the optimal classifier see the following blog entries:

 * A Comparision of Time and Accuracy in AutoML libraries (TBD)
 * AutoML for Financial Data (TBD)

## Supported Models

The following families of models are currently supported for the auto-classification part:

* [MultinomialNB](https://scikit-learn.org/stable/modules/generated/sklearn.naive_bayes.MultinomialNB.html)
* [DecisionTreeClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html)
* [LinearSVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html)
* [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
