# Auto Regression

The `NescienceRegressor` class automatically select the best model for a regression problem. In particular, it computes the optimal subset of features, select the best family of models, and the best hyperparameters for the model selected. Please, see below for a list of supported families of models.

## Regression of Diabetes

The diabetes dataset `sklearn.datasets` is used to load a classic regression dataset containing 442 samples and 10 numeric features related to diabetes progression. It’s often used for regression modeling, feature selection, and educational purposes.

```python
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

X, y = load_diabetes(return_X_y=True)

# Hold out a test subset for conventional performance evaluation.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=1
)
```

Train the candidate regressors and select the one with the lowest nescience on the training data.

```python
model = NescienceRegressor(random_state=1)
model.fit(X_train, y_train)
```

Evaluate results

```python
test_r2 = model.score(X_test, y_test)

selected_model = model.get_model()

print(f"Test R²: {test_r2:.4f}")
print(f"Selected candidate: {model.best_candidate_name_}")
print(f"Selected model type: {type(selected_model).__name__}")
print(f"Training nescience: {model.nescience_score():.4f}")
```

Test R²: 0.4381
Selected candidate: lasso_alpha_0.01
Selected model type: Lasso
Training nescience: 0.6669

A key difference between the `mnplib` library and other AutoML libraries is that we return one single model as the best possible model, instead of an ensamble of models. In this sense, the data scientst can reuse the results of the `AutoRegressor` and continue with the analysis.

For more information about how to select the optimal Regressor see the following blog entries:

 * A Comparision of Time and Accuracy in AutoML libraries (TBD)

## Supported Models

The following families of models are currently supported for the auto-regression part:

* [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html)
* [LinearSVR](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVR.html)
* [DecisionTreeRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html)
* [MLPRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html)