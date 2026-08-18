# Model Complexity

Surfeit measures the unnecessary complexity of a model.

In the Minimum Nescience Principle, a model should not only make accurate predictions; it should also avoid unnecessary structure, arbitrary details, and accidental patterns from the training data. Surfeit captures this idea by estimating how much of a model description is longer or more complex than it needs to be.

A long model is not necessarily a bad model. Some problems require complex models. Surfeit does **not** penalize a model simply because it is large; it penalizes a model when its description contains avoidable complexity. In this sense, surfeit is a measure of excess description length, not of size alone.

The `Surfeit` class provides tools to estimate the surfeit of models belonging to supported model families. See the Reference API for the current list of supported model types.

## Avoiding Overfitting

Surfeit is useful for detecting models that may be overfitting the training data.

Consider a dataset generated from a smooth sinusoidal curve:

```python
import numpy as np

n_samples = 900

X = np.sort(np.random.rand(n_samples) * 3)
y = np.cos(1.5 * np.pi * X)
```

This dataset contains a regular pattern. The target is generated from a cosine function, so a good model should capture the smooth structure of the curve without introducing unnecessary complexity.

We can visualize the dataset as follows:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4))
plt.scatter(X, y, s=10)
plt.xlabel("X")
plt.ylabel("y")
plt.title("Sinusoidal dataset")
plt.show()
```

For this example we have generated a dataset composed by 900 samples of a sinusoidal curve.

![Sinusoidal Curve](https://github.com/rleiva/fastautoml/blob/master/images/SinusoidalCurve.png)

Next, we fit polynomial models of increasing degree. Low-degree polynomials may be too simple and therefore inaccurate. High-degree polynomials may fit the training data very closely, but at the cost of introducing unnecessary complexity.

```python
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

from mnplib.inaccuracy import Inaccuracy
from mnplib.surfeit import Surfeit

inaccuracy_values = []
surfeit_values = []
degrees = range(1, 16)

for degree in degrees:

    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_poly = poly.fit_transform(X[:, np.newaxis])

    model = LinearRegression()
    model.fit(X_poly, y)

    inaccuracy = Inaccuracy()
    inaccuracy.fit(X_poly, y)
    inaccuracy_value = inaccuracy.inaccuracy_model(model)

    surfeit = Surfeit()
    surfeit.fit(X_poly, y)
    surfeit_value = surfeit.surfeit_model(model)

    inaccuracy_values.append(inaccuracy_value)
    surfeit_values.append(surfeit_value)
```

We can now compare how inaccuracy and surfeit evolve as the polynomial degree increases:

```python
plt.figure(figsize=(8, 4))

plt.plot(degrees, inaccuracy_values, marker="o", label="Inaccuracy")
plt.plot(degrees, surfeit_values, marker="o", label="Surfeit")

plt.xlabel("Polynomial degree")
plt.ylabel("Value")
plt.title("Inaccuracy and surfeit by polynomial degree")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```
Next figure show how the inaccuracy and the surfeit of the models changes as we increase the degree of the polynomial.

![Inaccuracy vs. Surfeit](https://github.com/rleiva/fastautoml/blob/master/images/InaccuracyVSsurfeit.png)

As expected, increasing the degree of the polynomial usually reduces the inaccuracy of the model. A more flexible model can fit the training data more closely.

However, this improvement may come at a cost. As the degree increases, the model may also become unnecessarily complex. In that case, surfeit increases, indicating that the model is starting to encode details that are not essential to the underlying structure of the dataset.

This is the typical signature of overfitting: the model is no longer capturing only the regular structure of the data, but also accidental fluctuations in the training sample.

## Interpretation

Surfeit should not be interpreted in isolation. A very simple model can have low surfeit but high inaccuracy. Such a model is compact, but it does not explain the data well. A very complex model can have low inaccuracy but high surfeit. Such a model predicts the training data well, but it may contain unnecessary structure and may generalize poorly. The preferred model is the one that achieves the best balance between predictive adequacy and descriptive economy.

The Minimum Nescience Principle evaluates this balance by considering both:

- **inaccuracy**, which measures how poorly the model predicts the target;
- **surfeit**, which measures how unnecessarily complex the model is.

Both quantities are normalized and commensurable, so they can be compared and combined as components of nescience.

This is the role of surfeit in the Minimum Nescience Principle: it helps distinguish models that genuinely capture structure from models that merely memorize the data.

For more information about how to compute the surfeit of a model using the `Surfeit class see the following blog entries:

 * Surfeit of different families of models (TBD)