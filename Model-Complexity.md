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

For this example we have generated a dataset composed by 900 samples of a sinusoidal curve.

![Sinusoidal Curve](https://github.com/rleiva/fastautoml/blob/master/images/SinusoidalCurve.png)

We can fit this dataset using polynomial models of increasing degree. Low-degree polynomials may be too simple and therefore inaccurate. High-degree polynomials may fit the training data very closely, but at the cost of introducing unnecessary complexity.

```python
import numpy as np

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

As the polynomial degree increases, the inaccuracy of the model usually decreases. At the same time, the surfeit may increase, indicating that the model is becoming more complex than necessary. This is a typical sign of overfitting: the model is no longer capturing only the regular structure of the data, but also accidental fluctuations in the training sample.

Next figure show how the inaccuracy and the surfeit of the models changes as we increase the degree of the polynomial.

![Inaccuracy vs. Surfeit](https://github.com/rleiva/fastautoml/blob/master/images/InaccuracyVSsurfeit.png)

The Minimum Nescience Principle evaluates this trade-off by considering both:

* **inaccuracy**, which measures how poorly the model predicts the target;
* **surfeit**, which measures how unnecessarily complex the model is.

Both quantities are normalized and commensurable, so they can be compared and combined as components of nescience.

## Interpretation

A model with low surfeit is compact relative to the information it contains. A model with high surfeit contains avoidable complexity.

Surfeit should not be interpreted in isolation. A very simple model can have low surfeit but high inaccuracy. A very complex model can have low inaccuracy but high surfeit. The preferred model is the one that achieves the best balance between predictive adequacy and descriptive economy.

This is the role of surfeit in the Minimum Nescience Principle: it helps distinguish models that genuinely capture structure from models that merely memorize the data.

For more information about how to compute the surfeit of a model using the `Surfeit class see the following blog entries:

 * Surfeit of different families of models (TBD)