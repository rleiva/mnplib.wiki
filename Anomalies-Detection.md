# Anomalies Detection and Classification

Given a dataset X = {x<sub>1</sub>, ..., x<sub>p</sub>} composed by p features, and a target variable y, the `nescience.anomalies` classs allow us to identify those samples that do not match the regularity patterns found in the rest of the dataset. The Anomalies class also allow us to classify the identified anomalies according to the characteristics they share.

In this scenario we are interested to find if there are houses with an abnormal low price, and why this is the case. In order to do that, we will use the Boston house price dataset. The dataset contains 13 predictive features (numeric and categorical) and the target is the median value of owner-occupied homes.

```python
from sklearn.datasets import load_boston

data = load_boston()
X    = data.data
y    = data.target
```

We have to train a "knowledge model", that is, the best model that explains the target variable given the predictors, without overfitting. Either we use the AutoML capabilities of the `nescience` library, or we can provide our own model. By default, the AutoML library is used.

```python
from nescience.anomalies import Anomalies

model = Anomalies(X_type="mixed", y_type="numeric")
model.fit(X, y)
```

We are interested in to investigate those house that have an abnormally low price, that is, houses that given their characteristics (number of rooms, size, etc) should have a higher price.

```python
anomalies = model.get_anomalies("smaller")
X.shape, anomalies.shape
((506, 13), (25,))
```

As we can see, there are 25 houses of interest. Let's see which are the best attributes that describe those abnormal houses.

```python
model.get_classes(n_dims=1, an_type="smaller", filter_balancedness=True, filter_redundancy=False, filter_repeated_attrs=False)

Attribute1	Attribute2	Inertia	        N Class 0	N Class 1	Ratio
2	        None	        154.953975	9	        16	        0.36
4	        None   	        0.090593	6	        19	        0.24
5	        None	        5.002437	17	        8	        0.68
7	        None	        20.352117	6	        19	        0.24
8	        None	        77.611111	18	        7	        0.72
9	        None	        41737.111111	7	        18	        0.28
10	        None	        26.577436	13	        12	        0.52
12	        None	        430.294828	18	        7	        0.72
```

According to the inertia, the best attribute that allow us to classify the anomalies is the number 4 (nitric oxides concentration). This attribute divides the abnormal houses into two clusters of size 6 and 19. Let's see how the house's price is affected by this dimension.

```python
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

lr = LinearRegression()
lr.fit(X[:,4].reshape(-1, 1), y)

plt.scatter(X[:,4].reshape(-1, 1), y)
plt.plot(X[:,4], lr.intercept_ + lr.coef_ * X[:,4], color="red")
plt.xlabel(data.feature_names[4])
plt.ylabel("Price")
```

![NOX vs Price](https://github.com/rleiva/fastautoml/blob/master/images/nox_price.png) 

The regression line suggest that the price of the houses is smaller in those areas with higher levels of nitric oxides concentration. Let's see how the anomalies are classified according to this dimension.

```python
class0, class1 = model.get_class_points(attribute1=4, attribute2=None, an_type="smaller")

plt.hist(class0)
plt.hist(class1)
plt.ylabel("Count")
plt.xlabel(data.feature_names[4])
plt.show()
```

![NOX Histogram](https://github.com/rleiva/fastautoml/blob/master/images/nox_histogram.png) 

The analysis suggests that six of the houses have an abnormally low price because they are in an area with high levels of contamination. We can repeat the same analysis with the other attributes, although they have a higher inertia, so the class separation is not that evident. Please mind that there could be more than one reason why the price of a house is abnormally low. 