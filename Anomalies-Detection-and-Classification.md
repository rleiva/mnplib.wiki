# Anomalies Detection and Classification

Given a dataset X = {x<sub>1</sub>, ..., x<sub>p</sub>} composed by p features, and a target variable y, the `nescience.anomalies` classs allow us to identify those samples that do not match the regularity patterns found in the rest of the dataset. The Anomalies class also allow us to classify the identified anomalies according to the characteristicts they share.


The `nescience.Miscoding` class allow us to compute the relevance of features, the quality of a dataset, and select the optimal subset of features to include in a study.

Example of usage:

```python
from nescience.anomalies import Anomalies
from sklearn.datasets import load_beast_cancer

X, y = load_breast_cancer(return_X_y=True)

anomalies = Anomalies()
anomalies.fit(X, y)
results = anomalies.get_anomalies()
```
