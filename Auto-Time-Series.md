# Auto Time Series

A time series is a sequence of data points X = {x<sub>1</sub>, x<sub>2</sub>, ..., x<sub>n</sub>} collected in order. From a machine learning point of view, forecasting a time series refer to the problem of estimating the unknown x<sub>t+1</sub> value given the known k values x<sub>t</sub>, ..., x<sub>t-k</sub>.

The `fastautoml` library provides the class `AutoTimeSeries` to find optimal models for time series forecasting. Please, refer to the Reference API (TDB) for a list of supported families of models.

## Air Passengers dataset

A canonical example of time series is the [air passagers](https://www.kaggle.com/chirag19/air-passengers) dataset, composed by monthly totals of a US airline passengers from 1949 to 1960:

![Air Passengers](https://github.com/rleiva/fastautoml/blob/master/images/AirPassengers.png)

This dataset has to be imported in the following way to be used with the `fastautoml` library:

```python
>>> import pandas as pd
>>> air = pd.read_csv("AirPassengers.csv")
>>> ts = air["#Passengers"].values
```

In order to evaluate the quality of the predictions made with the `fastautoml.AutoTimeSeries` class, we will compare against a dummy model that as prediction for x<sub>t+1</sub> it just return the value x<sub>t</sub>.

```python
def dummy_score(ts):
    mean = np.mean(ts)
    u = np.sum([(ts[i] - ts[i-1])**2 for i in range(0, len(ts)-1)])
    v = np.sum([(ts[i] - mean)**2 for i in range(0, len(ts)-1)])
    score = 1 - u/v
    return score
```

If we apply our dummy model to the air passengers dataset we will get the following score:

```python
>>> ground_truth(ts)
0.870694834815031
```

The same dataset modeled with the `AutoTimeSeries` class provide the following score:

```python
>>> from fastautoml.fastautoml import AutoTimeSeries
>>> model = AutoTimeSeries()
>>> model.fit(data)
AutoTimeSeries()
>>> model.score(data)
0.9844207308319846
```

## Supported Models

The following families of models are currently supported for the auto-time series part:

* [AutoRegressive](https://en.wikipedia.org/wiki/Autoregressive_model)
* [MovingAverage](https://en.wikipedia.org/wiki/Moving_average)
* [ExponentialSmoothing](https://en.wikipedia.org/wiki/Exponential_smoothing)