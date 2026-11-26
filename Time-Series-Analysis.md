# Time Series Analysis

A time series is a sequence of data points X = {x<sub>1</sub>, x<sub>2</sub>, ..., x<sub>n</sub>} measured at fixed time intervals. From a machine learning point of view, forecasting a time series refer to the problem of estimating the unknown x<sub>t+1</sub> value given the known previous k values x<sub>t</sub>, ..., x<sub>t-k</sub>.

The `mnplib` library provides the class `TimeSeriesAnalysis` to analyze time series.

## Auto-miscoding

Auto-miscoding (see [Miscoding](https://github.com/rleiva/nescience/wiki/Feature-Selection)) allow us to estimate how relevant are the previous values of the time series to forecast future values. The auto-miscoding method compares the time series with a lagged version of itself, for multiple lag values. In this sense, auto-miscoding address the same problem than auto-correlation.

```python
import numpy as np
from statsmodels.graphics.tsaplots import plot_acf
import matplotlib.pyplot as plt
from statsmodels.api import datasets
```

Let's load a sample dataset, the Mauna Loa Weekly Atmospheric CO2 Data.

```python
co2  = datasets.co2.load_pandas()
data = co2.data.dropna(axis=0).values.flatten()
plt.plot(data)
```

![Mauna Loa Atmospheric CO2](https://github.com/rleiva/fastautoml/blob/master/images/mauna_loa.png)

Next code computes a classical auto-correlogram for this time series.

```python
plot_acf(data)
plt.title("Autocorrelation")
plt.xlabel("Lag")
plt.ylabel("Correlation")
plt.show()
```

![Auto-correlation](https://github.com/rleiva/fastautoml/blob/master/images/mauna_autocorrelation.png)

As we can observe, the auto-correlation tell us that all the past weeks have an equally high predictive power, which is not true. The problem is that auto-correlation is not defined for non-stationary time series (we need a constant mean and a constant standard deviation in order to compute auto-correlation).

Let see how auto-miscoding applies to the same time series:

```python
from mnplib.timeseries import TimeSeriesAnalysis
data_analysis = TimeSeriesAnalysis(max_lag=100).fit(data)
data_lags = data_analysis.lag_analysis()
```

Display the results

```python
plt.bar(x=np.arange(len(data_lags)), height=data_lags["miscoding"])plt.xlabel("Lag")
plt.ylabel("Miscoding")
plt.title("Auto-miscoding")
plt.show()
```

![Auto-miscoding](https://github.com/rleiva/fastautoml/blob/master/images/mauna_automiscoding.png)

As we can see, auto-miscoding is able to recognize that the time series has a seasonal component, even in the case of a non-stationary time series.

## Cross-miscoding

Cross-miscoding (see [Miscoding](https://github.com/rleiva/nescience/wiki/Feature-Selection)) allows us to estimate how relevant are the previous values of a multivariate time series to forecast future values. The cross-miscoding method compares the time series with a lagged version of its predictive features, for multiple lag values. In this sense, cross-miscoding address the same problem than cross-correlation.

```python
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.api import datasets
from mnplib.timeseries import TimeSeries
```
Let's start by loading the sample data: US Macroeconomic Data for 1959Q1 - 2009Q3.

```python
mdata = datasets.macrodata.load_pandas().data
mdata.plot()
plt.show()
```

![Auto-miscoding](https://github.com/rleiva/fastautoml/blob/master/images/us_macrodata.png)

Our goal is to identify which ones are the attributes that have a higher (temporal) predictive power over the unemployment rates. As an example, we will compare "realgdp" (real gross domestic product) and "realgovt" (real federal consumption expenditures & gross investment).

```python
y = mdata["unemp"]
X = mdata[["realgdp", "realgovt"]]
macro_analysis = TimeSeriesAnalysis(max_lag=50).fit(y, X)
macro_lags = macro_analysis.lag_analysis()
```

And let's compute the cross-miscoding of "unemp" with given a lagged version of "realgdp".

```python
realgdp = macro_lags[macro_lags["attribute"] == "realgdp"]
plt.xlabel("Lag")
plt.ylabel("Miscoding")
plt.title("Real federal consumption expenditures & gross investment")
plt.bar(x=np.arange(len(realgdp)), height=realgdp["miscoding"])
plt.show()
```

![Auto-miscoding](https://github.com/rleiva/fastautoml/blob/master/images/realgdp.png)

Let's compute the cross-miscoding of "unemp" with given a lagged version of "realgovt".

```python
realgovt = macro_lags[macro_lags["attribute"] == "realgovt"]
plt.xlabel("Lag")
plt.ylabel("Miscoding")
plt.title("Real gross domestic product")
plt.bar(x=np.arange(len(realgovt)), height=realgovt["miscoding"])
plt.show()
```

![Auto-miscoding](https://github.com/rleiva/fastautoml/blob/master/images/realgovt.png)

In the short term, it seems that "realgdp" has a higher predictive power than "realgovt".

## Forecasting

Let's load a sample dataset, the World Copper Market 1951-1975 Dataset.

```python
data = datasets.copper.load_pandas().data
copper = data["WORLDCONSUMPTION"]
copper.plot()
plt.show()
```

![World Copper Market](https://github.com/rleiva/fastautoml/blob/master/images/copper.png)

In order to evaluate the quality of the predictions made with the `TimeSeries` class, we will compare against a dummy model that as prediction for x<sub>t+1</sub> it just return the value x<sub>t</sub>.

```python
def dummy_score(ts):
    mean = np.mean(ts)
    u = np.sum([(ts[i] - ts[i-1])**2 for i in range(0, len(ts)-1)])
    v = np.sum([(ts[i] - mean)**2 for i in range(0, len(ts)-1)])
    score = 1 - u/v
    return score
```

If we apply our dummy model to the copper dataset we will get the following score:

```python
dummy_score(np.array(copper))
0.7077
```

The same dataset modeled with the `AutoTimeSeries` class provide the following score:

```python
from mnplib.timeseries import TimeSeries
model = TimeSeries()
model.fit(copper)
model.score(copper)
0.9077
```

## Supported Models

The following families of models are currently supported for the auto-time series part:

* [AutoRegressive](https://en.wikipedia.org/wiki/Autoregressive_model)
* [MovingAverage](https://en.wikipedia.org/wiki/Moving_average)
* [ExponentialSmoothing](https://en.wikipedia.org/wiki/Exponential_smoothing)