# A Comparison of AutoML libraries

In this entry we are going to compare different AutoML libraries against our fastautoml library. 

```python
train = pd.read_csv('/data/Numerai/numerai_training_data.csv', header=0)

train_bernie = train.drop([
    'id', 'era', 'data_type',
    'target_charles', 'target_elizabeth',
    'target_jordan', 'target_ken'], axis=1)

features = [f for f in list(train_bernie) if "feature" in f]
X = train_bernie[features]
y = train_bernie['target_bernie']
```

sklearn

>>> automl = autosklearn.classification.AutoSklearnClassifier()
>>> automl.fit(X, y)

