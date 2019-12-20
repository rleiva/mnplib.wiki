# Optimal Feature Selection

Given a dataset X = {x<sub>1</sub>, ..., x<sub>p</sub>} composed by p features, and a target variable y, the _miscoding_ of the feature x<sub>j</sub> measures how difficult is to reconstruct y given x<sub>j</sub>, and the other way around. We are not only interested in to identify how much information x<sub>j</sub> contains about y, but also if x<sub>j</sub> contains additional information that is not related to y (which is a bad thing).

The `fastautoml.Miscoding` class allow us to compute the relevance of features, the quality of a dataset, and select the optimal subset of features to include in a stydy.

## Feature Relevance

Let's generate a synthetic dataset composed by 1000 random points belonging to 10 Gaussian blobs. The samples of the dataset are described by 20 features, from which only 4 are informative. Next figure shows the blobs projected into the two dimensional space defined by the features x<sub>8</sub> and x<sub>10</sub>.

![Ten Gaussian Blobs](https://github.com/rleiva/fastautoml/blob/master/images/10gaussianblobs.png)

For more information about how to identify the relevance of features using the `Miscoding` class see the following blog entries:

* Miscoding of Random Distributions
* Correlation vs Miscoding

# Mathematical Formulation
