# Reference API

## Class Miscoding

    Given a dataset X = {x1, ..., xp} composed by p features, and a target
    variable y, the miscoding of the feature xj measures how difficult is to
    reconstruct y given xj, and the other way around. We are not only
    interested in to identify how much information xj contains about y, but
    also if xj contains additional information that is not related
    to y (which is a bad thing).
    
            
    features_matrix(self)
        Compute a matrix of adjusted miscodings of each feature
        assuming the others
        
        Returns
        -------
        Return the matrix with the miscodings (float)
    
    fit(self, X, y)
        Learn empirically the miscoding of the features of X
        as a representation of y.
        
        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Sample vectors from which to compute miscoding.
            
        y : array-like, shape (n_samples)
            The target values as numbers or strings.
            
        Returns
        -------
        self
    
    miscoding_features(self, scope='join', mode='normalized')
        Return the miscoding of the target given the features
        
        Parameters
        ----------
        scope : the scope of miscoding, possible values are 'single' for
                single features, and 'join' for pairs of features.
        mode  : the mode of miscoding, possible values are 'regular' for
                the true miscoding, 'normalized' for normalized values that
                sum one, and 'partial' with positive and negative
                contritutions to dataset miscoding.
            
        Returns
        -------
        Return a numpy array with the miscodings
    
    miscoding_model(self, model)
        Compute the partial joint miscoding of the dataset used by a model
        
        Parameters
        ----------
        model : a model of one of the supported classes
                    
        Returns
        -------
        Return the miscoding (float)
    
    miscoding_subset(self, subset)
        Compute the partial joint miscoding of a subset of the dataset
        
        Parameters
        ----------
        subset : array-like, shape (n_features)
                 1 if the attribute is in use, 0 otherwise
            
        Returns
        -------
        Return the miscoding (float)