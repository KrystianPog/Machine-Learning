"""Implementation of Grid Search with cross-validation."""

from itertools import product
from typing import Self

import numpy as np
from sklearn.base import BaseEstimator

from src.cross_validator import KFoldCV


class GridSearchCV:
    """Grid Search with cross-validation."""

    def __init__(self, model: BaseEstimator, param_grid: dict, cv: int = 5, scoring: str = "r2"):
        """
        Initialize Grid Search with cross-validation.

        Parameters:
        -----------
        model : estimator object
            Model to tune (must have fit/predict methods)
        param_grid : dict
            Dictionary with parameter names (str) as keys and lists of
            parameter settings to try as values
        cv : int
            Number of cross-validation folds (default: 5)
        scoring : str
            Metric to optimize: 'r2', 'neg_mse', 'neg_mae'
        """
        self.model = model
        self.param_grid = param_grid
        self.cv = cv
        self.scoring = scoring

        self.best_params_ = None
        self.best_score_ = None
        self.best_model_ = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """
        Run grid search on all parameter combinations.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values

        Returns:
        --------
        self : GridSearchCV
            Fitted grid search object
        """
        grid = product(*self.param_grid.values())

        for combination in grid:
            params = dict(zip(self.param_grid.keys(), combination, strict=False))
            model = self.model.set_params(**params)

            cross_validation = KFoldCV(n_splits=self.cv, shuffle=False)
            score = np.mean(cross_validation.cross_val_score(model, X, y, scoring=self.scoring))

            if self.best_score_ is None:
                self.best_params_ = params
                self.best_score_ = score
                self.best_model_ = model

            elif self.best_score_ < score:
                self.best_params_ = params
                self.best_score_ = score
                self.best_model_ = model

        self.best_model_.fit(X, y)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using the best found parameters.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples to predict

        Returns:
        --------
        y_pred : array-like, shape (n_samples,)
            Predictions
        """
        if self.best_model_ is None:
            raise RuntimeError("Predict used before fit")

        y_pred = self.best_model_.predict(X)

        return y_pred
