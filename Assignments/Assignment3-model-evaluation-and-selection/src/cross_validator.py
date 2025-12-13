"""Implementation of K-Fold cross-validator."""

from typing import Generator

import numpy as np
from sklearn.base import BaseEstimator


class KFoldCV:
    """K-Fold cross-validator."""

    def __init__(self, n_splits: int = 5, shuffle: bool = True, random_state: int | None = None):
        """
        Initialize K-Fold cross-validator.

        Parameters:
        -----------
        n_splits : int
            Number of folds (default: 5)
        shuffle : bool
            Whether to shuffle data before splitting (default: True)
        random_state : int or None
            Random seed for reproducibility (default: None)
        """
        if n_splits < 2:
            raise ValueError("Number of splits must be 2 or more")

        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, X: np.ndarray, y: np.ndarray = None) -> Generator[np.ndarray, np.ndarray]:
        """
        Generate train/validation indices for each fold.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,), optional
            Target values (not used in basic K-Fold)

        Yields:
        -------
        train_idx : ndarray
            Training set indices for current fold
        val_idx : ndarray
            Validation set indices for current fold
        """
        n_samples, n_features = X.shape
        idx = np.arange(n_samples)

        if self.shuffle:
            np.random.seed(self.random_state)
            np.random.shuffle(idx)

        folds = np.array_split(idx, self.n_splits)

        for n in range(self.n_splits):
            train_idx = np.hstack(folds[:n] + folds[n + 1 :])
            val_idx = folds[n]

            yield train_idx, val_idx

    def cross_val_score(self, model: BaseEstimator, X: np.ndarray, y: np.ndarray, scoring: str = "r2") -> np.ndarray:
        """
        Evaluate model using cross-validation.

        Parameters:
        -----------
        model : estimator object
            Model with fit() and predict() methods
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values
        scoring : str
            Metric to use: 'r2', 'mse', 'mae'

        Returns:
        --------
        scores : ndarray, shape (n_splits,)
            Score for each fold
        """
        split = self.split(X, y)
        scores = np.empty(self.n_splits, dtype=float)

        for i, (train_idx, val_idx) in enumerate(split):
            model.fit(X[train_idx], y[train_idx])
            predictions = model.predict(X[val_idx])

            if scoring == "r2":
                scores[i] = 1 - np.sum((y[val_idx] - predictions) ** 2) / np.sum(
                    (y[val_idx] - np.mean(y[val_idx])) ** 2
                )

            if scoring == "mse":
                scores[i] = -np.sum((y[val_idx] - predictions) ** 2) / len(val_idx)

            if scoring == "mae":
                scores[i] = -np.sum(np.abs(y[val_idx] - predictions)) / len(val_idx)

        return scores
