"""Ridge Regression implementation using closed-form solution."""

import numpy as np


class RidgeRegression:
    """
    Ridge Regression with L2 regularization.

    Implements Equation 3.44 from "The Elements of Statistical Learning":
    θ = (X^T X + αI)^(-1) X^T y

    Note: The intercept term is not regularized.

    Attributes:
        alpha: Regularization parameter (λ in the book).
        theta: Coefficient vector including intercept as first element.
    """

    def __init__(self, alpha: float = 0.0):
        """
        Initialize Ridge Regression model.

        Args:
            alpha: Regularization parameter
        """
        self.alpha = alpha

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "RidgeRegression":
        """
        Fit the ridge regression model using the closed-form solution.

        Args:
            X: Training data of shape (n_samples, n_features)
            Y: Target values of shape (n_samples,)

        Returns:
            self: The fitted model
        """
        n, m = X.shape

        # Add column of ones to X
        Ones_vector = np.ones(shape=(n, 1), dtype=float)
        X_with_ones = np.column_stack([Ones_vector, X])

        # Calculate theta using: θ = (X^T X + αI)^(-1) X^T y
        XTX = X_with_ones.T @ X_with_ones
        Alpha_I = self.alpha * np.eye(m + 1)
        Alpha_I[0, 0] = 0
        XTY = X_with_ones.T @ Y

        self.theta = np.linalg.inv(XTX + Alpha_I) @ XTY

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the fitted model.

        Args:
            X: Data of shape (n_samples, n_features)

        Returns:
            Predicted values of shape (n_samples,)
        """
        k, m = X.shape

        # Add column of ones to X
        Ones_vector = np.ones(shape=(k, 1), dtype=float)
        X_with_ones = np.column_stack([Ones_vector, X])

        # Predict
        Y_pred = X_with_ones @ self.theta

        return Y_pred
