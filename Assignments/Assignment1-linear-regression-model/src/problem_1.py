"""Linear Regression implementation using closed-form solution."""

import numpy as np


class LinearRegression:
    """
    Linear Regression using Ordinary Least Squares (OLS).

    Implements Equation 3.4 from "The Elements of Statistical Learning":
    θ = (X^T X)^(-1) X^T y

    Attributes:
        theta: Coefficient vector including intercept as first element.
    """

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "LinearRegression":
        """
        Fit the linear regression model using the closed-form solution.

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

        # Calculate theta using: θ = (X^T X)^(-1) X^T Y
        XTX = X_with_ones.T @ X_with_ones
        XTY = X_with_ones.T @ Y

        self.theta = np.linalg.inv(XTX) @ XTY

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
