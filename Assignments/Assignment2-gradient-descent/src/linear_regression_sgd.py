"""Implementation of Linear Regression using Stochastic Gradient Descent."""

from typing import Self

import matplotlib.pyplot as plt
import numpy as np


class LinearRegressionSGD:
    """Linear Regression using Stochastic Gradient Descent."""

    def __init__(
        self, learning_rate: float = 0.01, num_epochs: int = 1000, tolerance: float = 1e-8, verbose: bool = True
    ) -> None:
        """
        Initialize Stochastic Gradient Descent.

        Parameters:
        -----------
        learning_rate : float
            The learning rate (alpha) for gradient descent
        num_epochs : int
            Maximum number of epochs
        tolerance : float
            Convergence tolerance for loss change
        verbose : bool
            Whether to print progress information
        """
        self.learning_rate = learning_rate
        self.num_epochs = num_epochs
        self.tolerance = tolerance
        self.verbose = verbose
        self.theta = None
        self.loss_history = []

    def _compute_loss(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
        """Compute MSE loss."""
        m = len(y)
        predictions = X @ theta
        loss = (1 / (2 * m)) * np.sum((predictions - y) ** 2)
        return loss

    def _compute_gradient(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Compute gradient of MSE loss."""
        predictions = X @ theta
        gradient = X.T * (predictions - y)
        return gradient

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """
        Fit the linear regression model using stochastic gradient descent.

        Parameters:
        -----------
        X : numpy array of shape (m, d)
            Training features (without intercept column)
        y : numpy array of shape (m,)
            Training targets

        Returns:
        --------
        self : object
            Returns self for method chaining
        """
        m, d = X.shape

        # Initialize parameters
        self.theta = np.zeros(d + 1)

        # Stochastic gradient descent loop
        for epoch_nr in range(self.num_epochs):
            # Shuffle the data
            permutation = np.random.permutation(m)
            X_shuffled = X[permutation]
            y_shuffled = y[permutation]

            # Add intercept term
            X_with_ones = np.column_stack([np.ones(m), X_shuffled])

            for parameter_nr in range(m):
                # Compute gradient
                gradient = self._compute_gradient(X_with_ones[parameter_nr], y_shuffled[parameter_nr], self.theta)

                # Update parameters
                self.theta = self.theta - self.learning_rate * gradient

            # Compute and store loss
            loss = self._compute_loss(X_with_ones, y_shuffled, self.theta)
            self.loss_history.append(loss)

            # Print progress
            if self.verbose and (epoch_nr % 100 == 0 or epoch_nr == self.num_epochs - 1):
                print(f"For epoch {epoch_nr}: loss = {loss:.6f}")

            # Check convergence
            if np.size(self.loss_history) > 1:
                loss_change = np.abs(self.loss_history[-1] - self.loss_history[-2])
                if loss_change < self.tolerance:
                    if self.verbose:
                        print(f"Converged at epoch {epoch_nr}")
                    break

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.

        Parameters:
        -----------
        X : numpy array of shape (m, d)
            Feature matrix (without intercept column)

        Returns:
        --------
        predictions : numpy array of shape (m,)
            Predicted target values
        """
        m = X.shape[0]
        X_with_ones = np.column_stack([np.ones(m), X])

        predictions = X_with_ones @ self.theta

        return predictions

    def plot_loss_history(self) -> None:
        """Plot the loss function over epochs."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.loss_history, linewidth=2)
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Loss J(θ)", fontsize=12)
        plt.title("Loss Function vs. Epoch", fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.show()
