"""Implementation of Linear Regression using Ridge Regression Gradient Descent."""

from typing import Self

import matplotlib.pyplot as plt
import numpy as np


class RidgeRegressionGD:
    """Linear Regression using Ridge Regression Gradient Descent."""

    def __init__(
        self,
        alpha: float = 0.3,
        learning_rate: float = 0.01,
        num_iterations: int = 1000,
        tolerance: float = 1e-8,
        verbose: bool = True,
    ) -> None:
        """
        Initialize Ridge Regression Gradient Descent.

        Parameters:
        -----------
        alpha : float
            The alpha constant in ridge regression
        learning_rate : float
            The learning rate (alpha) for gradient descent
        num_iterations : int
            Maximum number of iterations
        tolerance : float
            Convergence tolerance for loss change
        verbose : bool
            Whether to print progress information
        """
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.num_iterations = num_iterations
        self.tolerance = tolerance
        self.verbose = verbose
        self.theta = None
        self.loss_history = []

    def _compute_loss(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> None:
        """Compute MSE loss."""
        m = len(y)
        predictions = X @ theta
        loss = (1 / (2 * m)) * np.sum((predictions - y) ** 2)
        return loss

    def _compute_gradient(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray, alpha: float) -> np.ndarray:
        """Compute gradient of MSE loss."""
        m = len(y)
        predictions = X @ theta
        gradient = (1 / m) * X.T @ (predictions - y) + (alpha / m) * theta
        gradient[0] = (1 / m) * np.sum(predictions - y)
        return gradient

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        """
        Fit the linear regression model using ridge regression gradient descent.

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
        # Add intercept term
        m, d = X.shape
        X_with_ones = np.column_stack([np.ones(m), X])

        # Initialize parameters
        self.theta = np.zeros(d + 1)

        # Stochastic gradient descent loop
        for iteration_nr in range(self.num_iterations):
            # Compute gradient
            gradient = self._compute_gradient(X_with_ones, y, self.theta, self.alpha)

            # Update parameters
            self.theta = self.theta - self.learning_rate * gradient

            # Compute and store loss
            loss = self._compute_loss(X_with_ones, y, self.theta)
            self.loss_history.append(loss)

            # Print progress
            if self.verbose and (iteration_nr % 100 == 0 or iteration_nr == self.num_iterations - 1):
                print(f"For iteration {iteration_nr}: loss = {loss:.6f}")

            # Check convergence
            if np.size(self.loss_history) > 1:
                loss_change = np.abs(self.loss_history[-1] - self.loss_history[-2])
                if loss_change < self.tolerance:
                    if self.verbose:
                        print(f"Converged at iteration {iteration_nr}")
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
        """Plot the loss function over iterations."""
        plt.figure(figsize=(10, 6))
        plt.plot(self.loss_history, linewidth=2)
        plt.xlabel("Iteration", fontsize=12)
        plt.ylabel("Loss J(θ)", fontsize=12)
        plt.title("Loss Function vs. Iteration", fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.show()
