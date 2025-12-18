"""Perceptron implementation.

This module implements Rosenblatt's Perceptron (1957), the first
trainable neural network model with a learning algorithm.
"""

import numpy as np
from numpy.typing import NDArray


class Perceptron:
    """Rosenblatt's Perceptron with learning algorithm.

    The perceptron is a linear binary classifier that learns weights
    through an iterative update rule. It extends the McCulloch-Pitts
    neuron with trainable weights and a learning algorithm.

    Improvements over McCulloch-Pitts:
    - Real-valued inputs (not just binary)
    - Trainable weights (each input has its own adjustable weight)
    - Learnable bias (threshold is learned, not manually set)
    - Learning algorithm (weights can be automatically adjusted)

    The perceptron learning algorithm is guaranteed to converge if
    the training data is linearly separable.

    Parameters
    ----------
    n_inputs : int
        Number of input features.
    learning_rate : float, default=0.1
        Learning rate (eta) for weight updates. Controls the step size
        of weight adjustments.
    random_state : int or None, default=None
        Random seed for reproducibility of weight initialization.

    Attributes
    ----------
    n_inputs : int
        Number of input features.
    learning_rate : float
        Learning rate for weight updates.
    weights : ndarray of shape (n_inputs,)
        Weight vector.
    bias : float
        Bias term (replaces threshold: bias = -theta).
    errors_ : list
        Number of misclassifications in each epoch during training.

    Examples
    --------
    >>> # Train perceptron on AND gate
    >>> X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    >>> y = np.array([0, 0, 0, 1])
    >>> p = Perceptron(n_inputs=2, learning_rate=0.1, random_state=42)
    >>> p.fit(X, y, n_epochs=100)
    >>> p.predict(X)
    array([0, 0, 0, 1])
    """

    def __init__(self, n_inputs: int, learning_rate: float = 0.1, random_state: int | None = None) -> None:
        """Initialize a Perceptron.

        Parameters
        ----------
        n_inputs : int
            Number of input features.
        learning_rate : float, default=0.1
            Learning rate (eta) for weight updates.
        random_state : int or None, default=None
            Random seed for reproducibility.
        """
        self.n_inputs = n_inputs
        self.learning_rate = learning_rate
        self.random_state = random_state

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize weights and bias to small random values.

        Weights are initialized from a normal distribution with small values
        to break symmetry. The bias is initialized to zero.

        Notes
        -----
        Implementation tips:
        - Use np.random.RandomState(self.random_state) for reproducible random numbers
        - Initialize weights with rng.normal(loc=0.0, scale=0.01, size=self.n_inputs)
        - Initialize bias to 0.0
        """
        rng = np.random.RandomState(seed=self.random_state)

        self.weights = rng.normal(loc=0.0, scale=0.01, size=self.n_inputs)
        self.bias = 0.0

    def activation(self, z: float | NDArray[np.float64]) -> int | NDArray[np.int64]:
        """Step activation function.

        Returns 1 if z >= 0, else 0. This is the decision function
        that determines the predicted class.

        Parameters
        ----------
        z : float or array-like
            Net input (weighted sum + bias).

        Returns
        -------
        int or array-like
            1 if z >= 0, else 0.

        Examples
        --------
        >>> p = Perceptron(n_inputs=2)
        >>> p.activation(1.0)
        1
        >>> p.activation(-1.0)
        0
        """
        return np.where(z >= 0, 1, 0)

    def forward(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Compute perceptron output.

        Performs the forward pass: computes the weighted sum of inputs
        plus bias, then applies the activation function.

        Formula: y = activation(w^T x + b)

        Parameters
        ----------
        X : array-like, shape (n_samples, n_inputs)
            Input features.

        Returns
        -------
        array-like, shape (n_samples,)
            Predictions (0 or 1).

        Examples
        --------
        >>> p = Perceptron(n_inputs=2, random_state=42)
        >>> X = np.array([[0, 0], [1, 1]])
        >>> p.forward(X).shape
        (2,)

        Notes
        -----
        Implementation tips:
        - Compute net input: z = np.dot(X, self.weights) + self.bias
        - Apply activation function to z
        """
        z = np.dot(X, self.weights) + self.bias

        return self.activation(z)

    def fit(self, X: NDArray[np.float64], y: NDArray[np.int64], n_epochs: int = 100) -> "Perceptron":
        """Train the perceptron using the perceptron learning algorithm.

        The perceptron learning algorithm:
        1. For each training example (x, y_target):
            - Compute prediction: y_pred = activation(w·x + b)
            - If y_pred ≠ y_target:
                - Update weights: w = w + η · (y_target - y_pred) · x
                - Update bias: b = b + η · (y_target - y_pred)
        2. Repeat until convergence or max epochs reached

        Parameters
        ----------
        X : array-like, shape (n_samples, n_inputs)
            Training features.
        y : array-like, shape (n_samples,)
            Target values (0 or 1).
        n_epochs : int, default=100
            Maximum number of training epochs.

        Returns
        -------
        self : Perceptron
            Fitted perceptron.

        Notes
        -----
        Stores training history in self.errors_ (errors per epoch).
        Training stops early if no errors occur in an epoch.

        Implementation tips:
        - Initialize self.errors_ = []
        - For each epoch, count misclassifications
        - For each sample: compute error = y_true - y_pred
        - If error != 0: update weights and bias
        - Append error count to self.errors_
        - Break if errors == 0 (converged)
        """
        self.errors_ = []

        for _ in range(n_epochs):
            nr_of_errors = 0

            for x, target in zip(X, y, strict=False):
                prediction = self.forward(x)
                error = target - prediction

                if error != 0:
                    self.weights += self.learning_rate * error * x
                    self.bias += self.learning_rate * error

                    nr_of_errors += 1

            self.errors_.append(nr_of_errors)

            if nr_of_errors == 0:
                break

        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Make predictions on new data.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_inputs)
            Input features.

        Returns
        -------
        array-like, shape (n_samples,)
            Predicted class labels (0 or 1).

        Examples
        --------
        >>> p = Perceptron(n_inputs=2, random_state=42)
        >>> X_train = np.array([[0, 0], [1, 1]])
        >>> y_train = np.array([0, 1])
        >>> p.fit(X_train, y_train)
        >>> p.predict(np.array([[0, 1]]))
        array([0])

        Notes
        -----
        Implementation tips:
        - Simply call and return self.forward(X)
        """
        return self.forward(X)

    def score(self, X: NDArray[np.float64], y: NDArray[np.int64]) -> float:
        """Compute classification accuracy.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_inputs)
            Input features.
        y : array-like, shape (n_samples,)
            True labels.

        Returns
        -------
        float
            Accuracy score (0 to 1). Proportion of correct predictions.

        Examples
        --------
        >>> p = Perceptron(n_inputs=2, random_state=42)
        >>> X = np.array([[0, 0], [1, 1]])
        >>> y = np.array([0, 1])
        >>> p.fit(X, y)
        >>> p.score(X, y)
        1.0

        Notes
        -----
        Implementation tips:
        - Get predictions using self.predict(X)
        - Return np.mean(predictions == y)
        """
        predictions = self.predict(X)

        return np.mean(predictions == y)
