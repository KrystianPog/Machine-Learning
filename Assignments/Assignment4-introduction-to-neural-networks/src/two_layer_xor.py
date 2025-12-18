"""Two-Layer XOR Network implementation.

This module implements a manually-configured two-layer neural network
that solves the XOR problem, demonstrating how multi-layer networks
can solve non-linearly separable problems.
"""

import numpy as np
from numpy.typing import NDArray


class TwoLayerXOR:
    """Two-layer neural network for XOR problem.

    This network manually configures weights to solve XOR, demonstrating
    that multi-layer networks can solve problems that single-layer
    networks (like perceptrons) cannot.

    Key insight: XOR can be expressed as a combination of linearly
    separable functions:
        XOR(x1, x2) = (x1 OR x2) AND NOT(x1 AND x2)

    Architecture:
    - Input layer: 2 neurons (x1, x2)
    - Hidden layer: 2 neurons (h1, h2)
        - h1 computes AND: fires when both inputs are 1
        - h2 computes OR: fires when at least one input is 1
    - Output layer: 1 neuron (y)
        - Combines hidden neurons to produce XOR

    The network uses the Heaviside step function as activation.

    Attributes
    ----------
    W1 : ndarray of shape (2, 2)
        Weights from input to hidden layer.
    b1 : ndarray of shape (2,)
        Biases for hidden layer.
    W2 : ndarray of shape (2, 1)
        Weights from hidden to output layer.
    b2 : ndarray of shape (1,)
        Bias for output layer.

    Examples
    --------
    >>> network = TwoLayerXOR()
    >>> X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    >>> predictions = network.predict(X)
    >>> predictions
    array([0, 1, 1, 0])
    >>> network.verify_xor()
    True
    """

    def __init__(self) -> None:
        """Initialize a 2-layer network for XOR."""
        self.W1 = np.array([[1, 1], [1, 1]])
        self.b1 = np.array([-1.5, -0.5])
        self.W2 = np.array([[-1], [1]])
        self.b2 = np.array([-0.5])

    def heaviside(self, z: float | NDArray[np.float64]) -> int | NDArray[np.int64]:
        """Step activation function.

        Parameters
        ----------
        z : float or array-like
            Input value(s).

        Returns
        -------
        int or array-like
            1 if z >= 0, else 0.

        Examples
        --------
        >>> network = TwoLayerXOR()
        >>> network.heaviside(1.0)
        1
        >>> network.heaviside(np.array([-1, 0, 1]))
        array([0, 1, 1])
        """
        return np.where(z >= 0, 1, 0)

    def forward(self, X: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Forward pass through the network.

        Computes the network output and hidden layer activations.

        Forward propagation:
        1. z1 = X @ W1 + b1  (hidden layer pre-activation)
        2. h = H(z1)         (hidden layer activation)
        3. z2 = h @ W2 + b2  (output layer pre-activation)
        4. y = H(z2)         (output layer activation)

        Parameters
        ----------
        X : array-like, shape (n_samples, 2)
            Input features.

        Returns
        -------
        y : array-like, shape (n_samples,)
            Network output (0 or 1).
        h : array-like, shape (n_samples, 2)
            Hidden layer activations (for analysis).

        Examples
        --------
        >>> network = TwoLayerXOR()
        >>> X = np.array([[0, 1]])
        >>> y, h = network.forward(X)
        >>> y
        array([1])
        >>> h
        array([[0, 1]])
        """
        z1 = np.dot(X, self.W1) + self.b1
        h = self.heaviside(z1)

        z2 = np.dot(h, self.W2) + self.b2
        y = self.heaviside(z2)
        y = y.flatten()

        return y, h

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Make predictions (wrapper around forward).

        Parameters
        ----------
        X : array-like, shape (n_samples, 2)
            Input features.

        Returns
        -------
        array-like, shape (n_samples,)
            Predicted outputs (0 or 1).

        Examples
        --------
        >>> network = TwoLayerXOR()
        >>> network.predict(np.array([[0, 0], [1, 1]]))
        array([0, 0])
        """
        y, h = self.forward(X)

        return y

    def verify_xor(self) -> bool:
        """Verify the network correctly computes XOR.

        Tests the network on all four XOR input combinations
        and checks if the outputs match the expected XOR truth table.

        Returns
        -------
        bool
            True if all XOR outputs are correct, False otherwise.

        Examples
        --------
        >>> network = TwoLayerXOR()
        >>> network.verify_xor()
        True
        """
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y_true = np.array([0, 1, 1, 0])

        y_pred = self.predict(X)

        return np.array_equal(y_pred, y_true)
