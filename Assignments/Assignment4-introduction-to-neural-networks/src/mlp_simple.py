"""Simple Multi-Layer Perceptron implementation.

This module implements a simple MLP with one hidden layer,
trained using backpropagation and gradient descent.
"""

import numpy as np
from numpy.typing import NDArray


class SimpleMLP:
    """Simple Multi-Layer Perceptron with one hidden layer.

    This MLP uses sigmoid activation functions and is trained with
    backpropagation and gradient descent. It can solve non-linearly
    separable problems like XOR.

    The breakthrough that enabled training came with the backpropagation
    algorithm, popularized by Rumelhart, Hinton, and Williams in 1986.

    Architecture:
    - Input layer: receives features
    - Hidden layer: performs intermediate computations
    - Output layer: produces final prediction

    Parameters
    ----------
    n_input : int
        Number of input features.
    n_hidden : int
        Number of hidden neurons.
    n_output : int
        Number of output neurons.
    learning_rate : float, default=0.1
        Learning rate for gradient descent.
    random_state : int or None, default=None
        Random seed for reproducibility.

    Attributes
    ----------
    n_input : int
        Number of input features.
    n_hidden : int
        Number of hidden neurons.
    n_output : int
        Number of output neurons.
    learning_rate : float
        Learning rate for gradient descent.
    W1 : ndarray of shape (n_input, n_hidden)
        Weights from input to hidden layer.
    b1 : ndarray of shape (n_hidden,)
        Biases for hidden layer.
    W2 : ndarray of shape (n_hidden, n_output)
        Weights from hidden to output layer.
    b2 : ndarray of shape (n_output,)
        Biases for output layer.
    loss_history_ : list
        Loss values recorded during training.

    Examples
    --------
    >>> # Train MLP on XOR problem
    >>> X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    >>> y = np.array([[0], [1], [1], [0]])
    >>> mlp = SimpleMLP(n_input=2, n_hidden=4, n_output=1, learning_rate=0.5, random_state=42)
    >>> mlp.fit(X, y, n_epochs=1000, verbose=False)
    >>> predictions = mlp.predict(X)
    >>> binary_pred = (predictions > 0.5).astype(int)
    >>> binary_pred
    array([[0], [1], [1], [0]])
    """

    def __init__(
        self,
        n_input: int,
        n_hidden: int,
        n_output: int,
        learning_rate: float = 0.1,
        random_state: int | None = None,
    ) -> None:
        """Initialize a simple MLP with one hidden layer.

        Parameters
        ----------
        n_input : int
            Number of input features.
        n_hidden : int
            Number of hidden neurons.
        n_output : int
            Number of output neurons.
        learning_rate : float, default=0.1
            Learning rate for gradient descent.
        random_state : int or None, default=None
            Random seed for reproducibility.
        """
        self.n_input = n_input
        self.n_hidden = n_hidden
        self.n_output = n_output
        self.learning_rate = learning_rate
        self.random_state = random_state

        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        """Initialize weights and biases.

        Uses Xavier initialization for weights to help with training.
        Biases are initialized to zeros.

        Notes
        -----
        Implementation tips:
        - Use np.random.RandomState(self.random_state)
        - Xavier init for W1: rng.randn(...) * np.sqrt(1.0 / self.n_input)
        - Xavier init for W2: rng.randn(...) * np.sqrt(1.0 / self.n_hidden)
        - Initialize biases to zeros: np.zeros(...)
        """
        rng = np.random.RandomState(self.random_state)

        self.W1 = rng.randn(self.n_input, self.n_hidden) * np.sqrt(1.0 / self.n_input)
        self.W2 = rng.randn(self.n_hidden, self.n_output) * np.sqrt(1.0 / self.n_hidden)

        self.b1 = np.zeros(self.n_hidden)
        self.b2 = np.zeros(self.n_output)

    def sigmoid(self, z: NDArray[np.float64]) -> NDArray[np.float64]:
        """Sigmoid activation function.

        The sigmoid function squashes values to the range (0, 1).
        Formula: σ(z) = 1 / (1 + e^(-z))

        Parameters
        ----------
        z : array-like
            Input values.

        Returns
        -------
        array-like
            Sigmoid of input, in range (0, 1).

        Examples
        --------
        >>> mlp = SimpleMLP(n_input=2, n_hidden=2, n_output=1)
        >>> mlp.sigmoid(0.0)
        0.5
        >>> mlp.sigmoid(np.array([0, 1, -1]))
        array([0.5, 0.73105858, 0.26894142])

        Notes
        -----
        Implementation tips:
        - Clip z to prevent overflow: z = np.clip(z, -500, 500)
        - Return 1.0 / (1.0 + np.exp(-z))
        """
        z = np.clip(z, -500, 500)

        return 1.0 / (1.0 + np.exp(-z))

    def sigmoid_derivative(self, a: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute derivative of sigmoid function.

        The derivative is computed from the activation value, not the input.
        Formula: σ'(z) = σ(z) * (1 - σ(z)) = a * (1 - a)

        Parameters
        ----------
        a : array-like
            Activation values (output of sigmoid).

        Returns
        -------
        array-like
            Derivative of sigmoid at the given activations.

        Examples
        --------
        >>> mlp = SimpleMLP(n_input=2, n_hidden=2, n_output=1)
        >>> a = np.array([0.5, 0.8, 0.2])
        >>> mlp.sigmoid_derivative(a)
        array([0.25, 0.16, 0.16])

        Notes
        -----
        Implementation tips:
        - Return a * (1.0 - a)
        """
        return a * (1.0 - a)

    def forward(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Forward pass through the network.

        Computes the network output and stores intermediate values
        for backpropagation.

        Forward propagation:
        1. z1 = X @ W1 + b1  (hidden layer pre-activation)
        2. a1 = σ(z1)        (hidden layer activation)
        3. z2 = a1 @ W2 + b2 (output layer pre-activation)
        4. a2 = σ(z2)        (output layer activation)

        Parameters
        ----------
        X : array-like, shape (n_samples, n_input)
            Input data.

        Returns
        -------
        output : array-like, shape (n_samples, n_output)
            Network predictions.

        Notes
        -----
        IMPORTANT: Store intermediate values as instance attributes:
        - self.z1: hidden layer pre-activation
        - self.a1: hidden layer activation
        - self.z2: output layer pre-activation
        - self.a2: output layer activation (also the return value)

        These are needed for backpropagation!

        Implementation tips:
        - self.z1 = np.dot(X, self.W1) + self.b1
        - self.a1 = self.sigmoid(self.z1)
        - self.z2 = np.dot(self.a1, self.W2) + self.b2
        - self.a2 = self.sigmoid(self.z2)
        - return self.a2
        """
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.sigmoid(self.z2)

        return self.a2

    def backward(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        """Backward pass - compute gradients.

        Uses backpropagation to compute gradients of the loss with
        respect to all parameters.

        Backpropagation formulas:
        1. Output layer error: δ2 = a2 - y
        2. Output gradients:
           - dW2 = (1/m) * a1^T @ δ2
           - db2 = (1/m) * sum(δ2, axis=0)
        3. Hidden layer error: δ1 = (δ2 @ W2^T) * σ'(a1)
        4. Hidden gradients:
           - dW1 = (1/m) * X^T @ δ1
           - db1 = (1/m) * sum(δ1, axis=0)

        Parameters
        ----------
        X : array-like, shape (n_samples, n_input)
            Input data.
        y : array-like, shape (n_samples, n_output)
            Target values.

        Returns
        -------
        gradients : dict
            Dictionary with keys 'dW1', 'db1', 'dW2', 'db2' containing
            the gradients for each parameter.

        Examples
        --------
        >>> mlp = SimpleMLP(n_input=2, n_hidden=3, n_output=1, random_state=42)
        >>> X = np.array([[0, 1], [1, 0]])
        >>> y = np.array([[1], [0]])
        >>> mlp.forward(X)
        >>> gradients = mlp.backward(X, y)
        >>> 'dW1' in gradients
        True

        Notes
        -----
        Implementation tips:
        - m = X.shape[0]  # number of samples
        - delta2 = self.a2 - y
        - dW2 = (1.0 / m) * np.dot(self.a1.T, delta2)
        - db2 = (1.0 / m) * np.sum(delta2, axis=0)
        - delta1 = np.dot(delta2, self.W2.T) * self.sigmoid_derivative(self.a1)
        - dW1 = (1.0 / m) * np.dot(X.T, delta1)
        - db1 = (1.0 / m) * np.sum(delta1, axis=0)
        """
        m = X.shape[0]
        delta2 = self.a2 - y  # Output layer error
        dW2 = (1 / m) * self.a1.T @ delta2
        db2 = (1 / m) * np.sum(delta2, axis=0)

        delta1 = (delta2 @ self.W2.T) * self.sigmoid_derivative(self.a1)
        dW1 = (1 / m) * X.T @ delta1
        db1 = (1 / m) * np.sum(delta1, axis=0)

        gradients = {"dW2": dW2, "db2": db2, "dW1": dW1, "db1": db1}

        return gradients

    def fit(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
        n_epochs: int = 1000,
        verbose: bool = True,
    ) -> "SimpleMLP":
        """Train the network using gradient descent.

        Training loop:
        1. Forward pass: compute predictions
        2. Compute loss
        3. Backward pass: compute gradients
        4. Update weights: W = W - α * dW

        Parameters
        ----------
        X : array-like, shape (n_samples, n_input)
            Training data.
        y : array-like, shape (n_samples, n_output)
            Target values.
        n_epochs : int, default=1000
            Number of training epochs.
        verbose : bool, default=True
            Print loss every 100 epochs.

        Returns
        -------
        self : SimpleMLP
            Fitted MLP.

        Notes
        -----
        Stores loss history in self.loss_history_.

        Implementation tips:
        - Initialize self.loss_history_ = []
        - For each epoch:
          1. predictions = self.forward(X)
          2. loss = self.compute_loss(y, predictions)
          3. self.loss_history_.append(loss)
          4. gradients = self.backward(X, y)
          5. Update weights:
             - self.W1 -= self.learning_rate * gradients['dW1']
             - self.b1 -= self.learning_rate * gradients['db1']
             - self.W2 -= self.learning_rate * gradients['dW2']
             - self.b2 -= self.learning_rate * gradients['db2']
          6. if verbose and (epoch % 100 == 0): print loss
        """
        self.loss_history_ = []

        for epoch in range(n_epochs):
            predictions = self.forward(X)

            loss = self.compute_loss(y, predictions)
            self.loss_history_.append(loss)

            gradients = self.backward(X, y)

            self.W1 -= self.learning_rate * gradients["dW1"]
            self.b1 -= self.learning_rate * gradients["db1"]
            self.W2 -= self.learning_rate * gradients["dW2"]
            self.b2 -= self.learning_rate * gradients["db2"]

            if verbose and (epoch % 100 == 0):
                print(loss)

        return self

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Make predictions on new data.

        For binary classification, you can threshold predictions at 0.5.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_input)
            Input data.

        Returns
        -------
        array-like, shape (n_samples, n_output)
            Network predictions (probabilities in range 0-1).

        Examples
        --------
        >>> mlp = SimpleMLP(n_input=2, n_hidden=4, n_output=1, random_state=42)
        >>> X_train = np.array([[0, 0], [1, 1]])
        >>> y_train = np.array([[0], [1]])
        >>> mlp.fit(X_train, y_train, n_epochs=100, verbose=False)
        >>> predictions = mlp.predict(np.array([[0, 1]]))
        >>> predictions.shape
        (1, 1)

        Notes
        -----
        Implementation tips:
        - Simply return self.forward(X)
        """
        return self.forward(X)

    def compute_loss(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        """Compute binary cross-entropy loss.

        Binary cross-entropy loss formula:
        J = -1/m * sum(y*log(y_pred) + (1-y)*log(1-y_pred))

        Parameters
        ----------
        y_true : array-like, shape (n_samples, n_output)
            True target values.
        y_pred : array-like, shape (n_samples, n_output)
            Predicted values.

        Returns
        -------
        float
            Binary cross-entropy loss value.

        Notes
        -----
        IMPORTANT: Add small epsilon (1e-15) to prevent log(0).

        Implementation tips:
        - m = y_true.shape[0]
        - epsilon = 1e-15
        - y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        - loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        - return float(loss)
        """
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

        return float(loss)
