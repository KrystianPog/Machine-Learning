"""Tests for Perceptron implementation."""

import numpy as np

from src.perceptron import Perceptron


def test_initialization():
    """Test proper initialization of perceptron."""
    perceptron = Perceptron(n_inputs=3, learning_rate=0.1, random_state=42)
    
    assert perceptron.n_inputs == 3
    assert perceptron.learning_rate == 0.1
    assert hasattr(perceptron, 'weights')
    assert hasattr(perceptron, 'bias')


def test_weights_shape():
    """Test that weights are initialized with correct shape."""
    perceptron = Perceptron(n_inputs=5, random_state=42)
    
    assert perceptron.weights.shape == (5,)
    assert isinstance(perceptron.bias, (int, float, np.number))


def test_activation_function():
    """Test activation function returns binary outputs."""
    perceptron = Perceptron(n_inputs=2)
    
    # Test positive values
    assert perceptron.activation(1.5) in [0, 1]
    assert perceptron.activation(0.0) in [0, 1]
    assert perceptron.activation(-1.5) in [0, 1]


def test_forward_single_sample():
    """Test forward pass with single sample."""
    perceptron = Perceptron(n_inputs=2, random_state=42)
    perceptron.weights = np.array([0.5, 0.5])
    perceptron.bias = 0.0
    
    x = np.array([1.0, 1.0])
    output = perceptron.forward(x.reshape(1, -1))
    
    assert output.shape == (1,)
    assert output[0] in [0, 1]


def test_forward_batch():
    """Test forward pass with multiple samples."""
    perceptron = Perceptron(n_inputs=2, random_state=42)
    
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    
    output = perceptron.forward(X)
    
    assert output.shape == (4,)
    assert all(val in [0, 1] for val in output)


def test_fit_and_gate():
    """Test training on AND gate."""
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    y = np.array([0, 0, 0, 1])  # AND truth table
    
    perceptron = Perceptron(n_inputs=2, learning_rate=0.1, random_state=42)
    perceptron.fit(X, y, n_epochs=100)
    
    # Check that errors list exists and training progressed
    assert hasattr(perceptron, 'errors_')
    assert len(perceptron.errors_) <= 100
    
    # Check that final predictions are correct
    predictions = perceptron.predict(X)
    assert np.array_equal(predictions, y)


def test_fit_or_gate():
    """Test training on OR gate."""
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    y = np.array([0, 1, 1, 1])  # OR truth table
    
    perceptron = Perceptron(n_inputs=2, learning_rate=0.1, random_state=42)
    perceptron.fit(X, y, n_epochs=100)
    
    # Check that training converged
    predictions = perceptron.predict(X)
    assert np.array_equal(predictions, y)


def test_predict():
    """Test predict method."""
    X_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_train = np.array([0, 0, 0, 1])
    
    perceptron = Perceptron(n_inputs=2, learning_rate=0.1, random_state=42)
    perceptron.fit(X_train, y_train, n_epochs=100)
    
    # Test prediction on new data
    X_test = np.array([[0, 0], [1, 1]])
    predictions = perceptron.predict(X_test)
    
    assert predictions.shape == (2,)
    assert predictions[0] == 0  # AND(0, 0) = 0
    assert predictions[1] == 1  # AND(1, 1) = 1


def test_score():
    """Test accuracy scoring."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 0, 0, 1])
    
    perceptron = Perceptron(n_inputs=2, learning_rate=0.1, random_state=42)
    perceptron.fit(X, y, n_epochs=100)
    
    accuracy = perceptron.score(X, y)
    
    assert 0.0 <= accuracy <= 1.0
    assert accuracy == 1.0  # Should achieve perfect accuracy on AND


def test_convergence():
    """Test that perceptron converges on linearly separable data."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 1])  # OR gate
    
    perceptron = Perceptron(n_inputs=2, learning_rate=0.1, random_state=42)
    perceptron.fit(X, y, n_epochs=100)
    
    # Check that errors decreased to zero
    assert perceptron.errors_[-1] == 0


def test_errors_tracking():
    """Test that errors are tracked during training."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 0, 0, 1])
    
    perceptron = Perceptron(n_inputs=2, learning_rate=0.1, random_state=42)
    perceptron.fit(X, y, n_epochs=50)
    
    # Errors list should exist and have entries
    assert hasattr(perceptron, 'errors_')
    assert len(perceptron.errors_) > 0
    assert len(perceptron.errors_) <= 50
    
    # Errors should generally decrease
    if len(perceptron.errors_) > 1:
        assert perceptron.errors_[-1] <= perceptron.errors_[0]


def test_learning_rate_effect():
    """Test that different learning rates affect training."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 1])
    
    # Train with small learning rate
    p1 = Perceptron(n_inputs=2, learning_rate=0.01, random_state=42)
    p1.fit(X, y, n_epochs=100)
    
    # Train with larger learning rate
    p2 = Perceptron(n_inputs=2, learning_rate=0.5, random_state=42)
    p2.fit(X, y, n_epochs=100)
    
    # Both should converge eventually
    assert p1.score(X, y) >= 0.75
    assert p2.score(X, y) >= 0.75


def test_random_state_reproducibility():
    """Test that random_state provides reproducible results."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 1])
    
    p1 = Perceptron(n_inputs=2, learning_rate=0.1, random_state=42)
    p1.fit(X, y, n_epochs=50)
    
    p2 = Perceptron(n_inputs=2, learning_rate=0.1, random_state=42)
    p2.fit(X, y, n_epochs=50)
    
    # Should have same weights (within numerical precision)
    assert np.allclose(p1.weights, p2.weights)
    assert np.isclose(p1.bias, p2.bias)


def test_higher_dimensional_input():
    """Test perceptron with more than 2 features."""
    # 3D data that is linearly separable
    X = np.array([
        [0, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [1, 1, 1]
    ])
    y = np.array([0, 0, 0, 1])
    
    perceptron = Perceptron(n_inputs=3, learning_rate=0.1, random_state=42)
    perceptron.fit(X, y, n_epochs=100)
    
    # Check predictions
    predictions = perceptron.predict(X)
    accuracy = np.mean(predictions == y)
    
    assert accuracy >= 0.75  # Should learn reasonably well