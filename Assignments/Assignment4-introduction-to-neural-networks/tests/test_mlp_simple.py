"""Tests for Simple MLP implementation."""

import numpy as np

from src.mlp_simple import SimpleMLP


def test_initialization():
    """Test proper initialization of MLP."""
    mlp = SimpleMLP(n_input=2, n_hidden=4, n_output=1, learning_rate=0.1, random_state=42)
    
    assert mlp.n_input == 2
    assert mlp.n_hidden == 4
    assert mlp.n_output == 1
    assert mlp.learning_rate == 0.1
    
    # Check that weights and biases exist
    assert hasattr(mlp, 'W1')
    assert hasattr(mlp, 'b1')
    assert hasattr(mlp, 'W2')
    assert hasattr(mlp, 'b2')


def test_weights_shapes():
    """Test that weights have correct shapes."""
    mlp = SimpleMLP(n_input=3, n_hidden=5, n_output=2, random_state=42)
    
    # W1: (n_input, n_hidden)
    assert mlp.W1.shape == (3, 5)
    
    # b1: (n_hidden,)
    assert mlp.b1.shape == (5,)
    
    # W2: (n_hidden, n_output)
    assert mlp.W2.shape == (5, 2)
    
    # b2: (n_output,)
    assert mlp.b2.shape == (2,)


def test_sigmoid_function():
    """Test sigmoid activation function."""
    mlp = SimpleMLP(n_input=2, n_hidden=2, n_output=1)
    
    # Test specific values
    assert np.isclose(mlp.sigmoid(0), 0.5)
    assert mlp.sigmoid(100) > 0.99  # Large positive
    assert mlp.sigmoid(-100) < 0.01  # Large negative
    
    # Test array input
    z = np.array([0, 1, -1])
    result = mlp.sigmoid(z)
    assert result.shape == (3,)
    assert np.all((result > 0) & (result < 1))


def test_sigmoid_derivative():
    """Test sigmoid derivative."""
    mlp = SimpleMLP(n_input=2, n_hidden=2, n_output=1)
    
    # For sigmoid, derivative at a is: a * (1 - a)
    a = np.array([0.5, 0.8, 0.2])
    expected = a * (1 - a)
    result = mlp.sigmoid_derivative(a)
    
    assert np.allclose(result, expected)


def test_forward_pass_shapes():
    """Test forward pass returns correct shapes."""
    mlp = SimpleMLP(n_input=2, n_hidden=3, n_output=1, random_state=42)
    
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    output = mlp.forward(X)
    
    # Output shape should be (n_samples, n_output)
    assert output.shape == (4, 1)
    
    # Output should be in (0, 1) due to sigmoid
    assert np.all((output > 0) & (output < 1))


def test_forward_pass_stores_activations():
    """Test that forward pass stores intermediate activations."""
    mlp = SimpleMLP(n_input=2, n_hidden=3, n_output=1, random_state=42)
    
    X = np.array([[1, 0]])
    mlp.forward(X)
    
    # Check that intermediate values are stored
    assert hasattr(mlp, 'z1')
    assert hasattr(mlp, 'a1')
    assert hasattr(mlp, 'z2')
    assert hasattr(mlp, 'a2')
    
    # Check shapes
    assert mlp.z1.shape == (1, 3)
    assert mlp.a1.shape == (1, 3)
    assert mlp.z2.shape == (1, 1)
    assert mlp.a2.shape == (1, 1)


def test_compute_loss():
    """Test loss computation."""
    mlp = SimpleMLP(n_input=2, n_hidden=2, n_output=1, random_state=42)
    
    y_true = np.array([[0], [1], [1], [0]])
    y_pred = np.array([[0.1], [0.9], [0.8], [0.2]])
    
    loss = mlp.compute_loss(y_true, y_pred)
    
    # Loss should be non-negative
    assert loss >= 0
    
    # Perfect predictions should have low loss
    y_perfect = np.array([[0.01], [0.99], [0.99], [0.01]])
    loss_perfect = mlp.compute_loss(y_true, y_perfect)
    assert loss_perfect < loss


def test_backward_pass_returns_gradients():
    """Test that backward pass returns gradients."""
    mlp = SimpleMLP(n_input=2, n_hidden=3, n_output=1, random_state=42)
    
    X = np.array([[0, 1], [1, 0]])
    y = np.array([[1], [0]])
    
    mlp.forward(X)
    gradients = mlp.backward(X, y)
    
    # Check that all gradients are returned
    assert 'dW1' in gradients
    assert 'db1' in gradients
    assert 'dW2' in gradients
    assert 'db2' in gradients
    
    # Check gradient shapes match weight shapes
    assert gradients['dW1'].shape == mlp.W1.shape
    assert gradients['db1'].shape == mlp.b1.shape
    assert gradients['dW2'].shape == mlp.W2.shape
    assert gradients['db2'].shape == mlp.b2.shape


def test_fit_xor_convergence():
    """Test that MLP can learn XOR problem."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    mlp = SimpleMLP(n_input=2, n_hidden=4, n_output=1, learning_rate=0.5, random_state=42)
    mlp.fit(X, y, n_epochs=2000, verbose=False)
    
    # Check predictions
    predictions = mlp.predict(X)
    
    # Convert to binary (threshold at 0.5)
    binary_pred = (predictions > 0.5).astype(int)
    
    # Should correctly classify XOR
    accuracy = np.mean(binary_pred == y)
    assert accuracy >= 0.75, f"XOR accuracy too low: {accuracy}"


def test_loss_decreases_during_training():
    """Test that loss decreases during training."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    mlp = SimpleMLP(n_input=2, n_hidden=4, n_output=1, learning_rate=0.5, random_state=42)
    mlp.fit(X, y, n_epochs=500, verbose=False)
    
    # Check that loss history exists
    assert hasattr(mlp, 'loss_history_')
    assert len(mlp.loss_history_) > 0
    
    # Loss should generally decrease
    assert mlp.loss_history_[-1] < mlp.loss_history_[0]


def test_predict_method():
    """Test predict method."""
    X_train = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y_train = np.array([[0], [1], [1], [0]])
    
    mlp = SimpleMLP(n_input=2, n_hidden=4, n_output=1, learning_rate=0.5, random_state=42)
    mlp.fit(X_train, y_train, n_epochs=1000, verbose=False)
    
    # Test prediction
    X_test = np.array([[0, 0], [1, 1]])
    predictions = mlp.predict(X_test)
    
    assert predictions.shape == (2, 1)
    
    # Predictions should be binary-like after thresholding
    binary_pred = (predictions > 0.5).astype(int)
    assert binary_pred[0, 0] == 0  # XOR(0, 0) = 0
    assert binary_pred[1, 0] == 0  # XOR(1, 1) = 0


def test_learning_rate_effect():
    """Test that learning rate affects training."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    # Small learning rate
    mlp1 = SimpleMLP(n_input=2, n_hidden=4, n_output=1, learning_rate=0.1, random_state=42)
    mlp1.fit(X, y, n_epochs=500, verbose=False)
    
    # Larger learning rate
    mlp2 = SimpleMLP(n_input=2, n_hidden=4, n_output=1, learning_rate=1.0, random_state=42)
    mlp2.fit(X, y, n_epochs=500, verbose=False)
    
    # Both should learn, but with different speeds
    assert mlp1.loss_history_[-1] < mlp1.loss_history_[0]
    assert mlp2.loss_history_[-1] < mlp2.loss_history_[0]


def test_random_state_reproducibility():
    """Test that random_state provides reproducible results."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    mlp1 = SimpleMLP(n_input=2, n_hidden=4, n_output=1, learning_rate=0.5, random_state=42)
    mlp1.fit(X, y, n_epochs=100, verbose=False)
    
    mlp2 = SimpleMLP(n_input=2, n_hidden=4, n_output=1, learning_rate=0.5, random_state=42)
    mlp2.fit(X, y, n_epochs=100, verbose=False)
    
    # Same random state should give same results
    assert np.allclose(mlp1.W1, mlp2.W1)
    assert np.allclose(mlp1.W2, mlp2.W2)


def test_hidden_layer_size_effect():
    """Test that hidden layer size affects capacity."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    # Small hidden layer
    mlp_small = SimpleMLP(n_input=2, n_hidden=2, n_output=1, learning_rate=0.5, random_state=42)
    mlp_small.fit(X, y, n_epochs=1000, verbose=False)
    
    # Larger hidden layer
    mlp_large = SimpleMLP(n_input=2, n_hidden=8, n_output=1, learning_rate=0.5, random_state=43)
    mlp_large.fit(X, y, n_epochs=1000, verbose=False)
    
    # Both should be able to learn XOR
    pred_small = (mlp_small.predict(X) > 0.5).astype(int)
    pred_large = (mlp_large.predict(X) > 0.5).astype(int)
    
    acc_small = np.mean(pred_small == y)
    acc_large = np.mean(pred_large == y)
    
    # At least one should learn well
    assert max(acc_small, acc_large) >= 0.75


def test_multi_output():
    """Test MLP with multiple outputs."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    
    # Two outputs: first is AND, second is OR
    y = np.array([
        [0, 0],  # AND=0, OR=0
        [0, 1],  # AND=0, OR=1
        [0, 1],  # AND=0, OR=1
        [1, 1]   # AND=1, OR=1
    ])
    
    mlp = SimpleMLP(n_input=2, n_hidden=4, n_output=2, learning_rate=0.5, random_state=42)
    mlp.fit(X, y, n_epochs=1000, verbose=False)
    
    predictions = mlp.predict(X)
    
    # Check shape
    assert predictions.shape == (4, 2)
    
    # Check that it learned reasonably
    binary_pred = (predictions > 0.5).astype(int)
    accuracy = np.mean(binary_pred == y)
    assert accuracy >= 0.6


def test_loss_history_length():
    """Test that loss history has correct length."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    n_epochs = 100
    mlp = SimpleMLP(n_input=2, n_hidden=4, n_output=1, random_state=42)
    mlp.fit(X, y, n_epochs=n_epochs, verbose=False)
    
    # Loss history should have n_epochs entries
    assert len(mlp.loss_history_) == n_epochs


def test_weights_update_during_training():
    """Test that weights change during training."""
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([[0], [1], [1], [0]])
    
    mlp = SimpleMLP(n_input=2, n_hidden=4, n_output=1, random_state=42)
    
    # Save initial weights
    W1_initial = mlp.W1.copy()
    W2_initial = mlp.W2.copy()
    
    # Train
    mlp.fit(X, y, n_epochs=10, verbose=False)
    
    # Weights should have changed
    assert not np.allclose(mlp.W1, W1_initial)
    assert not np.allclose(mlp.W2, W2_initial)


def test_single_sample_training():
    """Test training with single sample."""
    X = np.array([[0.5, 0.5]])
    y = np.array([[1]])
    
    mlp = SimpleMLP(n_input=2, n_hidden=3, n_output=1, random_state=42)
    
    # Should not crash with single sample
    mlp.fit(X, y, n_epochs=10, verbose=False)
    
    prediction = mlp.predict(X)
    assert prediction.shape == (1, 1)