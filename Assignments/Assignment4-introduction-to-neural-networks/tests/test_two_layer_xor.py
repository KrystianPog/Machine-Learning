"""Tests for Two-Layer XOR Network implementation."""

import numpy as np

from src.two_layer_xor import TwoLayerXOR


def test_initialization():
    """Test that network initializes with weights."""
    network = TwoLayerXOR()
    
    # Check that weights exist
    assert hasattr(network, 'W1')
    assert hasattr(network, 'b1')
    assert hasattr(network, 'W2')
    assert hasattr(network, 'b2')
    
    # Check that weights are not None (should be set)
    assert network.W1 is not None
    assert network.b1 is not None
    assert network.W2 is not None
    assert network.b2 is not None


def test_weights_shape():
    """Test that weights have correct shapes."""
    network = TwoLayerXOR()
    
    # W1: (2, 2) - input to hidden
    assert network.W1.shape == (2, 2)
    
    # b1: (2,) - hidden layer biases
    assert network.b1.shape == (2,)
    
    # W2: (2, 1) - hidden to output
    assert network.W2.shape == (2, 1)
    
    # b2: (1,) - output bias
    assert network.b2.shape == (1,)


def test_heaviside_function():
    """Test the heaviside step function."""
    network = TwoLayerXOR()
    
    # Test scalar values
    assert network.heaviside(1.0) == 1
    assert network.heaviside(0.0) == 1
    assert network.heaviside(-1.0) == 0
    
    # Test array values
    z = np.array([-2, -1, 0, 1, 2])
    expected = np.array([0, 0, 1, 1, 1])
    result = network.heaviside(z)
    assert np.array_equal(result, expected)


def test_forward_pass_structure():
    """Test forward pass returns correct structure."""
    network = TwoLayerXOR()
    
    X = np.array([[0, 0]])
    y, h = network.forward(X)
    
    # y should be shape (1,)
    assert y.shape == (1,)
    
    # h should be shape (1, 2) - hidden activations
    assert h.shape == (1, 2)
    
    # Outputs should be binary
    assert y[0] in [0, 1]
    assert h[0, 0] in [0, 1]
    assert h[0, 1] in [0, 1]


def test_forward_batch():
    """Test forward pass with batch input."""
    network = TwoLayerXOR()
    
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    
    y, h = network.forward(X)
    
    # Check shapes
    assert y.shape == (4,)
    assert h.shape == (4, 2)
    
    # Check all outputs are binary
    assert all(val in [0, 1] for val in y)


def test_xor_truth_table():
    """Test that network correctly implements XOR."""
    network = TwoLayerXOR()
    
    # XOR truth table
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    expected_y = np.array([0, 1, 1, 0])
    
    predictions = network.predict(X)
    
    # Check that predictions match XOR
    assert np.array_equal(predictions, expected_y), \
        f"XOR failed: got {predictions}, expected {expected_y}"


def test_xor_individual_cases():
    """Test XOR for individual input cases."""
    network = TwoLayerXOR()
    
    # Test each XOR case individually
    assert network.predict(np.array([[0, 0]]))[0] == 0
    assert network.predict(np.array([[0, 1]]))[0] == 1
    assert network.predict(np.array([[1, 0]]))[0] == 1
    assert network.predict(np.array([[1, 1]]))[0] == 0


def test_verify_xor_method():
    """Test the built-in verify_xor method."""
    network = TwoLayerXOR()
    
    # The network should correctly implement XOR
    assert network.verify_xor() is True


def test_hidden_layer_representations():
    """Test that hidden layer creates useful representations."""
    network = TwoLayerXOR()
    
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    
    _, h = network.forward(X)
    
    # Hidden representations should be binary
    assert all(val in [0, 1] for val in h.flatten())
    
    # Hidden layer should create different representations
    # for inputs that need different outputs
    # Check that not all hidden activations are the same
    assert not np.all(h == h[0])


def test_linear_separability_in_hidden_space():
    """Test that XOR becomes linearly separable in hidden space."""
    network = TwoLayerXOR()
    
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    
    y_true = np.array([0, 1, 1, 0])
    _, h = network.forward(X)
    
    # In hidden space, XOR should be linearly separable
    # This means the hidden activations for class 0 and class 1
    # should be distinguishable
    
    # Get hidden representations for each class
    h_class_0 = h[y_true == 0]  # (0,0) and (1,1)
    h_class_1 = h[y_true == 1]  # (0,1) and (1,0)
    
    # Classes should have different hidden patterns
    # (at least one hidden unit should differ)
    for h0 in h_class_0:
        for h1 in h_class_1:
            assert not np.array_equal(h0, h1), \
                "Hidden representations should differ between classes"


def test_predict_wrapper():
    """Test that predict method works correctly."""
    network = TwoLayerXOR()
    
    X = np.array([[0, 1], [1, 1]])
    predictions = network.predict(X)
    
    assert predictions.shape == (2,)
    assert predictions[0] == 1  # XOR(0, 1) = 1
    assert predictions[1] == 0  # XOR(1, 1) = 0


def test_network_deterministic():
    """Test that network gives consistent outputs."""
    network = TwoLayerXOR()
    
    X = np.array([[0, 1]])
    
    # Run forward pass multiple times
    y1 = network.predict(X)
    y2 = network.predict(X)
    y3 = network.predict(X)
    
    # Should always give same output
    assert np.array_equal(y1, y2)
    assert np.array_equal(y2, y3)


def test_weight_values_reasonable():
    """Test that weight values are reasonable (not too large)."""
    network = TwoLayerXOR()
    
    # Weights should be reasonable magnitude (typically < 10)
    assert np.all(np.abs(network.W1) < 10)
    assert np.all(np.abs(network.b1) < 10)
    assert np.all(np.abs(network.W2) < 10)
    assert np.all(np.abs(network.b2) < 10)


def test_multiple_instances_independence():
    """Test that multiple network instances are independent."""
    network1 = TwoLayerXOR()
    network2 = TwoLayerXOR()
    
    # Both should solve XOR
    assert network1.verify_xor() is True
    assert network2.verify_xor() is True
    
    # Networks might have different weights but same behavior
    X = np.array([[0, 1], [1, 0]])
    assert np.array_equal(network1.predict(X), network2.predict(X))