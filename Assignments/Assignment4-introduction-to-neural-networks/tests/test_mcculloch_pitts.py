"""Tests for McCulloch-Pitts Neuron implementation."""

import numpy as np
from itertools import product

from src.mcculloch_pitts import McCullochPittsNeuron


def test_heaviside_scalar():
    """Test heaviside function with scalar input."""
    neuron = McCullochPittsNeuron(n_inputs=2, threshold=1)
    
    assert neuron.heaviside(1.0) == 1
    assert neuron.heaviside(0.0) == 1
    assert neuron.heaviside(-1.0) == 0
    assert neuron.heaviside(0.5) == 1
    assert neuron.heaviside(-0.5) == 0


def test_heaviside_array():
    """Test heaviside function with array input."""
    neuron = McCullochPittsNeuron(n_inputs=2, threshold=1)
    
    z = np.array([-2, -1, 0, 1, 2])
    expected = np.array([0, 0, 1, 1, 1])
    result = neuron.heaviside(z)
    
    assert np.array_equal(result, expected)


def test_forward_single_sample():
    """Test forward pass with single input sample."""
    neuron = McCullochPittsNeuron(n_inputs=2, threshold=1.5)
    
    # Test case 1: sum = 0, should output 0
    x = np.array([0, 0])
    assert neuron.forward(x) == 0
    
    # Test case 2: sum = 1, should output 0 (below threshold)
    x = np.array([1, 0])
    assert neuron.forward(x) == 0
    
    # Test case 3: sum = 2, should output 1 (at/above threshold)
    x = np.array([1, 1])
    assert neuron.forward(x) == 1


def test_forward_batch():
    """Test forward pass with batch input."""
    neuron = McCullochPittsNeuron(n_inputs=2, threshold=2)
    
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    
    expected = np.array([0, 0, 0, 1])
    result = neuron.forward(X)
    
    assert np.array_equal(result, expected)


def test_and_gate():
    """Test AND gate implementation."""
    # AND gate: fires only when ALL inputs are 1
    neuron = McCullochPittsNeuron(n_inputs=2, threshold=2)
    
    assert neuron.forward(np.array([0, 0])) == 0
    assert neuron.forward(np.array([0, 1])) == 0
    assert neuron.forward(np.array([1, 0])) == 0
    assert neuron.forward(np.array([1, 1])) == 1


def test_or_gate():
    """Test OR gate implementation."""
    # OR gate: fires when ANY input is 1
    neuron = McCullochPittsNeuron(n_inputs=2, threshold=1)
    
    assert neuron.forward(np.array([0, 0])) == 0
    assert neuron.forward(np.array([0, 1])) == 1
    assert neuron.forward(np.array([1, 0])) == 1
    assert neuron.forward(np.array([1, 1])) == 1


def test_truth_table_structure():
    """Test that truth_table returns correct structure."""
    neuron = McCullochPittsNeuron(n_inputs=2, threshold=1)
    
    truth_table = neuron.truth_table()
    
    # Check that it returns a dictionary
    assert isinstance(truth_table, dict)
    
    # Check that it has 'inputs' and 'outputs' keys
    assert 'inputs' in truth_table
    assert 'outputs' in truth_table
    
    # Check that inputs has 4 rows (2^2 combinations)
    inputs = truth_table['inputs']
    outputs = truth_table['outputs']
    
    assert len(inputs) == 4
    assert len(outputs) == 4


def test_truth_table_and():
    """Test truth table for AND gate."""
    neuron = McCullochPittsNeuron(n_inputs=2, threshold=2)
    
    truth_table = neuron.truth_table()
    inputs = truth_table['inputs']
    outputs = truth_table['outputs']
    
    # Verify each input-output pair
    expected_outputs = [0, 0, 0, 1]  # AND truth table
    
    for i, (inp, out) in enumerate(zip(inputs, outputs)):
        assert len(inp) == 2
        assert out == expected_outputs[i]


def test_truth_table_or():
    """Test truth table for OR gate."""
    neuron = McCullochPittsNeuron(n_inputs=2, threshold=1)
    
    truth_table = neuron.truth_table()
    outputs = truth_table['outputs']
    
    expected_outputs = [0, 1, 1, 1]  # OR truth table
    assert outputs == expected_outputs


def test_three_input_neuron():
    """Test neuron with 3 inputs."""
    # Create a neuron that fires when at least 2 inputs are active
    neuron = McCullochPittsNeuron(n_inputs=3, threshold=2)
    
    # Test some cases
    assert neuron.forward(np.array([0, 0, 0])) == 0  # sum=0
    assert neuron.forward(np.array([1, 0, 0])) == 0  # sum=1
    assert neuron.forward(np.array([1, 1, 0])) == 1  # sum=2
    assert neuron.forward(np.array([1, 1, 1])) == 1  # sum=3


def test_truth_table_three_inputs():
    """Test truth table generation for 3-input neuron."""
    neuron = McCullochPittsNeuron(n_inputs=3, threshold=2)
    
    truth_table = neuron.truth_table()
    inputs = truth_table['inputs']
    outputs = truth_table['outputs']
    
    # Should have 2^3 = 8 combinations
    assert len(inputs) == 8
    assert len(outputs) == 8
    
    # Verify all combinations are present
    expected_inputs = list(product([0, 1], repeat=3))
    for expected in expected_inputs:
        assert expected in inputs


def test_initialization():
    """Test proper initialization of neuron."""
    neuron = McCullochPittsNeuron(n_inputs=5, threshold=3.5)
    
    # Verify attributes are set
    assert neuron.n_inputs == 5
    assert neuron.threshold == 3.5