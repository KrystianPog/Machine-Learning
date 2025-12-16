"""McCulloch-Pitts Neuron implementation.

This module implements the McCulloch-Pitts neuron model (1943),
the first mathematical model of an artificial neuron.
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from itertools import product


class McCullochPittsNeuron:
    """McCulloch-Pitts Neuron model.

    The M-P neuron is the first mathematical model of an artificial neuron,
    proposed by Warren McCulloch and Walter Pitts in 1943. It takes binary
    inputs and produces a binary output based on a threshold.

    Key properties:
    - All inputs are binary (0 or 1)
    - All weights are equal (fixed at 1)
    - Threshold θ must be set manually
    - Output is binary (fire or don't fire)

    Parameters
    ----------
    n_inputs : int
        Number of input connections.
    threshold : float
        Firing threshold (theta). The neuron fires when sum(inputs) >= threshold.

    Attributes
    ----------
    n_inputs : int
        Number of input connections.
    threshold : float
        Firing threshold value.

    Examples
    --------
    >>> # Create an AND gate (fires only when ALL inputs are 1)
    >>> and_neuron = McCullochPittsNeuron(n_inputs=2, threshold=2)
    >>> and_neuron.forward(np.array([1, 1]))
    1
    >>> and_neuron.forward(np.array([1, 0]))
    0

    >>> # Create an OR gate (fires when ANY input is 1)
    >>> or_neuron = McCullochPittsNeuron(n_inputs=2, threshold=1)
    >>> or_neuron.forward(np.array([0, 1]))
    1
    """

    def __init__(self, n_inputs: int, threshold: float) -> None:
        """Initialize a McCulloch-Pitts neuron.

        Parameters
        ----------
        n_inputs : int
            Number of input connections.
        threshold : float
            Firing threshold (theta).
        """
        self.n_inputs = n_inputs
        self.threshold = threshold

    def heaviside(self, z: float | NDArray[np.float64]) -> int | NDArray[np.int64]:
        """Heaviside step function.

        The Heaviside function is the activation function used in the M-P neuron.
        It outputs 1 if the input is greater than or equal to 0, and 0 otherwise.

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
        >>> neuron = McCullochPittsNeuron(n_inputs=2, threshold=1)
        >>> neuron.heaviside(1.0)
        1
        >>> neuron.heaviside(-1.0)
        0
        >>> neuron.heaviside(np.array([-1, 0, 1]))
        array([0, 1, 1])
        """
        return np.where(z >= 0, 1, 0)

    def forward(self, x: NDArray[np.int64]) -> int | NDArray[np.int64]:
        """Compute the neuron output.

        In the M-P model, all weights are equal to 1. The neuron computes
        the sum of all inputs and compares it to the threshold.

        Formula: y = H(sum(x_i) - threshold)

        Parameters
        ----------
        x : array-like, shape (n_inputs,) or (n_samples, n_inputs)
            Binary input(s). Can be a 1D array for a single sample or
            2D array for multiple samples.

        Returns
        -------
        int or array-like
            Neuron output (0 or 1). Returns int for single sample,
            array for multiple samples.

        Examples
        --------
        >>> neuron = McCullochPittsNeuron(n_inputs=2, threshold=2)
        >>> neuron.forward(np.array([1, 1]))
        1
        >>> neuron.forward(np.array([[0, 0], [1, 1]]))
        array([0, 1])
        """
        x = np.asanyarray(x, dtype=np.int64)

        sum_x = np.sum(x, axis=-1)
        y = self.heaviside(sum_x - self.threshold)

        return y

    def truth_table(self) -> dict[str, list[Any]]:
        """Generate the complete truth table for 2-input neuron.

        Generates all possible input combinations and their corresponding
        outputs for a neuron with n_inputs.

        Returns
        -------
        dict
            Dictionary with 'inputs' and 'outputs' keys.
            - 'inputs': list of tuples, each representing an input combination
            - 'outputs': list of ints, corresponding output for each input

        Examples
        --------
        >>> neuron = McCullochPittsNeuron(n_inputs=2, threshold=2)
        >>> truth_table = neuron.truth_table()
        >>> truth_table['inputs']
        [(0, 0), (0, 1), (1, 0), (1, 1)]
        >>> truth_table['outputs']
        [0, 0, 0, 1]
        """
        truth_table = {"inputs": [], "outputs": []}

        combinations = product([0, 1], repeat=self.n_inputs)

        for combination in combinations:
            truth_table["inputs"].append(combination)
            truth_table["outputs"].append(int(self.forward(combination)))

        return truth_table
