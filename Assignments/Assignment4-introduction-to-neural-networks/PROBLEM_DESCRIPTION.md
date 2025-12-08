# Introduction to Neural Networks Lab

## Overview

This lab explores the foundations of artificial neural networks, from biological inspiration to the mathematical models that power modern AI. You'll implement key algorithms from scratch and understand the historical progression that led to deep learning.

**Lab structure:**
- **Part 1:** Theory and concepts (biological neurons → McCulloch-Pitts → Perceptron → XOR problem)
- **Part 2:** Implementation exercises (3 from scratch, 3 applied)
- **Part 3:** Final integrated challenge

---

## Part 1: Theory and Concepts

### 1.1 Biological Inspiration: The Neuron

Artificial neural networks are inspired by the biological neurons in the human brain. Understanding this connection helps grasp the design of artificial models.

**Biological Neuron Components:**

- **Dendrites**: Receive signals from other neurons
- **Soma (Cell Body)**: Processes the incoming information
- **Axon**: Transmits the output signal to other neurons
- **Synapse**: Point of connection between neurons, where signal transmission occurs

**Key insight:** A biological neuron receives multiple input signals, integrates them, and "fires" (produces an output) only if the combined signal exceeds a threshold. This all-or-nothing behavior inspired the first artificial neuron models.

**Mathematical abstraction:**
$$\text{output} = f\left(\sum_{i=1}^{n} w_i x_i - \theta\right)$$

where:
- $x_i$ are input signals
- $w_i$ are connection strengths (weights)
- $\theta$ is the firing threshold
- $f$ is an activation function

### 1.2 The McCulloch-Pitts Neuron (1943)

Warren McCulloch and Walter Pitts proposed the first mathematical model of a neuron in 1943, laying the groundwork for neural computation.

**Model definition:**

The M-P neuron takes binary inputs $x_1, x_2, \ldots, x_n \in \{0, 1\}$ and produces a binary output $y \in \{0, 1\}$:

$$y = H\left(\sum_{i=1}^{n} x_i - \theta\right)$$

where $H$ is the **Heaviside step function**:

$$H(z) = \begin{cases} 1, & z \geq 0 \\ 0, & z < 0 \end{cases}$$

**Key properties:**
- All inputs are binary (0 or 1)
- All weights are equal (fixed at 1)
- Threshold $\theta$ must be set manually
- Output is binary (fire or don't fire)

**Implementing logical operators:**

The M-P neuron can implement basic Boolean functions by choosing appropriate thresholds:

**AND operator** (with $n$ inputs):
$$y = H\left(\sum_{i=1}^{n} x_i - n\right)$$

The neuron fires only when ALL inputs are 1.

| $x_1$ | $x_2$ | $\sum x_i$ | $\sum x_i - 2$ | $y$ |
|-------|-------|------------|----------------|-----|
| 0 | 0 | 0 | -2 | 0 |
| 0 | 1 | 1 | -1 | 0 |
| 1 | 0 | 1 | -1 | 0 |
| 1 | 1 | 2 | 0 | 1 |

**OR operator** (with $n$ inputs):
$$y = H\left(\sum_{i=1}^{n} x_i - 1\right)$$

The neuron fires when ANY input is 1.

| $x_1$ | $x_2$ | $\sum x_i$ | $\sum x_i - 1$ | $y$ |
|-------|-------|------------|----------------|-----|
| 0 | 0 | 0 | -1 | 0 |
| 0 | 1 | 1 | 0 | 1 |
| 1 | 0 | 1 | 0 | 1 |
| 1 | 1 | 2 | 1 | 1 |

**NOT operator** (single input):
$$y = H(-x_1 + 0.5) = H(0.5 - x_1)$$

This requires an inhibitory connection (negative weight), extending the original model.

**Limitations of McCulloch-Pitts:**
1. Only accepts binary inputs
2. All weights are equal (no learning)
3. Threshold must be manually specified
4. Cannot handle non-linearly separable functions

### 1.3 Linear Separability

A fundamental concept in understanding neural network capabilities is **linear separability**.

**Definition:** A Boolean function is **linearly separable** if there exists a hyperplane that separates the inputs that produce output 1 from those that produce output 0.

In 2D, this means we can draw a straight line to separate the two classes.

**Geometric interpretation:**

For a neuron with two inputs, the decision boundary is:
$$w_1 x_1 + w_2 x_2 = \theta$$

This defines a line in 2D space. The neuron outputs 1 on one side of the line and 0 on the other.

**AND is linearly separable:**
```
x₂
 ↑
 1 |  ○     ●      ← (1,1) is the only 1
   |
 0 |  ○     ○
   +-------→ x₁
     0     1

A line can separate ● from ○
```

**OR is linearly separable:**
```
x₂
 ↑
 1 |  ●     ●
   |
 0 |  ○     ●
   +-------→ x₁
     0     1

A line can separate ● from ○
```

**Why linear separability matters:**
Single-layer neural networks (M-P neurons, perceptrons) can ONLY learn linearly separable functions. This is their fundamental limitation.

### 1.4 Rosenblatt's Perceptron (1957)

Frank Rosenblatt introduced the perceptron, extending the M-P neuron with trainable weights.

**Model definition:**

$$y = f\left(\sum_{i=1}^{n} w_i x_i + b\right) = f(\mathbf{w}^T \mathbf{x} + b)$$

where:
- $x_i$ can be real numbers (not just binary)
- $w_i$ are learnable weights
- $b$ is a learnable bias (replaces threshold: $b = -\theta$)
- $f$ is the activation function

**Improvements over McCulloch-Pitts:**
1. **Real-valued inputs**: Not limited to binary
2. **Trainable weights**: Each input has its own adjustable weight
3. **Learnable bias**: Threshold is learned, not manually set
4. **Learning algorithm**: Weights can be automatically adjusted

**The Perceptron Learning Algorithm:**

```
Initialize: w = 0, b = 0
Repeat until convergence:
    For each training example (x, y_target):
        y_pred = sign(w·x + b)
        if y_pred ≠ y_target:
            w = w + η · y_target · x
            b = b + η · y_target
```

where $\eta$ is the learning rate.

**Key insight:** The algorithm adjusts weights to reduce classification errors. If the prediction is wrong, it moves the decision boundary toward correctly classifying the misclassified point.

**Perceptron Convergence Theorem:**
If the training data is linearly separable, the perceptron learning algorithm is guaranteed to converge to a solution in a finite number of steps.

**Vectorized form:**

For computational efficiency, we can absorb the bias into the weight vector:

$$\tilde{\mathbf{x}} = \begin{bmatrix} 1 \\ x_1 \\ x_2 \\ \vdots \\ x_n \end{bmatrix}, \quad \tilde{\mathbf{w}} = \begin{bmatrix} b \\ w_1 \\ w_2 \\ \vdots \\ w_n \end{bmatrix}$$

Then: $y = f(\tilde{\mathbf{w}}^T \tilde{\mathbf{x}})$

### 1.5 The XOR Problem

The **XOR (exclusive OR)** function exposed a critical limitation of single-layer networks.

**XOR Truth Table:**

| $x_1$ | $x_2$ | $x_1 \oplus x_2$ |
|-------|-------|------------------|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

**Why XOR is not linearly separable:**

```
x₂
 ↑
 1 |  ●     ○
   |
 0 |  ○     ●
   +-------→ x₁
     0     1

No single line can separate ● from ○!
```

The 1s and 0s are arranged diagonally. Any straight line you draw will misclassify at least one point.

**Mathematical proof:**

Assume a perceptron can compute XOR. Then there exist $w_1, w_2, b$ such that:

$$\begin{align}
w_1(0) + w_2(0) + b &< 0 \quad \text{(output 0 for input 0,0)} \\
w_1(0) + w_2(1) + b &\geq 0 \quad \text{(output 1 for input 0,1)} \\
w_1(1) + w_2(0) + b &\geq 0 \quad \text{(output 1 for input 1,0)} \\
w_1(1) + w_2(1) + b &< 0 \quad \text{(output 0 for input 1,1)}
\end{align}$$

From equations (1) and (4): $b < 0$ and $w_1 + w_2 + b < 0$

From equations (2) and (3): $w_2 + b \geq 0$ and $w_1 + b \geq 0$

Adding (2) and (3): $w_1 + w_2 + 2b \geq 0$

But from (1): $b < 0$, so $w_1 + w_2 + 2b < w_1 + w_2 + b$

This means: $w_1 + w_2 + b > w_1 + w_2 + 2b \geq 0$

But equation (4) requires $w_1 + w_2 + b < 0$. **Contradiction!**

Therefore, no single perceptron can compute XOR.

### 1.6 Minsky and Papert's Critique (1969)

In their influential book "Perceptrons," Marvin Minsky and Seymour Papert rigorously analyzed the limitations of single-layer perceptrons.

**Key findings:**
1. Single perceptrons cannot solve XOR
2. Single perceptrons cannot recognize many patterns
3. The book (mistakenly) implied these limitations extended to multi-layer networks

**The "AI Winter":**
This critique led to reduced funding and interest in neural network research for nearly 15 years. This period is often called the "AI Winter."

**What they missed:**
Minsky and Papert's analysis focused on single-layer networks. Multi-layer networks with appropriate training algorithms CAN solve XOR and many other non-linearly separable problems. However, at the time, there was no known efficient algorithm to train multi-layer networks.

### 1.7 The Solution: Multi-Layer Networks

The XOR problem can be solved by combining multiple perceptrons into layers.

**Key insight:** XOR can be expressed as a combination of linearly separable functions:

$$\text{XOR}(x_1, x_2) = (x_1 \text{ OR } x_2) \text{ AND NOT}(x_1 \text{ AND } x_2)$$

Or equivalently:
$$\text{XOR}(x_1, x_2) = (x_1 \text{ AND NOT } x_2) \text{ OR } (\text{NOT } x_1 \text{ AND } x_2)$$

**Two-layer XOR network:**

```
Input Layer    Hidden Layer    Output Layer

   x₁ ─────┬────→ [h₁] ─────┐
           ╳                 ├───→ [out] ───→ y
   x₂ ─────┴────→ [h₂] ─────┘
```

**One possible solution:**

Hidden unit 1 (computes $x_1$ AND $x_2$):
$$h_1 = H(x_1 + x_2 - 1.5)$$

Hidden unit 2 (computes $x_1$ OR $x_2$):
$$h_2 = H(x_1 + x_2 - 0.5)$$

Output unit (computes $h_2$ AND NOT $h_1$):
$$y = H(h_2 - h_1 - 0.5) = H(-h_1 + h_2 - 0.5)$$

**Verification:**

| $x_1$ | $x_2$ | $h_1$ (AND) | $h_2$ (OR) | $y$ (XOR) |
|-------|-------|-------------|------------|-----------|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 | 1 |
| 1 | 0 | 0 | 1 | 1 |
| 1 | 1 | 1 | 1 | 0 |

**Why this works:**
The hidden layer transforms the input space into a new representation where XOR becomes linearly separable. This is the fundamental power of multi-layer networks.

### 1.8 Activation Functions

The step function (Heaviside) has a critical problem: it's not differentiable. This makes it impossible to use gradient-based learning algorithms.

**Smooth activation functions:**

**Sigmoid (Logistic) function:**
$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

Properties:
- Output range: $(0, 1)$
- Continuous and differentiable
- Derivative: $\sigma'(z) = \sigma(z)(1 - \sigma(z))$
- Useful for binary classification (output interpretable as probability)

**Disadvantage:** Vanishing gradient for large $|z|$

**Hyperbolic tangent (tanh):**
$$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}} = 2\sigma(2z) - 1$$

Properties:
- Output range: $(-1, 1)$
- Zero-centered (often preferred over sigmoid)
- Derivative: $\tanh'(z) = 1 - \tanh^2(z)$

**ReLU (Rectified Linear Unit):**
$$\text{ReLU}(z) = \max(0, z)$$

Properties:
- Output range: $[0, \infty)$
- Computationally efficient
- Helps with vanishing gradient problem
- Most popular in modern deep learning

**Why differentiability matters:**
To train multi-layer networks, we need to compute how the error changes with respect to each weight. This requires taking derivatives through the entire network (backpropagation). Non-differentiable activation functions break this chain.

### 1.9 The Multi-Layer Perceptron (1986)

The breakthrough came with the **backpropagation algorithm**, popularized by Rumelhart, Hinton, and Williams in 1986.

**Network architecture:**

A multi-layer perceptron (MLP) consists of:
- **Input layer**: Receives the features
- **Hidden layer(s)**: Perform intermediate computations
- **Output layer**: Produces the final prediction

**Forward propagation:**

For a 2-layer network (one hidden layer):

$$\begin{align}
\mathbf{z}^{(1)} &= \mathbf{W}^{(1)} \mathbf{x} + \mathbf{b}^{(1)} \\
\mathbf{a}^{(1)} &= g(\mathbf{z}^{(1)}) \\
\mathbf{z}^{(2)} &= \mathbf{W}^{(2)} \mathbf{a}^{(1)} + \mathbf{b}^{(2)} \\
\hat{y} &= g(\mathbf{z}^{(2)})
\end{align}$$

where:
- $\mathbf{W}^{(l)}$ is the weight matrix for layer $l$
- $\mathbf{b}^{(l)}$ is the bias vector for layer $l$
- $g$ is the activation function
- $\mathbf{a}^{(l)}$ is the activation (output) of layer $l$

**The Loss Function:**

For regression (MSE):
$$J(\theta) = \frac{1}{2m}\sum_{i=1}^{m}(y^{(i)} - \hat{y}^{(i)})^2$$

For binary classification (Binary Cross-Entropy):
$$J(\theta) = -\frac{1}{m}\sum_{i=1}^{m}\left[y^{(i)}\log(\hat{y}^{(i)}) + (1-y^{(i)})\log(1-\hat{y}^{(i)})\right]$$

**Training via Gradient Descent:**

Update rule:
$$\theta \leftarrow \theta - \alpha \nabla_\theta J(\theta)$$

The challenge: computing $\nabla_\theta J$ for weights in hidden layers.

**Backpropagation** solves this by applying the chain rule systematically from output to input layers, propagating error signals backward through the network.

---

## Part 2: Exercises

### Exercise 1: Implement the McCulloch-Pitts Neuron

**File:** `src/mcculloch_pitts.py`

Implement the `McCullochPittsNeuron` class that models the original 1943 artificial neuron.

**Requirements:**

```python
import numpy as np

class McCullochPittsNeuron:
    def __init__(self, n_inputs, threshold):
        """
        Initialize a McCulloch-Pitts neuron.

        Parameters:
        -----------
        n_inputs : int
            Number of input connections
        threshold : float
            Firing threshold (theta)
        """
        pass

    def heaviside(self, z):
        """
        Heaviside step function.

        Parameters:
        -----------
        z : float or array-like
            Input value(s)

        Returns:
        --------
        int or array-like
            1 if z >= 0, else 0
        """
        pass

    def forward(self, x):
        """
        Compute the neuron output.

        Parameters:
        -----------
        x : array-like, shape (n_inputs,) or (n_samples, n_inputs)
            Binary input(s)

        Returns:
        --------
        int or array-like
            Neuron output (0 or 1)

        Note: All weights are equal to 1 in the M-P model.
        Formula: y = H(sum(x_i) - threshold)
        """
        pass

    def truth_table(self):
        """
        Generate the complete truth table for 2-input neuron.

        Returns:
        --------
        dict
            Dictionary with 'inputs' and 'outputs' keys
        """
        pass
```

**Implementation tips:**

1. In `heaviside()`:
   - Use `np.where(z >= 0, 1, 0)` for vectorized operation
   - Handle both scalar and array inputs

2. In `forward()`:
   - Sum all inputs: `np.sum(x, axis=-1)`
   - Apply threshold: `sum - threshold`
   - Apply Heaviside function

3. In `truth_table()`:
   - Generate all combinations: `itertools.product([0, 1], repeat=n_inputs)`
   - Compute output for each combination

**Testing:** Run `pytest tests/test_mcculloch_pitts.py -v`

**Deliverable tasks:**

After implementing, create `notebooks/ex1_mp_neuron.ipynb` demonstrating:

1. Create AND neuron (threshold=2) and verify truth table
2. Create OR neuron (threshold=1) and verify truth table
3. Attempt XOR with different thresholds—show it's impossible
4. Visualize the decision boundaries for AND and OR in 2D
5. Explain why XOR cannot be achieved (geometric argument)

---

### Exercise 2: Implement the Perceptron

**File:** `src/perceptron.py`

Implement a trainable perceptron with the classic learning algorithm.

**Requirements:**

```python
import numpy as np

class Perceptron:
    def __init__(self, n_inputs, learning_rate=0.1, random_state=None):
        """
        Initialize a Perceptron.

        Parameters:
        -----------
        n_inputs : int
            Number of input features
        learning_rate : float
            Learning rate (eta) for weight updates
        random_state : int or None
            Random seed for reproducibility
        """
        pass

    def _initialize_weights(self):
        """Initialize weights and bias to small random values."""
        pass

    def activation(self, z):
        """
        Step activation function.

        Returns:
        --------
        int: 1 if z >= 0, else 0 (or -1 for bipolar version)
        """
        pass

    def forward(self, X):
        """
        Compute perceptron output.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_inputs)
            Input features

        Returns:
        --------
        array-like, shape (n_samples,)
            Predictions (0 or 1)
        """
        pass

    def fit(self, X, y, n_epochs=100):
        """
        Train the perceptron using the perceptron learning algorithm.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_inputs)
            Training features
        y : array-like, shape (n_samples,)
            Target values (0 or 1)
        n_epochs : int
            Maximum number of training epochs

        Returns:
        --------
        self : Perceptron
            Fitted perceptron

        Note: Store training history in self.errors_ (errors per epoch)
        """
        pass

    def predict(self, X):
        """
        Make predictions on new data.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_inputs)
            Input features

        Returns:
        --------
        array-like, shape (n_samples,)
            Predicted class labels
        """
        pass

    def score(self, X, y):
        """
        Compute classification accuracy.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_inputs)
            Input features
        y : array-like, shape (n_samples,)
            True labels

        Returns:
        --------
        float
            Accuracy score (0 to 1)
        """
        pass
```

**Implementation tips:**

1. In `fit()`:
   - For each epoch, iterate through all samples
   - For each sample:
     - Compute prediction: $\hat{y} = \text{activation}(\mathbf{w}^T \mathbf{x} + b)$
     - Compute error: $e = y - \hat{y}$
     - Update weights: $\mathbf{w} \leftarrow \mathbf{w} + \eta \cdot e \cdot \mathbf{x}$
     - Update bias: $b \leftarrow b + \eta \cdot e$
   - Track number of errors per epoch
   - Stop early if no errors in an epoch

2. Use vectorized operations where possible for efficiency

**Testing:** Run `pytest tests/test_perceptron.py -v`

---

### Exercise 3: Visualize Decision Boundaries

**File:** Create `notebooks/ex3_decision_boundaries.ipynb`

Visualize how the perceptron learns decision boundaries for different problems.

**Tasks:**

1. Generate linearly separable 2D data:
```python
from sklearn.datasets import make_classification

X, y = make_classification(
    n_samples=100,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_clusters_per_class=1,
    random_state=42
)
```

2. Train perceptron and visualize:
   - Plot data points (colored by class)
   - Plot decision boundary: $w_1 x_1 + w_2 x_2 + b = 0$
   - Show how boundary evolves during training (animation or multiple snapshots)

3. Repeat for AND, OR, and XOR problems:
   - Use noisy versions of logical operators
   - Add Gaussian noise: `X_noisy = X + np.random.randn(*X.shape) * 0.1`
   - Show convergence for AND/OR, failure for XOR

4. Create decision boundary evolution plot:
   - Subplot for each epoch (1, 5, 10, 20, final)
   - Show how the line moves to separate classes

**Visualization requirements:**
- Use `matplotlib.pyplot.contourf` for decision regions
- Different colors for class 0 vs class 1
- Mark misclassified points differently
- Include convergence plot (errors vs epochs)

**Questions to answer:**
- How many epochs does it take to converge for AND? For OR?
- What happens when you try XOR? Describe the perceptron's behavior.
- How does the learning rate affect convergence speed?
- What happens with non-linearly-separable data?

---

### Exercise 4: Solve XOR with a Two-Layer Network

**File:** `src/two_layer_xor.py`

Implement a two-layer network that solves XOR using manual weight assignment.

**Requirements:**

```python
import numpy as np

class TwoLayerXOR:
    def __init__(self):
        """
        Initialize a 2-layer network for XOR.

        Architecture:
        - Input: 2 neurons (x1, x2)
        - Hidden: 2 neurons (h1, h2)
        - Output: 1 neuron (y)

        You must set the weights manually to solve XOR.
        """
        # Hidden layer weights: shape (2, 2) - [input_dim, hidden_dim]
        self.W1 = None  # TODO: Set appropriate weights
        self.b1 = None  # TODO: Set appropriate biases

        # Output layer weights: shape (2, 1) - [hidden_dim, output_dim]
        self.W2 = None  # TODO: Set appropriate weights
        self.b2 = None  # TODO: Set appropriate bias

    def heaviside(self, z):
        """Step activation function."""
        return np.where(z >= 0, 1, 0)

    def forward(self, X):
        """
        Forward pass through the network.

        Parameters:
        -----------
        X : array-like, shape (n_samples, 2)
            Input features

        Returns:
        --------
        y : array-like, shape (n_samples,)
            Network output
        h : array-like, shape (n_samples, 2)
            Hidden layer activations (for analysis)
        """
        pass

    def predict(self, X):
        """Make predictions (wrapper around forward)."""
        y, _ = self.forward(X)
        return y

    def verify_xor(self):
        """
        Verify the network correctly computes XOR.

        Returns:
        --------
        bool
            True if all XOR outputs are correct
        """
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        y_true = np.array([0, 1, 1, 0])
        y_pred = self.predict(X)
        return np.array_equal(y_pred, y_true)
```

**Implementation tips:**

1. Remember the decomposition:
   - $h_1$ should compute something like AND
   - $h_2$ should compute something like OR
   - Output should combine them to get XOR

2. One possible solution:
   ```
   h1 = H(x1 + x2 - 1.5)      # AND
   h2 = H(x1 + x2 - 0.5)      # OR
   y  = H(-h1 + h2 - 0.5)     # OR AND NOT(AND) = XOR
   ```

3. The weights encode these relationships:
   ```python
   self.W1 = np.array([[1, 1], [1, 1]])
   self.b1 = np.array([-1.5, -0.5])
   self.W2 = np.array([[-1], [1]])
   self.b2 = np.array([-0.5])
   ```

**Testing:** Run `pytest tests/test_two_layer_xor.py -v`

**Deliverable tasks:**

Create `notebooks/ex4_xor_network.ipynb` demonstrating:

1. Implement and verify your XOR network
2. Visualize the hidden layer representations:
   - Plot the 4 input points in hidden space (h1, h2)
   - Show that XOR becomes linearly separable in this space!
3. Visualize the decision boundaries:
   - Input space with regions colored by output
   - Show the non-linear boundary
4. Try alternative weight configurations—are there multiple solutions?
5. What is the minimum number of hidden neurons needed for XOR?

---

### Exercise 5: Activation Functions Exploration

**File:** Create `notebooks/ex5_activation_functions.ipynb`

Explore different activation functions and their properties.

**Tasks:**

1. Implement activation functions:
```python
def heaviside(z):
    return np.where(z >= 0, 1, 0)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def tanh(z):
    return np.tanh(z)

def relu(z):
    return np.maximum(0, z)
```

2. Implement their derivatives:
```python
def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)

def tanh_derivative(z):
    return 1 - np.tanh(z)**2

def relu_derivative(z):
    return np.where(z > 0, 1, 0)
```

3. Create visualization:
   - 2x2 subplot grid
   - Each subplot: activation function AND its derivative
   - Range: z ∈ [-5, 5]
   - Clear labels and legends

4. Analysis questions:
   - Why can't we use Heaviside for gradient descent?
   - Where does sigmoid derivative have maximum value?
   - What is the "vanishing gradient" problem? Show it graphically.
   - Why is ReLU popular in deep networks?

5. Compare saturation behavior:
   - For inputs z = -10, -1, 0, 1, 10
   - Show how gradients differ across activation functions
   - Create a table comparing gradient magnitudes

---

### Exercise 6: Multi-Layer Perceptron from Scratch

**File:** `src/mlp_simple.py`

Implement a simple MLP with one hidden layer using sigmoid activation and gradient descent.

**Requirements:**

```python
import numpy as np

class SimpleMLP:
    def __init__(self, n_input, n_hidden, n_output, learning_rate=0.1, random_state=None):
        """
        Initialize a simple MLP with one hidden layer.

        Parameters:
        -----------
        n_input : int
            Number of input features
        n_hidden : int
            Number of hidden neurons
        n_output : int
            Number of output neurons
        learning_rate : float
            Learning rate for gradient descent
        random_state : int or None
            Random seed for reproducibility
        """
        pass

    def sigmoid(self, z):
        """Sigmoid activation function."""
        pass

    def sigmoid_derivative(self, a):
        """
        Derivative of sigmoid.
        Note: Input is the activation a = sigmoid(z), not z.
        Formula: a * (1 - a)
        """
        pass

    def forward(self, X):
        """
        Forward pass.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_input)
            Input data

        Returns:
        --------
        output : array-like, shape (n_samples, n_output)
            Network predictions

        Note: Store intermediate values (z1, a1, z2, a2) for backprop.
        """
        pass

    def backward(self, X, y):
        """
        Backward pass (compute gradients).

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_input)
            Input data
        y : array-like, shape (n_samples, n_output)
            Target values

        Returns:
        --------
        gradients : dict
            Dictionary with 'dW1', 'db1', 'dW2', 'db2'
        """
        pass

    def fit(self, X, y, n_epochs=1000, verbose=True):
        """
        Train the network.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_input)
            Training data
        y : array-like, shape (n_samples, n_output)
            Target values
        n_epochs : int
            Number of training epochs
        verbose : bool
            Print loss every 100 epochs

        Returns:
        --------
        self : SimpleMLP
            Fitted MLP

        Note: Store loss history in self.loss_history_
        """
        pass

    def predict(self, X):
        """Make predictions (threshold at 0.5 for binary classification)."""
        pass

    def compute_loss(self, y_true, y_pred):
        """
        Compute binary cross-entropy loss.

        Formula: -1/m * sum(y*log(y_pred) + (1-y)*log(1-y_pred))

        Note: Add small epsilon (1e-15) to prevent log(0).
        """
        pass
```

**Implementation tips:**

1. Weight initialization:
   - Use Xavier initialization: `np.random.randn(n_in, n_out) * np.sqrt(1/n_in)`
   - Initialize biases to zeros

2. Forward pass:
   ```python
   self.z1 = X @ self.W1 + self.b1
   self.a1 = self.sigmoid(self.z1)
   self.z2 = self.a1 @ self.W2 + self.b2
   self.a2 = self.sigmoid(self.z2)
   ```

3. Backward pass (key formulas):
   ```python
   m = X.shape[0]
   delta2 = self.a2 - y  # Output layer error
   dW2 = (1/m) * self.a1.T @ delta2
   db2 = (1/m) * np.sum(delta2, axis=0)

   delta1 = (delta2 @ self.W2.T) * self.sigmoid_derivative(self.a1)
   dW1 = (1/m) * X.T @ delta1
   db1 = (1/m) * np.sum(delta1, axis=0)
   ```

4. Update weights:
   ```python
   self.W2 -= self.learning_rate * dW2
   self.b2 -= self.learning_rate * db2
   self.W1 -= self.learning_rate * dW1
   self.b1 -= self.learning_rate * db1
   ```

**Testing:** Run `pytest tests/test_mlp_simple.py -v`

**Deliverable tasks:**

Create `notebooks/ex6_mlp_training.ipynb` demonstrating:

1. Train MLP on XOR problem
2. Plot loss curve over epochs
3. Show decision boundary at different training stages
4. Compare different:
   - Learning rates (0.01, 0.1, 1.0)
   - Hidden layer sizes (2, 4, 8, 16)
5. Test on a more complex dataset (e.g., circles or moons from sklearn)

---

## Part 3: Final Challenge

### Challenge: Universal Function Approximation (Bonus)

**File:** Create `notebooks/challenge_approximation.ipynb`

Demonstrate that neural networks are universal function approximators.

**Tasks:**

1. Create a target function:
```python
def target_function(x):
    return np.sin(2 * np.pi * x) * np.exp(-x)
```

2. Generate training data:
```python
X = np.linspace(0, 2, 100).reshape(-1, 1)
y = target_function(X)
```

3. Train MLPs with different hidden layer sizes:
   - 2 hidden neurons
   - 5 hidden neurons
   - 20 hidden neurons
   - 50 hidden neurons

4. Visualize approximation quality:
   - Plot target function vs network output
   - Show how more neurons = better approximation
   - Plot loss vs hidden layer size

5. Discussion questions:
   - What is the Universal Approximation Theorem?
   - Why do we need non-linear activation functions?
   - What are the trade-offs of using more hidden neurons?
   - How does this relate to overfitting?

---

## Part 4: Submission

### What to Submit

1. **Completed source files:**
   - `src/mcculloch_pitts.py`
   - `src/perceptron.py`
   - `src/two_layer_xor.py`
   - `src/mlp_simple.py`

2. **Jupyter notebooks (6):**
   - `notebooks/ex1_mp_neuron.ipynb`
   - `notebooks/ex3_decision_boundaries.ipynb`
   - `notebooks/ex4_xor_network.ipynb`
   - `notebooks/ex5_activation_functions.ipynb`
   - `notebooks/ex6_mlp_training.ipynb`
   - `notebooks/challenge_approximation.ipynb` (bonus)

3. **Test results:**
   - Screenshot or text file showing `pytest` output for all test files

### Grading Rubric

| Exercise | Key Criteria |
|----------|--------------|
| Ex 1: M-P Neuron | Correct implementation, truth tables, visualization |
| Ex 2: Perceptron | Learning algorithm, convergence, accuracy |
| Ex 3: Decision Boundaries | Visualizations, analysis |
| Ex 4: XOR Network | Working solution, hidden space visualization |
| Ex 5: Activation Functions | Correct derivatives, analysis |
| Ex 6: MLP | Backpropagation, training, experiments |
| Bonus Challenge | Function approximation demonstration |

### Tips for Success

1. **Start with the M-P neuron**: It's the simplest and builds intuition
2. **Draw the decision boundaries**: Visualizing helps understand why XOR fails
3. **Test incrementally**: Run pytest after each function implementation
4. **Compare with theory**: Verify your outputs match truth tables
5. **Experiment**: Try different parameters to understand their effects

### Getting Help

- Review the theory section for mathematical details
- Check test files for expected behavior
- Use simple examples first (AND before XOR)
- Visualize intermediate results to debug

---

## Appendix: Quick Reference

### NumPy Patterns

```python
# Matrix multiplication
z = X @ W + b

# Element-wise operations
a = 1 / (1 + np.exp(-z))  # Sigmoid

# Broadcasting
bias = np.array([1, 2, 3])  # Shape (3,)
X = np.random.randn(10, 3)  # Shape (10, 3)
result = X + bias  # Shape (10, 3) - bias broadcasts

# Boolean indexing
correct = y_pred == y_true
accuracy = np.mean(correct)

# Generating truth table inputs
from itertools import product
inputs = list(product([0, 1], repeat=2))
# [(0, 0), (0, 1), (1, 0), (1, 1)]
```

### Visualization Patterns

```python
import matplotlib.pyplot as plt
import numpy as np

# Decision boundary visualization
def plot_decision_boundary(model, X, y):
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 100),
        np.linspace(y_min, y_max, 100)
    )

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
    plt.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='black')
    plt.xlabel('$x_1$')
    plt.ylabel('$x_2$')
```

### Test Data Patterns

```python
# XOR data
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_xor = np.array([0, 1, 1, 0])

# AND data
y_and = np.array([0, 0, 0, 1])

# OR data
y_or = np.array([0, 1, 1, 1])

# Noisy logical operators
def make_noisy_logical(X, y, n_samples=100, noise=0.1):
    """Generate noisy samples around logical operator points."""
    X_noisy = np.tile(X, (n_samples // 4, 1)) + np.random.randn(n_samples, 2) * noise
    y_noisy = np.tile(y, n_samples // 4)
    return X_noisy, y_noisy

# Sklearn datasets for testing
from sklearn.datasets import make_circles, make_moons

X_circles, y_circles = make_circles(n_samples=200, noise=0.1, factor=0.5)
X_moons, y_moons = make_moons(n_samples=200, noise=0.1)
```

### Key Formulas Summary

**McCulloch-Pitts Neuron:**
$$y = H\left(\sum_{i=1}^{n} x_i - \theta\right)$$

**Perceptron:**
$$y = f(\mathbf{w}^T \mathbf{x} + b)$$

**Weight update:**
$$\mathbf{w} \leftarrow \mathbf{w} + \eta (y - \hat{y}) \mathbf{x}$$

**Sigmoid:**
$$\sigma(z) = \frac{1}{1 + e^{-z}}, \quad \sigma'(z) = \sigma(z)(1 - \sigma(z))$$

**Binary Cross-Entropy:**
$$J = -\frac{1}{m}\sum_{i=1}^{m}\left[y^{(i)}\log(\hat{y}^{(i)}) + (1-y^{(i)})\log(1-\hat{y}^{(i)})\right]$$

**Gradient Descent:**
$$\theta \leftarrow \theta - \alpha \nabla_\theta J(\theta)$$
