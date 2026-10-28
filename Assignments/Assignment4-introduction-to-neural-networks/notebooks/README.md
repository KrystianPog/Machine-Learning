# Notebooks Directory

This directory contains Jupyter notebooks for completing the lab exercises.

## Required Notebooks

Students must create and complete the following notebooks:

### ✅ Exercise 1: `ex1_mp_neuron.ipynb` (Created)
- Demonstrate McCulloch-Pitts neuron
- AND/OR gates
- XOR impossibility
- Decision boundary visualization

### ⚠️ Exercise 3: `ex3_decision_boundaries.ipynb` (TODO)
**Tasks:**
- Generate linearly separable 2D data using `sklearn.datasets.make_classification`
- Train perceptron and visualize decision boundaries
- Show AND, OR, and XOR comparisons
- Create decision boundary evolution plots
- Answer analysis questions about convergence and learning rate effects

**Reference:** PROBLEM_DESCRIPTION.md lines 622-667

### ⚠️ Exercise 4: `ex4_xor_network.ipynb` (TODO)
**Tasks:**
- Implement and verify XOR network from `src/two_layer_xor.py`
- Visualize hidden layer representations (h1, h2 space)
- Show that XOR becomes linearly separable in hidden space
- Visualize decision boundaries in input space
- Try alternative weight configurations
- Determine minimum hidden neurons needed

**Reference:** PROBLEM_DESCRIPTION.md lines 769-780

### ⚠️ Exercise 5: `ex5_activation_functions.ipynb` (TODO)
**Tasks:**
- Implement activation functions: heaviside, sigmoid, tanh, relu
- Implement their derivatives
- Create 2x2 subplot grid visualization
- Answer analysis questions:
  - Why can't we use Heaviside for gradient descent?
  - Where does sigmoid derivative have maximum value?
  - What is the "vanishing gradient" problem?
  - Why is ReLU popular in deep networks?
- Compare saturation behavior across functions

**Reference:** PROBLEM_DESCRIPTION.md lines 786-835

### ⚠️ Exercise 6: `ex6_mlp_training.ipynb` (TODO)
**Tasks:**
- Train MLP on XOR problem
- Plot loss curve over epochs
- Show decision boundaries at different training stages
- Compare different learning rates (0.01, 0.1, 1.0)
- Compare different hidden layer sizes (2, 4, 8, 16)
- Test on complex datasets (circles or moons from sklearn)

**Reference:** PROBLEM_DESCRIPTION.md lines 992-1003

### ⚠️ Bonus: `challenge_approximation.ipynb` (TODO - Bonus)
**Tasks:**
- Create target function: `sin(2πx) * exp(-x)`
- Generate training data
- Train MLPs with different hidden layer sizes (2, 5, 20, 50)
- Visualize approximation quality
- Plot loss vs hidden layer size
- Discussion questions:
  - What is the Universal Approximation Theorem?
  - Why do we need non-linear activation functions?
  - Trade-offs of using more hidden neurons?
  - How does this relate to overfitting?

**Reference:** PROBLEM_DESCRIPTION.md lines 1009-1044

## Instructions

1. Create each notebook following the template structure
2. Import necessary libraries at the top
3. Complete all TODO sections
4. Include clear markdown explanations
5. Visualize results with appropriate plots
6. Answer all analysis questions
7. Run all cells before submission

## Tips

- Use `%matplotlib inline` for inline plotting
- Set `plt.style.use('default')` for consistent styling
- Add clear section headers and explanations
- Include docstrings for helper functions
- Comment your code for clarity