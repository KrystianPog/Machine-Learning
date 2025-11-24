# Model Selection, Regularization, and Hyperparameter Tuning: Theory

## Table of Contents

1. [Introduction](#1-introduction)
2. [The Bias-Variance Tradeoff](#2-the-bias-variance-tradeoff)
3. [Cross-Validation](#3-cross-validation)
4. [Regularization](#4-regularization)
5. [Hyperparameter Tuning Methods](#5-hyperparameter-tuning-methods)
6. [Evaluation Metrics](#6-evaluation-metrics)
7. [Learning Curves](#7-learning-curves)
8. [Model Selection Strategies](#8-model-selection-strategies)
9. [Practical Considerations](#9-practical-considerations)

---

## 1. Introduction

Model selection is one of the most critical aspects of machine learning. Given a dataset and a learning task, we face several interconnected questions:

- How complex should our model be?
- Which features should we include?
- What hyperparameters should we use?
- How do we estimate performance on unseen data?

This document provides a comprehensive theoretical foundation for answering these questions through three key techniques:

1. **Cross-validation**: Reliable performance estimation
2. **Regularization**: Controlling model complexity
3. **Hyperparameter tuning**: Systematic parameter optimization

### 1.1 The Model Selection Problem

Consider fitting a polynomial to data:

$$y = \theta_0 + \theta_1 x + \theta_2 x^2 + \cdots + \theta_d x^d + \epsilon$$

- **Low degree (d=1)**: Simple, interpretable, but may be too rigid
- **High degree (d=15)**: Flexible, but may fit noise
- **Optimal degree (d=3-5)**: Balances fit and generalization

The fundamental challenge: **training error** always decreases with complexity, but **test error** follows a U-shaped curve.

### 1.2 Generalization vs. Memorization

**Generalization**: Learning patterns that transfer to new data
**Memorization**: Learning noise specific to training data

Our goal is to build models that generalize well, not models that simply memorize training examples.

---

## 2. The Bias-Variance Tradeoff

### 2.1 Mathematical Framework

Consider a true relationship $y = f(x) + \epsilon$ where $\epsilon \sim \mathcal{N}(0, \sigma^2)$.

Given a training set $\mathcal{D}$, we learn $\hat{f}$ and make predictions $\hat{y} = \hat{f}(x)$.

The **expected prediction error** at a point $x$ decomposes as:

$$\mathbb{E}_{\mathcal{D}}[(y - \hat{f}(x))^2] = \underbrace{\text{Bias}^2[\hat{f}(x)]}_{\text{underfitting}} + \underbrace{\text{Var}[\hat{f}(x)]}_{\text{overfitting}} + \underbrace{\sigma^2}_{\text{irreducible}}$$

where:

$$\text{Bias}[\hat{f}(x)] = \mathbb{E}_{\mathcal{D}}[\hat{f}(x)] - f(x)$$

$$\text{Var}[\hat{f}(x)] = \mathbb{E}_{\mathcal{D}}[(\hat{f}(x) - \mathbb{E}_{\mathcal{D}}[\hat{f}(x)])^2]$$

### 2.2 Interpretation

**Bias** (systematic error):
- Measures average deviation from true function
- High bias → model is too simple (underfitting)
- Caused by incorrect assumptions about data structure
- Example: Using linear model for nonlinear relationship

**Variance** (sensitivity to training data):
- Measures how much predictions vary across training sets
- High variance → model is too complex (overfitting)
- Caused by fitting noise instead of signal
- Example: High-degree polynomial on small dataset

**Irreducible error**:
- Inherent noise in the data-generating process
- No model can reduce this component
- Sets fundamental limit on predictive accuracy

### 2.3 The Tradeoff

**Key insight**: Reducing bias typically increases variance, and vice versa.

```
Model Complexity →  Simple                    Complex
Bias            →  High  ────────→────────→  Low
Variance        →  Low   ────────→────────→  High
Total Error     →  High  →  Optimal  ←      High
                          ╱        ╲
                     Bias² + Variance
```

### 2.4 Examples Across Model Families

**Linear Regression (degree 1)**:
- Bias: High (can't capture nonlinearity)
- Variance: Low (stable across datasets)
- Best for: Approximately linear relationships

**Polynomial Regression (degree 5)**:
- Bias: Medium (captures moderate nonlinearity)
- Variance: Medium (some sensitivity to data)
- Best for: Smooth nonlinear relationships

**Polynomial Regression (degree 15)**:
- Bias: Low (very flexible)
- Variance: High (fits noise)
- Best for: Nothing (unless regularized)

**Regularized Polynomial (degree 15, α=10)**:
- Bias: Medium (flexibility constrained)
- Variance: Medium (regularization stabilizes)
- Best for: Complex relationships with noise

### 2.5 Practical Implications

1. **Don't judge models by training error alone**
   - Perfect training fit often means overfitting
   - Always evaluate on held-out data

2. **Match complexity to data availability**
   - More data allows more complex models
   - Small datasets require simpler models

3. **Use regularization to control variance**
   - Allows complex model structures
   - Penalty term prevents overfitting

4. **Monitor both training and validation performance**
   - Large gap indicates high variance
   - Both poor indicates high bias

---

## 3. Cross-Validation

### 3.1 Motivation

**Problem**: We need to estimate how well a model will perform on unseen data.

**Naive approach**: Single train-test split
- Wastes data (test set not used for training)
- Performance estimate has high variance
- Sensitive to particular split

**Solution**: Cross-validation uses all data for both training and evaluation through multiple splits.

### 3.2 K-Fold Cross-Validation

#### Algorithm

1. Divide data into K equal-sized folds
2. For k = 1 to K:
   - Use fold k as validation set
   - Use remaining K-1 folds as training set
   - Train model and evaluate on validation set
   - Record performance metric
3. Return average of K performance scores

#### Mathematical Formulation

The K-fold CV estimate of generalization error is:

$$\text{CV}_{(K)} = \frac{1}{K} \sum_{k=1}^{K} L(\mathcal{D}_k^{\text{val}}, \hat{f}^{-k})$$

where:
- $\mathcal{D}_k^{\text{val}}$ is the k-th validation fold
- $\hat{f}^{-k}$ is trained on all data except fold k
- $L$ is the loss function (e.g., MSE, MAE)

#### Choosing K

**K = 5** (most common):
- Good balance of bias and variance
- Computationally efficient
- Each fold has 20% of data

**K = 10**:
- Lower bias than K=5
- Higher computational cost
- Standard in many papers

**K = n (Leave-One-Out Cross-Validation, LOOCV)**:
- Minimum bias (trains on n-1 samples)
- Maximum variance (scores are highly correlated)
- Very expensive (n model fits)
- Closed-form solution exists for some models

#### Bias-Variance of CV Estimator

The CV estimator itself has bias and variance:

$$\mathbb{E}[\text{CV}_{(K)}] - \text{True Error} = \text{Bias of CV estimate}$$

**Bias**:
- Training on (K-1)/K of data underestimates performance
- Smaller K → more bias (less training data per fold)
- LOOCV has minimal bias

**Variance**:
- Different folds give different scores
- Larger K → more variance (more correlated training sets)
- K=5 often optimal tradeoff

### 3.3 Stratified K-Fold

For classification or regression with imbalanced targets:

- Ensure each fold has similar target distribution
- Maintain class proportions in each fold
- Reduces variance of CV estimate

### 3.4 Repeated K-Fold

Perform K-fold CV multiple times with different random splits:

$$\text{CV}_{\text{repeated}} = \frac{1}{R \times K} \sum_{r=1}^{R} \sum_{k=1}^{K} L(\mathcal{D}_{r,k}^{\text{val}}, \hat{f}_{r}^{-k})$$

**Advantages**:
- More robust estimate (lower variance)
- Confidence intervals possible

**Disadvantages**:
- R × K model fits required
- Expensive for large K or R

### 3.5 Cross-Validation for Model Selection

**Proper procedure** for comparing models:

```
For each model M in {M₁, M₂, ..., Mₘ}:
    Perform K-fold CV on M
    Record CV_score(M)
Select M* = argmax CV_score(M)
Retrain M* on all training data
Evaluate M* on held-out test set
```

**Critical**: The test set should never be used during model selection.

### 3.6 Nested Cross-Validation

When tuning hyperparameters, use nested CV to avoid overfitting:

**Outer loop** (performance estimation):
- K-fold CV for unbiased performance estimate

**Inner loop** (hyperparameter tuning):
- Another K-fold CV on training portion
- Select best hyperparameters

```
For each outer fold k:
    For each parameter setting λ:
        Perform inner CV on training folds
        Record score(λ)
    Select λ* with best inner CV score
    Train model with λ* on all training folds
    Evaluate on validation fold k
Return average of outer validation scores
```

This ensures hyperparameter selection doesn't leak information from validation sets.

### 3.7 Time Series Cross-Validation

For temporal data, use time-aware splits:

**Forward chaining**:
```
Fold 1: Train [1:n₁] → Test [n₁:n₂]
Fold 2: Train [1:n₂] → Test [n₂:n₃]
Fold 3: Train [1:n₃] → Test [n₃:n₄]
...
```

**Key principle**: Never train on future data to predict past.

---

## 4. Regularization

### 4.1 Motivation

**Problem**: Complex models overfit by fitting noise in training data.

**Solution**: Add penalty term that prefers simpler models.

**General form**:

$$\min_{\boldsymbol{\theta}} \left\{ \underbrace{L(\boldsymbol{\theta})}_{\text{fit}} + \underbrace{\lambda R(\boldsymbol{\theta})}_{\text{complexity penalty}} \right\}$$

where:
- $L(\boldsymbol{\theta})$ measures fit to data
- $R(\boldsymbol{\theta})$ measures model complexity
- $\lambda \geq 0$ controls tradeoff

### 4.2 Ridge Regression (L2 Regularization)

#### Formulation

$$\min_{\boldsymbol{\theta}} \left\{ \frac{1}{2n} \sum_{i=1}^{n} (y_i - \boldsymbol{\theta}^T \mathbf{x}_i)^2 + \alpha \|\boldsymbol{\theta}\|_2^2 \right\}$$

where $\|\boldsymbol{\theta}\|_2^2 = \sum_{j=1}^{d} \theta_j^2$ is the squared L2 norm.

#### Closed-Form Solution

$$\boldsymbol{\theta}_{\text{ridge}} = (\mathbf{X}^T\mathbf{X} + \alpha \mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$$

**Key insight**: Adding $\alpha \mathbf{I}$ ensures matrix is invertible even when $\mathbf{X}^T\mathbf{X}$ is singular.

#### Properties

1. **Shrinkage**: Coefficients shrink toward zero
2. **No sparsity**: Never sets coefficients exactly to zero
3. **Handles multicollinearity**: Stabilizes when features are correlated
4. **Bias increase**: Introduces bias to reduce variance

#### Geometric Interpretation

Ridge finds coefficients in constraint region $\|\boldsymbol{\theta}\|_2 \leq t$:

```
       ╱───╲
      ╱  ○  ╲     ○ Minimum of L(θ)
     │   │\  │    ◉ Ridge solution
      ╲  │ ◉ ╱
       ╲─│─╱      Circle: L2 constraint
```

The circular constraint means solution rarely exactly zero.

#### Effect of α

- **α = 0**: Standard linear regression (no regularization)
- **α → ∞**: All coefficients → 0
- **Optimal α**: Balances fit and simplicity

```
Coefficient value
  │    α=0
  │     ╱──────
  │    ╱
  │   ╱
  │  ╱        α=1
  │ ╱     ╱────────
  │╱     ╱
  │     ╱     α=10
──┼────╱───────────
  │   ╱
  │  ╱____________  α→∞
  └──────────────→ Feature index
```

### 4.3 Lasso Regression (L1 Regularization)

#### Formulation

$$\min_{\boldsymbol{\theta}} \left\{ \frac{1}{2n} \sum_{i=1}^{n} (y_i - \boldsymbol{\theta}^T \mathbf{x}_i)^2 + \alpha \|\boldsymbol{\theta}\|_1 \right\}$$

where $\|\boldsymbol{\theta}\|_1 = \sum_{j=1}^{d} |\theta_j|$ is the L1 norm.

#### Properties

1. **Sparsity**: Sets many coefficients exactly to zero
2. **Feature selection**: Automatically selects relevant features
3. **Convex**: Global optimum guaranteed
4. **No closed form**: Requires iterative algorithms (coordinate descent, proximal gradient)

#### Geometric Interpretation

Lasso finds coefficients in constraint region $\|\boldsymbol{\theta}\|_1 \leq t$:

```
        ╱\
       ╱  \
      ╱ ○  \     ○ Minimum of L(θ)
     │  │◉  │    ◉ Lasso solution
      \ │  /
       \│ /      Diamond: L1 constraint
        \/
```

The diamond corners align with axes, encouraging sparse solutions.

#### Effect of α

```
Feature included?
│ ████████████     Feature 1 (important)
│ ████████        Feature 2
│ ████           Feature 3
│ ██            Feature 4
│              Feature 5 (unimportant)
└────────────→ α increasing
  0.01  0.1  1
```

As α increases, features drop out one by one.

### 4.4 Elastic Net

#### Formulation

Combines L1 and L2 penalties:

$$\min_{\boldsymbol{\theta}} \left\{ \frac{1}{2n} \sum_{i=1}^{n} (y_i - \boldsymbol{\theta}^T \mathbf{x}_i)^2 + \alpha \rho \|\boldsymbol{\theta}\|_1 + \frac{\alpha(1-\rho)}{2} \|\boldsymbol{\theta}\|_2^2 \right\}$$

where:
- $\alpha$ controls overall regularization strength
- $\rho \in [0, 1]$ controls L1/L2 mix

#### Special Cases

- $\rho = 1$: Pure Lasso
- $\rho = 0$: Pure Ridge
- $\rho = 0.5$: Equal L1 and L2 penalties

#### Properties

1. **Grouped selection**: Tends to select/deselect correlated features together
2. **Stability**: More stable than Lasso when features are correlated
3. **Sparsity**: Can still produce sparse solutions
4. **Ridge-like behavior**: Doesn't arbitrarily select one feature from correlated group

#### When to Use Each

| Method | Use When |
|--------|----------|
| **Ridge** | All features relevant, multicollinearity present |
| **Lasso** | Many irrelevant features, want interpretability |
| **Elastic Net** | Correlated features, want some sparsity |

### 4.5 Regularization Paths

Plotting coefficient values vs. α reveals feature importance:

```python
# For range of α values
for alpha in [0.001, 0.01, 0.1, 1, 10, 100]:
    model = Lasso(alpha=alpha)
    model.fit(X, y)
    plot(alpha, model.coef_)
```

**Interpretation**:
- Features that persist at high α are most important
- Features that disappear quickly are less relevant
- Helps identify redundant features

### 4.6 Standardization and Regularization

**Critical**: Always standardize features before applying regularization!

**Why**: Regularization penalizes large coefficients, but coefficient magnitude depends on feature scale.

**Example**:
- Feature 1: Income (range 0-200,000)
- Feature 2: Age (range 0-100)

Without standardization, income coefficient will be much smaller and penalized differently.

**Solution**: Standardize to mean 0, std 1:

$$\tilde{x}_j = \frac{x_j - \mu_j}{\sigma_j}$$

---

## 5. Hyperparameter Tuning Methods

### 5.1 The Hyperparameter Optimization Problem

**Goal**: Find hyperparameters λ* that minimize validation error:

$$\lambda^* = \arg\min_{\lambda \in \Lambda} \mathbb{E}_{\text{val}}[L(\lambda)]$$

**Challenges**:
- No gradient information (black-box optimization)
- Expensive function evaluations (each requires model training)
- High-dimensional search space
- Mixed continuous/discrete/categorical parameters

### 5.2 Grid Search

#### Algorithm

1. Define grid of hyperparameter values
2. For each combination in grid:
   - Perform cross-validation
   - Record average CV score
3. Select combination with best score

#### Example

```python
param_grid = {
    'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
    'fit_intercept': [True, False]
}
# Total: 5 × 2 = 10 combinations
```

#### Complexity

For K hyperparameters with N values each:
- Total combinations: $N^K$
- Exponential growth (curse of dimensionality)

#### Advantages

✓ Simple and intuitive
✓ Fully reproducible
✓ Parallelizes perfectly
✓ Guaranteed to find best combination in grid

#### Disadvantages

✗ Exponential in number of hyperparameters
✗ Wastes time on poor regions
✗ May miss optimal values between grid points
✗ Requires manual grid design

#### Best Practices

1. **Start coarse, then refine**:
   ```
   First:  α ∈ {0.001, 0.1, 10, 1000}
   Then:   α ∈ {0.01, 0.05, 0.1, 0.5, 1.0}
   ```

2. **Use log scale for magnitude parameters**:
   ```
   Good: [10⁻⁵, 10⁻³, 10⁻¹, 10¹]
   Bad:  [0, 0.25, 0.5, 0.75, 1.0]
   ```

3. **Limit grid size**:
   - Start with ~20-50 combinations
   - Refine around promising regions

### 5.3 Random Search

#### Algorithm

1. Define distributions for each hyperparameter
2. Sample N random combinations
3. Evaluate each combination with CV
4. Select best

#### Example

```python
from scipy.stats import loguniform, uniform

param_distributions = {
    'alpha': loguniform(1e-5, 1e2),  # Log-uniform
    'l1_ratio': uniform(0, 1)         # Uniform [0,1]
}
# Sample 100 random combinations
```

#### Key Result (Bergstra & Bengio, 2012)

**Theorem**: For most problems, only a few hyperparameters significantly affect performance.

**Implication**: Random search efficiently explores important dimensions while not wasting time on unimportant ones.

```
Grid Search         Random Search
┌─┬─┬─┬─┐          ┌─────────┐
├─┼─┼─┼─┤          │  · · ·  │
├─┼─┼─┼─┤          │ ··  ·  ·│
└─┴─┴─┴─┘          │  ·  · · │
                   └─────────┘

If only x-axis matters:
4 unique x values   ~16 unique x values
```

#### Advantages

✓ More efficient than grid for high dimensions
✓ Can specify continuous distributions
✓ Easy to add more samples
✓ Explores space more thoroughly

#### Disadvantages

✗ Less reproducible (random)
✗ No guarantee of finding optimum
✗ Still evaluates many poor configurations

#### Recommended Usage

- Try 30-100 random samples
- Often outperforms grid with same budget
- Good baseline before advanced methods

### 5.4 Bayesian Optimization

#### Core Idea

Build probabilistic model of objective function and use it to decide where to sample next.

#### Components

**1. Surrogate Model**:
- Approximates $f(\lambda) = \text{CV score}$
- Usually Gaussian Process (GP)
- Provides mean and uncertainty estimates

**2. Acquisition Function**:
- Decides next point to evaluate
- Balances exploration vs. exploitation

**3. Optimization Loop**:
```
Initialize with random samples
While budget remains:
    Fit surrogate model to observations
    Find λ that maximizes acquisition function
    Evaluate f(λ)
    Update observations
Return best λ found
```

#### Gaussian Process Surrogate

Models objective as Gaussian process:

$$f(\lambda) \sim \mathcal{GP}(\mu(\lambda), k(\lambda, \lambda'))$$

After observing $\{(\lambda_i, f_i)\}$, predicts:
- Mean: $\mu(\lambda \mid \text{data})$
- Uncertainty: $\sigma(\lambda \mid \text{data})$

**Key property**: Uncertainty high where we haven't sampled.

#### Acquisition Functions

**Expected Improvement (EI)**:

$$\text{EI}(\lambda) = \mathbb{E}[\max(0, f(\lambda) - f^*)]$$

where $f^*$ is current best value.

- Explores regions with high uncertainty
- Exploits regions with high predicted value

**Upper Confidence Bound (UCB)**:

$$\text{UCB}(\lambda) = \mu(\lambda) + \kappa \sigma(\lambda)$$

- $\kappa$ controls exploration/exploitation tradeoff
- Larger $\kappa$ → more exploration

**Probability of Improvement (PI)**:

$$\text{PI}(\lambda) = P(f(\lambda) > f^* + \epsilon)$$

- More conservative than EI
- $\epsilon$ is exploration parameter

#### Advantages

✓ Sample efficient (good results with 50-100 evaluations)
✓ Automatically explores promising regions
✓ Quantifies uncertainty
✓ Handles expensive evaluations well

#### Disadvantages

✗ Complex to implement
✗ Overhead per iteration
✗ Can get stuck in local optima
✗ Doesn't scale well beyond ~20 dimensions

#### When to Use

- Expensive model training
- <20 hyperparameters
- Budget for 50-200 evaluations
- Need sample efficiency

### 5.5 Optuna Framework

Modern framework combining multiple strategies:

#### Key Features

**1. Define-by-Run API**:
```python
def objective(trial):
    # Suggest hyperparameters
    alpha = trial.suggest_float('alpha', 1e-5, 1e2, log=True)
    l1_ratio = trial.suggest_float('l1_ratio', 0, 1)

    # Train and evaluate
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
    score = cross_val_score(model, X, y, cv=5).mean()
    return score

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)
```

**2. Pruning** (early stopping):
- Stop unpromising trials early
- Saves computation
- Median pruner: Stop if worse than median at same step

**3. Multiple Samplers**:
- TPE (Tree-structured Parzen Estimator): Efficient Bayesian method
- CMA-ES: Evolutionary strategy
- Grid/Random: Fallback options

**4. Visualization**:
- Optimization history
- Parameter importances
- Contour plots
- Slice plots

#### TPE Sampler

Models $P(\lambda \mid y)$ instead of $P(y \mid \lambda)$:

$$P(\lambda \mid y) = \begin{cases}
l(\lambda) & \text{if } y < y^* \\
g(\lambda) & \text{if } y \geq y^*
\end{cases}$$

- $l(\lambda)$: Distribution of good parameters
- $g(\lambda)$: Distribution of bad parameters
- $y^*$: Threshold separating good/bad

Acquires next point by maximizing $\frac{l(\lambda)}{g(\lambda)}$.

#### Advantages Over Traditional BO

✓ Scales better to high dimensions
✓ Handles mixed parameter types naturally
✓ Pruning saves computation
✓ Easy to use
✓ Built-in visualization

### 5.6 Comparison Summary

| Method | Evaluations | Best For | Scales To |
|--------|-------------|----------|-----------|
| **Grid Search** | $N^K$ | Low dim, reproducibility | ~3 params |
| **Random Search** | Any | Baseline, high dim | ~10 params |
| **Bayesian Opt** | 50-200 | Expensive evals, low dim | ~20 params |
| **Optuna (TPE)** | 100-500 | Complex spaces, pruning | ~50 params |

### 5.7 Multi-Fidelity Optimization

Evaluate cheaper approximations first:

**Examples**:
- Train on subset of data
- Fewer epochs
- Lower resolution

**Successive Halving**:
1. Start with N configurations
2. Evaluate all on minimal resources
3. Keep top N/2, double resources
4. Repeat until one winner

**Hyperband**:
- Runs multiple Successive Halving brackets
- Different resource allocations
- Adaptive to problem difficulty

---

## 6. Evaluation Metrics

### 6.1 Regression Metrics

#### Mean Squared Error (MSE)

$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

**Properties**:
- Heavily penalizes large errors (quadratic)
- Units: squared target units
- Sensitive to outliers
- Differentiable (good for optimization)

**Use when**: Large errors are particularly costly

#### Root Mean Squared Error (RMSE)

$$\text{RMSE} = \sqrt{\text{MSE}} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$

**Properties**:
- Same units as target variable
- More interpretable than MSE
- Still sensitive to outliers

**Use when**: Need interpretable error in original units

#### Mean Absolute Error (MAE)

$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

**Properties**:
- Robust to outliers
- Linear penalty (all errors treated equally)
- Not differentiable at zero

**Use when**: Outliers shouldn't dominate evaluation

#### R² Score (Coefficient of Determination)

$$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2} = 1 - \frac{\text{MSE}}{\text{Var}(y)}$$

**Properties**:
- Range: $(-\infty, 1]$
- 1 = perfect fit
- 0 = model no better than mean
- Negative = model worse than mean
- Scale-independent

**Interpretation**:
- $R^2 = 0.8$: Model explains 80% of variance

**Use when**: Comparing models across different scales

#### Adjusted R²

$$R^2_{\text{adj}} = 1 - \frac{(1-R^2)(n-1)}{n-p-1}$$

where $p$ is number of features.

**Purpose**: Penalizes model complexity

**Use when**: Comparing models with different numbers of features

### 6.2 Choosing the Right Metric

**Consider**:
1. **Business objective**: What errors are costly?
2. **Outliers**: How should they be treated?
3. **Interpretability**: Need original units?
4. **Scale**: Comparing across datasets?

**Example scenarios**:

**House price prediction**:
- Use RMSE if large errors are very costly
- Use MAE if all errors equally important
- Report both for complete picture

**Stock returns**:
- MSE appropriate (large losses especially bad)
- Consider asymmetric losses

**Temperature forecasting**:
- MAE often better (robust to outliers)
- Errors symmetric in impact

---

## 7. Learning Curves

### 7.1 Definition

Learning curves plot model performance as a function of training set size.

**Two curves**:
1. **Training score**: Performance on training data
2. **Validation score**: Performance on held-out data

### 7.2 Generating Learning Curves

```python
train_sizes = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]

for size in train_sizes:
    n_samples = int(size * len(X))
    X_subset = X[:n_samples]
    y_subset = y[:n_samples]

    # Use cross-validation
    train_scores = []
    val_scores = []
    for train_idx, val_idx in cv.split(X_subset):
        model.fit(X_subset[train_idx], y_subset[train_idx])
        train_scores.append(score(train))
        val_scores.append(score(val))

    plot(size, mean(train_scores), 'b')
    plot(size, mean(val_scores), 'r')
```

### 7.3 Interpreting Learning Curves

#### High Bias (Underfitting)

```
Score
  1.0 │                    Target: ~0.95
      │
  0.8 │    ┌──────────────────
      │   ╱ Training score
  0.6 │  ╱
      │ ╱  ╱───────────────────
  0.4 │╱  ╱ Validation score
      │  ╱
  0.2 │ ╱
      └────────────────────→ Training size
```

**Characteristics**:
- Both scores low
- Small gap between curves
- Curves converge quickly
- Training score never reaches high value

**Diagnosis**: Model too simple

**Solution**: Increase complexity (more features, higher degree, remove regularization)

#### High Variance (Overfitting)

```
Score
  1.0 │    ┌──────────────────
      │   ╱ Training score
  0.8 │  ╱
      │ ╱
  0.6 │╱        ╱────────────
      │       ╱ Validation
  0.4 │      ╱  score
      │    ╱
  0.2 │  ╱
      └────────────────────→ Training size
```

**Characteristics**:
- Training score high, validation score low
- Large gap between curves
- Gap decreases with more data
- Validation score still improving

**Diagnosis**: Model too complex

**Solution**: Add regularization, reduce complexity, or get more data

#### Good Fit

```
Score
  1.0 │        ┌────────────
      │       ╱ Training
  0.8 │      ╱
      │     ╱
  0.6 │    ╱ ┌──────────────
      │   ╱ ╱ Validation
  0.4 │  ╱ ╱
      │ ╱ ╱
  0.2 │╱ ╱
      └────────────────────→ Training size
```

**Characteristics**:
- Both scores high
- Small gap between curves
- Curves have converged
- Validation score plateaued

**Diagnosis**: Model appropriate

**Action**: Ready for deployment (more data won't help much)

### 7.4 Using Learning Curves for Decisions

| Observation | Interpretation | Action |
|-------------|----------------|--------|
| Both low | High bias | Increase complexity |
| Large gap, val improving | High variance, more data helps | Get more data |
| Large gap, val plateaued | High variance, more data won't help | Regularize |
| Both high, small gap | Good fit | Deploy model |
| Val > train | Regularization too strong | Decrease regularization |

---

## 8. Model Selection Strategies

### 8.1 The Complete Pipeline

```
1. Split data: Train (80%) / Test (20%)
2. On training set:
   a. Define candidate models
   b. For each model:
      - Use cross-validation for hyperparameter tuning
      - Record best CV score
   c. Select model with best CV score
3. Retrain best model on all training data
4. Final evaluation on test set
```

**Critical**: Test set used only once, at the very end.

### 8.2 Nested Cross-Validation

Unbiased performance estimation with hyperparameter tuning:

```
Outer CV (performance estimation):
  For each outer fold k:
    Inner CV (hyperparameter selection):
      For each parameter setting:
        Evaluate with CV on training portion
      Select best parameters
    Train with best parameters on outer training set
    Evaluate on outer validation set
  Return average outer validation score
```

**Output**: Unbiased estimate of generalization performance

### 8.3 Practical Workflow

**Phase 1: Exploratory** (quick iterations)
- Start with simple models
- Try 3-5 different model families
- Use 5-fold CV
- Quick hyperparameter scan

**Phase 2: Refinement** (best models)
- Top 2-3 models from Phase 1
- Detailed hyperparameter tuning
- Use 10-fold CV or nested CV
- Consider ensemble methods

**Phase 3: Validation** (final check)
- Best model from Phase 2
- Train on full training set
- Evaluate on held-out test set
- Check learning curves
- Verify assumptions

**Phase 4: Deployment**
- Retrain on all available data
- Monitor performance over time
- Set up retraining pipeline

---

## 9. Practical Considerations

### 9.1 Computational Complexity

**Time complexity for single model**:
- Training: $O(nd^2)$ for linear models (varies by model type)
- Prediction: $O(d)$ per sample

**K-fold CV**:
- Multiply by K

**Grid search with M combinations**:
- Multiply by M

**Total**: Can require $K \times M$ model fits

**Strategies to reduce cost**:
1. Start with small K (K=3)
2. Use random search instead of grid
3. Use early stopping
4. Use learning curves to identify if more data helps
5. Parallelize across folds/parameter combinations

### 9.2 Feature Scaling

**Always standardize before regularization**:

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Then apply regularization
model = Ridge(alpha=1.0)
model.fit(X_scaled, y)
```

**Why**: Regularization is scale-sensitive.

### 9.3 Common Pitfalls

**Pitfall 1**: Using test set during model selection
- **Problem**: Overfits to test set
- **Solution**: Use CV for all selection decisions

**Pitfall 2**: Not shuffling data
- **Problem**: Folds may be biased (e.g., sorted by time)
- **Solution**: Shuffle unless time series

**Pitfall 3**: Forgetting to standardize
- **Problem**: Regularization treats features unequally
- **Solution**: Always standardize

**Pitfall 4**: Too small validation sets
- **Problem**: High variance in CV estimates
- **Solution**: Use at least K=5

**Pitfall 5**: Optimizing for training error
- **Problem**: Overfitting
- **Solution**: Always use validation/CV score

### 9.4 Statistical Considerations

**Confidence intervals** on CV estimates:

$$\text{CV} \pm t_{\alpha/2, K-1} \times \frac{s}{\sqrt{K}}$$

where $s$ is standard deviation of K fold scores.

**Comparing models**: Use paired statistical tests
- Paired t-test on fold scores
- Accounts for correlation between folds

**Multiple comparisons**: Apply corrections (Bonferroni) when comparing many models.

---

## Appendix: Mathematical Derivations

### A.1 Ridge Regression Closed Form

Objective:

$$J(\boldsymbol{\theta}) = \frac{1}{2n}(\mathbf{y} - \mathbf{X}\boldsymbol{\theta})^T(\mathbf{y} - \mathbf{X}\boldsymbol{\theta}) + \alpha\boldsymbol{\theta}^T\boldsymbol{\theta}$$

Taking gradient and setting to zero:

$$\frac{\partial J}{\partial \boldsymbol{\theta}} = -\frac{1}{n}\mathbf{X}^T(\mathbf{y} - \mathbf{X}\boldsymbol{\theta}) + 2\alpha\boldsymbol{\theta} = 0$$

Solving:

$$\mathbf{X}^T\mathbf{y} = \mathbf{X}^T\mathbf{X}\boldsymbol{\theta} + 2n\alpha\boldsymbol{\theta}$$

$$\mathbf{X}^T\mathbf{y} = (\mathbf{X}^T\mathbf{X} + 2n\alpha\mathbf{I})\boldsymbol{\theta}$$

$$\boldsymbol{\theta}_{\text{ridge}} = (\mathbf{X}^T\mathbf{X} + 2n\alpha\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$$

(Often written with $\alpha$ instead of $2n\alpha$ by redefining $\alpha$.)

### A.2 Bias-Variance Decomposition

Expected squared error:

$$\mathbb{E}[(y - \hat{f}(x))^2] = \mathbb{E}[(y - f(x) + f(x) - \hat{f}(x))^2]$$

$$= \mathbb{E}[(y - f(x))^2] + \mathbb{E}[(f(x) - \hat{f}(x))^2] + 2\mathbb{E}[(y-f(x))(f(x)-\hat{f}(x))]$$

Since $y = f(x) + \epsilon$ with $\mathbb{E}[\epsilon] = 0$:

$$= \mathbb{E}[\epsilon^2] + \mathbb{E}[(\hat{f}(x) - f(x))^2]$$

$$= \sigma^2 + \mathbb{E}[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)] + \mathbb{E}[\hat{f}(x)] - f(x))^2]$$

$$= \sigma^2 + \mathbb{E}[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2] + (\mathbb{E}[\hat{f}(x)] - f(x))^2$$

$$= \sigma^2 + \text{Var}[\hat{f}(x)] + \text{Bias}^2[\hat{f}(x)]$$

---

## References

**Books**:
- Hastie, Tibshirani, Friedman. *The Elements of Statistical Learning* (2009)
- Bishop. *Pattern Recognition and Machine Learning* (2006)
- James, Witten, Hastie, Tibshirani. *An Introduction to Statistical Learning* (2013)

**Papers**:
- Bergstra & Bengio. "Random Search for Hyper-Parameter Optimization" (2012)
- Snoek, Larochelle, Adams. "Practical Bayesian Optimization" (2012)
- Kohavi. "A Study of Cross-Validation and Bootstrap" (1995)

**Software**:
- scikit-learn: https://scikit-learn.org
- Optuna: https://optuna.org
