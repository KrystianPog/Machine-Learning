# Model Selection, Regularization, and Hyperparameter Tuning Lab

## Overview

This lab explores model selection through cross-validation, regularization, and hyperparameter tuning. You'll implement key algorithms from scratch and apply them to real regression problems.

**Lab structure:**
- **Part 1:** Theory and concepts
- **Part 2:** Implementation exercises (2 from scratch, 5 applied)
- **Part 3:** Final integrated pipeline

---

## Part 1: Theory and Concepts

### 1.1 The Bias-Variance Tradeoff

When training machine learning models, we face a fundamental tradeoff between two types of error:

**Bias** measures how far off the model's average predictions are from the true values:
$$\text{Bias}[\hat{f}(x)] = \mathbb{E}[\hat{f}(x)] - f(x)$$

**Variance** measures how much the predictions vary for different training sets:
$$\text{Var}[\hat{f}(x)] = \mathbb{E}[(\hat{f}(x) - \mathbb{E}[\hat{f}(x)])^2]$$

The expected prediction error decomposes as:
$$\mathbb{E}[(y - \hat{f}(x))^2] = \text{Bias}^2[\hat{f}(x)] + \text{Var}[\hat{f}(x)] + \sigma^2$$

**Key insights:**
- **High bias** (underfitting): Model is too simple, misses patterns
- **High variance** (overfitting): Model is too complex, fits noise
- **Goal**: Find the sweet spot that minimizes total error

**Example**: Polynomial regression
- Degree 1: High bias (can't capture nonlinearity)
- Degree 15: High variance (wiggles through noise)
- Degree 3-5: Often optimal balance

### 1.2 Cross-Validation

Cross-validation estimates model performance on unseen data by splitting available data into training and validation sets multiple times.

#### K-Fold Cross-Validation

The dataset is split into K equal parts (folds). The model is trained K times, each time using K-1 folds for training and 1 fold for validation.

**Algorithm:**
```
For k = 1 to K:
    1. Use fold k as validation set
    2. Use remaining K-1 folds as training set
    3. Train model and evaluate on validation set
    4. Record performance metric
Return: Average of K performance metrics
```

**Cross-validation score:**
$$\text{CV}(f) = \frac{1}{K} \sum_{k=1}^{K} L(y_k, \hat{f}^{-k}(X_k))$$

where $\hat{f}^{-k}$ is trained without fold $k$.

**Common choices:**
- K = 5: Good balance of bias and variance
- K = 10: Lower bias, more computation
- K = n (LOOCV): Unbiased but high variance and expensive

**Advantages:**
- Uses all data for both training and validation
- More reliable than single train-test split
- Reduces variance in performance estimates

**Computational cost:** Training K models instead of 1

### 1.3 Regularization

Regularization prevents overfitting by penalizing model complexity. For linear regression, we add a penalty term to the loss function.

#### Ridge Regression (L2 Regularization)

**Objective function:**
$$\min_{\boldsymbol{\theta}} \left\{ \frac{1}{2n} \|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|^2 + \alpha \|\boldsymbol{\theta}\|^2 \right\}$$

**Closed-form solution:**
$$\boldsymbol{\theta}_{\text{ridge}} = (\mathbf{X}^T\mathbf{X} + \alpha \mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$$

**Properties:**
- Shrinks all coefficients toward zero
- Never sets coefficients exactly to zero
- Works well when all features are relevant
- Helps with multicollinearity

#### Lasso Regression (L1 Regularization)

**Objective function:**
$$\min_{\boldsymbol{\theta}} \left\{ \frac{1}{2n} \|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|^2 + \alpha \|\boldsymbol{\theta}\|_1 \right\}$$

**Properties:**
- Can set coefficients exactly to zero
- Performs automatic feature selection
- Produces sparse models
- No closed-form solution (use coordinate descent or gradient methods)

#### Elastic Net

Combines L1 and L2 penalties:
$$\min_{\boldsymbol{\theta}} \left\{ \frac{1}{2n} \|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|^2 + \alpha \rho \|\boldsymbol{\theta}\|_1 + \frac{\alpha(1-\rho)}{2} \|\boldsymbol{\theta}\|^2 \right\}$$

**Properties:**
- Balances between Ridge and Lasso ($\rho$ controls mix)
- Can select groups of correlated features
- More stable than Lasso when features are correlated

**When to use which:**
- **Ridge**: All features potentially relevant, multicollinearity
- **Lasso**: Sparse solution desired, feature selection needed
- **Elastic Net**: Correlated features, want some sparsity

### 1.4 Hyperparameter Tuning

Hyperparameters are model settings that cannot be learned from data (e.g., regularization strength α, number of neighbors K, tree depth).

#### Grid Search

**Algorithm:**
```
For each hyperparameter combination:
    1. Perform K-fold cross-validation
    2. Record average CV score
Return: Best hyperparameter combination
```

**Example:** Testing α ∈ {0.01, 0.1, 1, 10} requires 4 sets of CV runs.

**Advantages:**
- Exhaustive search guarantees finding best combination in grid
- Parallel across parameter combinations

**Disadvantages:**
- Exponential growth: N₁ × N₂ × ... × Nₖ combinations
- May miss optimal values between grid points
- Wastes time on poor regions

#### Random Search

Randomly sample hyperparameter combinations from specified distributions.

**Key insight:** For most problems, only a few hyperparameters matter most. Random search efficiently explores the important dimensions.

**Advantages:**
- More efficient than grid search for high-dimensional spaces
- Can specify continuous distributions
- Easy to parallelize and add more samples

**Recommended:** Try 30-100 random combinations

#### Bayesian Optimization

Uses probabilistic model (typically Gaussian Process) to model the objective function and intelligently choose next hyperparameters to try.

**Algorithm:**
```
1. Try a few random configurations
2. Fit probabilistic model to results
3. Use acquisition function to select next promising point
4. Evaluate and update model
5. Repeat until budget exhausted
```

**Acquisition functions:**
- **Expected Improvement (EI)**: Balance exploration vs exploitation
- **Upper Confidence Bound (UCB)**: Optimistic strategy
- **Probability of Improvement (PI)**: Conservative strategy

**Advantages:**
- Fewer evaluations needed than random/grid search
- Automatically explores promising regions
- Handles expensive evaluations efficiently

**Disadvantages:**
- More complex to implement
- Overhead per iteration
- Can get stuck in local optima

#### Optuna Framework

Modern hyperparameter optimization framework that combines multiple strategies:
- **Pruning**: Stop unpromising trials early
- **Samplers**: TPE, CMA-ES, Grid, Random
- **Visualization**: Built-in analysis tools
- **Parallelization**: Distributed optimization

**Example usage:**
```python
def objective(trial):
    alpha = trial.suggest_float('alpha', 1e-5, 1e2, log=True)
    model = Ridge(alpha=alpha)
    scores = cross_val_score(model, X, y, cv=5)
    return scores.mean()

study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)
print(f"Best alpha: {study.best_params['alpha']}")
```

### 1.5 Evaluation Metrics

#### Mean Squared Error (MSE)
$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$

- Penalizes large errors heavily (squared term)
- Units: square of target variable

#### Root Mean Squared Error (RMSE)
$$\text{RMSE} = \sqrt{\text{MSE}}$$

- Same units as target variable
- Easier to interpret than MSE

#### Mean Absolute Error (MAE)
$$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$

- More robust to outliers than MSE
- Units: same as target variable

#### R² Score (Coefficient of Determination)
$$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$$

- Ranges from -∞ to 1 (perfect fit)
- 0 means model is no better than predicting the mean
- Negative values mean model is worse than mean

### 1.6 Learning Curves

Learning curves show model performance as a function of training set size.

**Two key curves:**
1. **Training score**: Performance on training data
2. **Validation score**: Performance on held-out data

**Interpreting learning curves:**

**High bias (underfitting):**
- Training and validation scores both low
- Curves converge quickly
- Small gap between curves
- Adding more data doesn't help much

**High variance (overfitting):**
- Training score high, validation score low
- Large gap between curves
- Validation score still improving with more data
- Adding more data helps

**Good fit:**
- Both scores high
- Small gap between curves
- Curves have converged

---

## Part 2: Exercises

### Exercise 1: Implement K-Fold Cross-Validation (30 points)

**File:** `src/cross_validator.py`

Implement the `KFoldCV` class that splits data into K folds and evaluates a model.

**Requirements:**

```python
class KFoldCV:
    def __init__(self, n_splits=5, shuffle=True, random_state=None):
        """
        Initialize K-Fold cross-validator.

        Parameters:
        -----------
        n_splits : int
            Number of folds (default: 5)
        shuffle : bool
            Whether to shuffle data before splitting (default: True)
        random_state : int or None
            Random seed for reproducibility (default: None)
        """
        pass

    def split(self, X, y=None):
        """
        Generate train/validation indices for each fold.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,), optional
            Target values (not used in basic K-Fold)

        Yields:
        -------
        train_idx : ndarray
            Training set indices for current fold
        val_idx : ndarray
            Validation set indices for current fold
        """
        pass

    def cross_val_score(self, model, X, y, scoring='r2'):
        """
        Evaluate model using cross-validation.

        Parameters:
        -----------
        model : estimator object
            Model with fit() and predict() methods
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values
        scoring : str
            Metric to use: 'r2', 'mse', 'mae'

        Returns:
        --------
        scores : ndarray, shape (n_splits,)
            Score for each fold
        """
        pass
```

**Implementation tips:**

1. In `split()`:
   - If `shuffle=True`, randomly permute indices using `random_state`
   - Divide indices into `n_splits` approximately equal parts
   - For each fold k, yield (all indices except fold k, fold k indices)

2. In `cross_val_score()`:
   - For each train/val split from `split()`:
     - Fit model on training data
     - Predict on validation data
     - Compute score using specified metric
   - Return array of all fold scores

3. Scoring functions:
   - Use sklearn.metrics: `r2_score`, `mean_squared_error`, `mean_absolute_error`

**Testing:** Run `pytest tests/test_cross_validator.py -v`

---

### Exercise 2: Implement Grid Search (30 points)

**File:** `src/grid_search.py`

Implement grid search with cross-validation for hyperparameter tuning.

**Requirements:**

```python
class GridSearchCV:
    def __init__(self, model, param_grid, cv=5, scoring='r2'):
        """
        Initialize Grid Search with cross-validation.

        Parameters:
        -----------
        model : estimator object
            Model to tune (must have fit/predict methods)
        param_grid : dict
            Dictionary with parameter names (str) as keys and lists of
            parameter settings to try as values
        cv : int
            Number of cross-validation folds (default: 5)
        scoring : str
            Metric to optimize: 'r2', 'neg_mse', 'neg_mae'
        """
        pass

    def fit(self, X, y):
        """
        Run grid search on all parameter combinations.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
        y : array-like, shape (n_samples,)
            Target values

        Returns:
        --------
        self : GridSearchCV
            Fitted grid search object
        """
        pass

    def predict(self, X):
        """
        Predict using the best found parameters.

        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Samples to predict

        Returns:
        --------
        y_pred : array-like, shape (n_samples,)
            Predictions
        """
        pass
```

**Implementation tips:**

1. In `__init__()`:
   - Store model, param_grid, cv, scoring
   - Initialize attributes for results: `best_params_`, `best_score_`, `best_model_`

2. In `fit()`:
   - Generate all parameter combinations from param_grid
     - Use `itertools.product()` or `sklearn.model_selection.ParameterGrid`
   - For each combination:
     - Create model with these parameters
     - Perform cross-validation
     - Track best score and parameters
   - Fit final model on all data with best parameters

3. In `predict()`:
   - Use the stored `best_model_` to make predictions

**Testing:** Run `pytest tests/test_grid_search.py -v`

---

### Exercise 3: Compare Regularization Methods (10 points)

**File:** Create `notebooks/ex3_regularization.ipynb`

Compare Ridge, Lasso, and Elastic Net on a dataset with correlated features.

**Tasks:**

1. Load California Housing data:
```python
from src.data_utils import load_california_housing
X, y = load_california_housing()
```

2. Split into train (80%) and test (20%) sets

3. For each method (Ridge, Lasso, Elastic Net):
   - Try α values: [0.01, 0.1, 1.0, 10.0, 100.0]
   - Use 5-fold CV to find best α
   - Plot validation scores vs α (log scale on x-axis)
   - Evaluate best model on test set

4. Create comparison table:
   - Columns: Method, Best α, Train R², Test R², # Non-zero coefficients
   - Include baseline (LinearRegression with α=0)

5. Plot coefficient paths:
   - For each method, show how coefficients change with α
   - X-axis: log(α), Y-axis: coefficient value
   - Different line for each feature

**Questions to answer:**
- Which method achieves best test performance?
- Which produces sparsest solution?
- How do coefficient paths differ between methods?
- What does this tell you about the feature relationships?

---

### Exercise 4: Learning Curves Analysis (10 points)

**File:** Create `notebooks/ex4_learning_curves.ipynb`

Analyze learning curves to diagnose model behavior for different polynomial degrees.

**Tasks:**

1. Load California Housing data and **use only 2 features**:
```python
from src.data_utils import load_california_housing
X, y = load_california_housing()

# Use only 2 features (MedInc and HouseAge)
X = X[:, :2]

# Use subset for faster computation
np.random.seed(42)
indices = np.random.permutation(len(X))[:3000]
X, y = X[indices], y[indices]
```

**Important:** We use only 2 features instead of all 8 to avoid the curse of dimensionality:
- With 2 features: degree 5 creates 20 polynomial features ✓
- With 8 features: degree 5 creates 792 polynomial features ❌ (severe overfitting)

2. For three polynomial degrees (1, 2, 5):
   - Generate polynomial features using `PolynomialFeatures`
   - Create learning curve:
     - Training sizes: [10%, 20%, ..., 100%] of data
     - For each size: 5-fold CV to get train and validation scores
     - Plot both scores vs training size

3. For each degree, diagnose the model:
   - **Degree 1**: Should show high bias (both scores low, small gap)
   - **Degree 2**: Should show reasonable fit (moderate scores, small gap)
   - **Degree 5**: Should show high variance (large train-val gap, overfitting)

   For each, explain:
   - What the curve shapes indicate
   - Whether more data would help
   - Recommended next steps

4. Apply Ridge regression to degree 5:
   - Test α values: [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
   - Find optimal α using 5-fold CV
   - Plot learning curve with optimal α
   - Create comparison plot: degree 5 without vs with Ridge
   - Show how regularization reduces the train-val gap

**Visualization requirements:**
- Three subplots (one per degree) with consistent y-axis scale
- Each subplot: train score (blue), validation score (red)
- Shaded regions showing ±1 std deviation
- Clear labels, titles, and legend
- Additional plot comparing degree 5 with/without regularization

**Questions to answer:**
- Which model shows highest bias? Highest variance? Explain why.
- How does regularization affect the degree 5 learning curve?
- At what training size do curves converge for each model?
- Why do we use only 2 features? (Explain polynomial feature explosion)
- What's the trade-off between using more features and higher polynomial degrees?

---

### Exercise 5: Feature Selection with Lasso (8 points)

**File:** Create `notebooks/ex5_feature_selection.ipynb`

Use Lasso regression for automatic feature selection.

**Tasks:**

1. Load California Housing data with all 8 features

2. Fit Lasso with α path from 0.001 to 100 (20 values, log-spaced):
   - For each α:
     - Fit Lasso model
     - Record: α, train R², validation R² (5-fold CV), # non-zero coefficients
   - Create DataFrame with results

3. Visualizations:
   - Plot 1: Coefficient paths (all features on one plot)
   - Plot 2: # non-zero features vs α (log scale)
   - Plot 3: Train and validation R² vs α (log scale)

4. Feature selection:
   - Find α that gives 4-5 non-zero features
   - Identify which features were selected
   - Train model on selected features only (no regularization)
   - Compare R² to model with all features

5. Repeat with standardized features:
   - Use StandardScaler before fitting
   - Compare selected features to unstandardized case
   - Explain any differences

**Questions to answer:**
- Why do different features drop out at different α values?
- What happens to validation score as features are removed?
- Why does feature scaling affect Lasso selection?
- Which features are most important for this dataset?

---

### Exercise 6: Hyperparameter Tuning with Optuna (8 points)

**File:** Create `notebooks/ex6_optuna_tuning.ipynb`

Use Optuna to tune multiple hyperparameters simultaneously.

**Tasks:**

1. Load Diabetes dataset:
```python
from src.data_utils import load_diabetes
X, y = load_diabetes()
```

2. Set up Optuna study for Elastic Net:
   - Tune: α (log scale: 1e-5 to 1e2), l1_ratio (0.01 to 0.99)
   - Objective: 5-fold CV R² score
   - Run 100 trials

3. Analyze results:
   - Print best parameters and score
   - Plot optimization history
   - Plot parameter importances
   - Create contour plot (α vs l1_ratio, color = score)

4. Compare with Grid Search:
   - Grid: α (10 values), l1_ratio (10 values) = 100 combinations
   - Time both methods
   - Compare best scores found
   - Plot: trials vs best score so far (for Optuna)

5. Try pruning:
   - Enable median pruner in Optuna
   - Run 200 trials
   - Check how many trials were pruned
   - Compare efficiency to unpruned version

**Questions to answer:**
- Does Optuna find better parameters than Grid Search?
- How much faster is Optuna (if at all)?
- Which hyperparameter is more important (α or l1_ratio)?
- How does pruning affect convergence speed?

---

### Exercise 7: Complete Pipeline (4 points)

**File:** Create `notebooks/ex7_pipeline.ipynb`

Build an end-to-end pipeline with all components.

**Tasks:**

1. Load California Housing data

2. Create preprocessing pipeline:
   - Handle missing values (if any)
   - Standardize features
   - Optional: polynomial features or feature engineering

3. Model selection:
   - Compare 3 model types: Ridge, Lasso, Elastic Net
   - For each, use Optuna to tune hyperparameters
   - Use nested CV: outer 5-fold for evaluation, inner CV for tuning
   - Track: best parameters, train/validation/test scores

4. Final evaluation:
   - Select best model based on validation performance
   - Retrain on full training set with best parameters
   - Evaluate on held-out test set (20% of data)
   - Create prediction scatter plot (actual vs predicted)

5. Model interpretation:
   - Print coefficients for best model
   - Identify top 3 most important features
   - Plot learning curve for best model
   - Compute and display test set metrics (R², MSE, MAE)

**Deliverables:**
- Working notebook with all steps
- Comparison table of all models tried
- Final test set evaluation
- 2-3 sentence recommendation on which model to use and why

---

## Part 3: Submission

### What to Submit

1. Completed source files:
   - `src/cross_validator.py`
   - `src/grid_search.py`

2. Jupyter notebooks (5):
   - `notebooks/ex3_regularization.ipynb`
   - `notebooks/ex4_learning_curves.ipynb`
   - `notebooks/ex5_feature_selection.ipynb`
   - `notebooks/ex6_optuna_tuning.ipynb`
   - `notebooks/ex7_pipeline.ipynb`

3. Test results:
   - Screenshot or text file showing `pytest` output for both test files

### Tips for Success

1. **Start with exercises 1-2**: Get the implementations working first
2. **Run tests frequently**: They'll catch bugs early
3. **Document your analysis**: Include markdown cells explaining findings
4. **Visualize everything**: Plots reveal insights that numbers don't
5. **Compare methods**: Don't just implement—understand differences
6. **Ask questions**: If stuck, clarify requirements before spending hours

### Getting Help

- Check test files for expected behavior
- Review theory section for concepts
- Use sklearn documentation as reference (but implement from scratch for ex 1-2)
- Debug with simple synthetic data first

---

## Appendix: Quick Reference

### Common Sklearn Patterns

```python
# Cross-validation
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, y, cv=5, scoring='r2')

# Grid Search
from sklearn.model_selection import GridSearchCV
gs = GridSearchCV(model, param_grid, cv=5, scoring='r2')
gs.fit(X, y)

# Regularized models
from sklearn.linear_model import Ridge, Lasso, ElasticNet
ridge = Ridge(alpha=1.0)
lasso = Lasso(alpha=0.1)
enet = ElasticNet(alpha=0.1, l1_ratio=0.5)

# Learning curves
from sklearn.model_selection import learning_curve
train_sizes, train_scores, val_scores = learning_curve(
    model, X, y, cv=5, train_sizes=np.linspace(0.1, 1.0, 10))

# Metrics
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
r2 = r2_score(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
```

### Optuna Patterns

```python
import optuna

def objective(trial):
    # Suggest hyperparameters
    alpha = trial.suggest_float('alpha', 1e-5, 1e2, log=True)
    l1_ratio = trial.suggest_float('l1_ratio', 0, 1)

    # Train and evaluate
    model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio)
    scores = cross_val_score(model, X, y, cv=5)
    return scores.mean()

# Run study
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=100)

# Results
print(f"Best params: {study.best_params}")
print(f"Best value: {study.best_value}")

# Visualizations
optuna.visualization.plot_optimization_history(study)
optuna.visualization.plot_param_importances(study)
optuna.visualization.plot_contour(study, params=['alpha', 'l1_ratio'])
```

### Data Loading Patterns

```python
from src.data_utils import (
    load_california_housing,
    load_boston_housing,
    load_diabetes,
    load_synthetic_housing
)

# All functions return X (features), y (targets)
X, y = load_california_housing()
X, y = load_boston_housing()
X, y = load_diabetes()
X, y = load_synthetic_housing()

# Already preprocessed: scaled, no missing values
```
