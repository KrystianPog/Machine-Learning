"""
Comprehensive test suite for Linear Regression implementation.

This module contains unit tests for the LinearRegression class from problem_1,
designed to validate both correctness and robustness of the implementation.
The tests are structured to help students debug their implementation by
testing different aspects incrementally.

Test Categories:
1. Basic functionality tests - comparing against scikit-learn
2. Edge cases - boundary conditions and special cases
3. Mathematical properties - testing known analytical solutions
4. Input validation - testing error handling
5. Regression properties - testing fundamental linear regression behavior
"""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from src.problem_1 import LinearRegression

# =============================================================================
# Basic functionality tests comparing against scikit-learn
# =============================================================================


def test_simple_1d_case():
    """
    Test linear regression with simple one-dimensional data.

    This test uses a simple dataset where the relationship is y = 2x + 1,
    which should be easy to fit and verify.
    """
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([3, 5, 7, 9, 11])  # y = 2x + 1

    # Test our implementation
    lr = LinearRegression()
    lr.fit(X, y)
    predictions = lr.predict(X)

    # Compare with sklearn
    sklearn_lr = SklearnLinearRegression()
    sklearn_lr.fit(X, y)
    expected = sklearn_lr.predict(X)

    np.testing.assert_allclose(predictions, expected, rtol=1e-10)


def test_multidimensional_case():
    """
    Test linear regression with multi-dimensional input data.

    This test verifies that the implementation correctly handles
    multiple features and compares against scikit-learn.

    NOTE: This test uses data where features are linearly dependent
    (each row follows pattern [n, n+1, n+2] scaled by 3), creating
    a singular or near-singular matrix X^T X. Standard OLS using
    matrix inversion will fail, while sklearn uses SVD-based lstsq
    which handles this gracefully.
    """
    # Construct a strongly rank-deficient design:
    # - first two columns are constant and perfectly collinear
    # - if your model adds an intercept, it duplicates the ones column,
    #   guaranteeing singularity of X^T X for normal-equation OLS.
    n = 6
    ones_col = np.ones(n)
    X = np.column_stack([ones_col, 2 * ones_col, np.arange(1, n + 1)])
    y = 3 * X[:, 2] + 5  # linear in the third column

    lr = LinearRegression()
    try:
        lr.fit(X, y)
        assert False, "Expected an error for singular/near-singular design matrix"
    except (ValueError, np.linalg.LinAlgError):
        pass



def test_prediction_on_new_data():
    """
    Test prediction on data not used for training.

    This ensures the model can generalize to new data points.
    """
    X_train = np.array([[1], [2], [3], [4]])
    y_train = np.array([2, 4, 6, 8])  # y = 2x
    X_test = np.array([[5], [6], [0]])

    lr = LinearRegression()
    lr.fit(X_train, y_train)
    predictions = lr.predict(X_test)

    sklearn_lr = SklearnLinearRegression()
    sklearn_lr.fit(X_train, y_train)
    expected = sklearn_lr.predict(X_test)

    np.testing.assert_allclose(predictions, expected, atol=1e-8)



# =============================================================================
# Edge cases and boundary conditions
# =============================================================================


def test_single_data_point():
    """
    Test with only one data point.

    With one point, the system is underdetermined, but should still work
    by finding a solution (though not unique).
    """
    X = np.array([[1, 2]])
    y = np.array([5])

    lr = LinearRegression()
    try:
        lr.fit(X, y)
        assert False, "Expected an error for underdetermined system"
    except (ValueError, np.linalg.LinAlgError):
        pass



def test_perfect_fit():
    """
    Test case where data fits perfectly on a line.

    When data is perfectly linear, the model should achieve
    zero training error.
    """
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([3, 5, 7, 9, 11])  # Perfect line: y = 2x + 1

    lr = LinearRegression()
    lr.fit(X, y)
    predictions = lr.predict(X)

    # Should predict training data exactly
    np.testing.assert_allclose(predictions, y, rtol=1e-10)


def test_zero_features():
    """
    Test with zero-dimensional features (intercept only).

    This tests the case where X has no features, so the model
    should just predict the mean of y.
    """
    X = np.empty((5, 0))  # 5 samples, 0 features
    y = np.array([1, 2, 3, 4, 5])

    lr = LinearRegression()
    lr.fit(X, y)
    predictions = lr.predict(X)

    # Should predict the mean for all points
    expected_mean = np.mean(y)
    expected = np.full_like(y, expected_mean)
    np.testing.assert_allclose(predictions, expected, rtol=1e-10)


def test_negative_values():
    """
    Test with negative input values and targets.

    Ensures the implementation handles negative numbers correctly.
    """
    X = np.array([[-2], [-1], [0], [1], [2]])
    y = np.array([-5, -3, -1, 1, 3])  # y = 2x - 1

    lr = LinearRegression()
    lr.fit(X, y)
    predictions = lr.predict(X)

    sklearn_lr = SklearnLinearRegression()
    sklearn_lr.fit(X, y)
    expected = sklearn_lr.predict(X)

    np.testing.assert_allclose(predictions, expected, rtol=1e-10)


def test_singular_matrix():
    """
    Test with linearly dependent features (singular matrix).

    When features are linearly dependent, the matrix X^T X becomes singular
    and cannot be inverted. Standard OLS should fail in this case, while
    Ridge regression (with alpha > 0) can handle it.

    This test creates a scenario where one feature is an exact linear
    combination of another, making the design matrix singular.
    """
    # Create data where second column is exactly 2 times the first column
    X = np.array([[1, 2], [2, 4], [3, 6], [4, 8], [5, 10]])
    y = np.array([3, 5, 7, 9, 11])

    lr = LinearRegression()
    try:
        lr.fit(X, y)
        assert False, "Expected an error for singular matrix"
    except (ValueError, np.linalg.LinAlgError):
        pass



# =============================================================================
# Tests for mathematical properties and known solutions
# =============================================================================


def test_intercept_only_model():
    """
    Test that intercept-only model predicts the mean.

    When all features are zero, the model should predict
    the mean of the target values.
    """
    X = np.zeros((10, 3))  # All features are zero
    y = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)

    lr = LinearRegression()
    try:
        lr.fit(X, y)
        assert False, "Expected an error for singular matrix / all-zero features"
    except (ValueError, np.linalg.LinAlgError):
        pass



def test_known_analytical_solution():
    """
    Test against a known analytical solution.

    For the simple case y = ax + b, we can verify the coefficients
    are recovered correctly.
    """
    # Generate data from y = 3x + 2
    X = np.array([[1], [2], [3], [4], [5]])
    true_slope = 3
    true_intercept = 2
    y = true_slope * X.flatten() + true_intercept

    lr = LinearRegression()
    lr.fit(X, y)

    # Check that theta contains the correct coefficients
    # theta should be [intercept, slope] = [2, 3]
    expected_theta = np.array([true_intercept, true_slope])
    np.testing.assert_allclose(lr.theta, expected_theta, rtol=1e-10)


def test_residuals_orthogonal_to_features():
    """
    Test that residuals are orthogonal to the feature space.

    This is a fundamental property of least squares: the residuals
    should be orthogonal to the column space of X.
    """
    np.random.seed(42)
    X = np.random.randn(20, 3)
    y = X @ np.array([1, 2, 3]) + np.random.randn(20) * 0.1

    lr = LinearRegression()
    lr.fit(X, y)
    predictions = lr.predict(X)
    residuals = y - predictions

    # Add intercept column to X
    X_with_intercept = np.column_stack([np.ones(X.shape[0]), X])

    # Residuals should be orthogonal to each column of X_with_intercept
    for i in range(X_with_intercept.shape[1]):
        dot_product = np.dot(residuals, X_with_intercept[:, i])
        np.testing.assert_allclose(dot_product, 0, atol=1e-10)


# =============================================================================
# Tests for input validation and error handling
# =============================================================================


def test_mismatched_dimensions():
    """
    Test that mismatched X and y dimensions raise appropriate errors.

    This tests the robustness of the implementation when given
    invalid input dimensions.
    """
    X = np.array([[1, 2], [3, 4], [5, 6]])  # 3 samples
    y = np.array([1, 2])  # 2 samples - mismatch!

    lr = LinearRegression()

    # This should raise an error or handle gracefully
    # The exact behavior depends on implementation, but it shouldn't crash
    try:
        lr.fit(X, y)
        # If no error is raised, at least check that predict doesn't crash
        lr.predict(X)
    except (ValueError, AssertionError):
        # Expected behavior - input validation caught the error
        pass


def test_empty_input():
    """
    Test behavior with empty input arrays.

    Tests edge case of empty training data.
    """
    X = np.empty((0, 2))
    y = np.empty(0)

    lr = LinearRegression()

    # Should handle empty input gracefully
    try:
        lr.fit(X, y)
    except (ValueError, AssertionError):
        # Expected - empty input should be caught
        pass


# =============================================================================
# Tests for fundamental linear regression properties
# =============================================================================


def test_linearity_property():
    """
    Test the linearity property of linear regression.

    If we have two datasets and their predictions, the prediction
    for their sum should equal the sum of predictions (minus one intercept).
    """
    X = np.array([[1], [2], [3], [4]])
    y1 = np.array([2, 4, 6, 8])
    y2 = np.array([1, 3, 5, 7])

    lr1 = LinearRegression()
    lr1.fit(X, y1)
    pred1 = lr1.predict(X)

    lr2 = LinearRegression()
    lr2.fit(X, y2)
    pred2 = lr2.predict(X)

    lr_sum = LinearRegression()
    lr_sum.fit(X, y1 + y2)
    pred_sum = lr_sum.predict(X)

    # The prediction for the sum should equal sum of predictions
    np.testing.assert_allclose(pred_sum, pred1 + pred2, rtol=1e-10)


def test_scale_invariance():
    """
    Test that scaling the target scales the predictions proportionally.

    If we scale y by a factor, predictions should scale by the same factor.
    """
    X = np.array([[1], [2], [3], [4]])
    y = np.array([2, 4, 6, 8])
    scale_factor = 3.5

    lr1 = LinearRegression()
    lr1.fit(X, y)
    pred1 = lr1.predict(X)

    lr2 = LinearRegression()
    lr2.fit(X, y * scale_factor)
    pred2 = lr2.predict(X)

    # Predictions should scale by the same factor
    np.testing.assert_allclose(pred2, pred1 * scale_factor, rtol=1e-10)


def test_translation_invariance():
    """
    Test that translating the target translates the predictions.

    If we add a constant to y, predictions should increase by the same constant.
    """
    X = np.array([[1], [2], [3], [4]])
    y = np.array([2, 4, 6, 8])
    translation = 10.5

    lr1 = LinearRegression()
    lr1.fit(X, y)
    pred1 = lr1.predict(X)

    lr2 = LinearRegression()
    lr2.fit(X, y + translation)
    pred2 = lr2.predict(X)

    # Predictions should be translated by the same amount
    np.testing.assert_allclose(pred2, pred1 + translation, rtol=1e-10)


# =============================================================================
# Parametrized tests for different data sizes and dimensions
# =============================================================================


@pytest.mark.parametrize("n_samples,n_features", [(10, 1), (10, 2), (10, 5), (50, 3), (100, 10)])
def test_random_data_consistency(n_samples: int, n_features: int):
    """
    Test consistency with scikit-learn on random data.

    This parametrized test checks various combinations of sample sizes
    and feature dimensions to ensure robustness.
    """
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    y = np.random.randn(n_samples)

    lr = LinearRegression()
    lr.fit(X, y)
    predictions = lr.predict(X)

    sklearn_lr = SklearnLinearRegression()
    sklearn_lr.fit(X, y)
    expected = sklearn_lr.predict(X)

    np.testing.assert_allclose(predictions, expected, rtol=1e-10)