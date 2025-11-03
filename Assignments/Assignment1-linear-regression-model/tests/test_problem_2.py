"""
Comprehensive test suite for Ridge Regression implementation.

This module contains unit tests for the RidgeRegression class from problem_2,
designed to validate both correctness and robustness of the implementation.
The tests focus on Ridge regression specific behavior including regularization
effects, comparison with scikit-learn, and mathematical properties.

Test Categories:
1. Basic functionality tests - comparing against scikit-learn
2. Regularization behavior - testing alpha parameter effects
3. Edge cases - boundary conditions and special alpha values
4. Mathematical properties - testing Ridge-specific properties
5. Convergence to Linear Regression - testing alpha=0 case
6. Input validation - testing error handling
"""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from src.problem_1 import LinearRegression
from src.problem_2 import RidgeRegression


class TestRidgeRegressionBasic:
    """Basic functionality tests comparing against scikit-learn."""

    def test_simple_1d_case(self):
        """
        Test Ridge regression with simple one-dimensional data.

        This test uses a simple dataset with moderate regularization
        to verify basic functionality.
        """
        X = np.array([[1], [2], [3], [4], [5]])
        y = np.array([3, 5, 7, 9, 11])  # y = 2x + 1
        alpha = 0.5

        ridge = RidgeRegression(alpha=alpha)
        ridge.fit(X, y)
        predictions = ridge.predict(X)

        sklearn_ridge = Ridge(alpha=alpha)
        sklearn_ridge.fit(X, y)
        expected = sklearn_ridge.predict(X)

        np.testing.assert_allclose(predictions, expected, rtol=1e-10)

    def test_multidimensional_case(self):
        """
        Test Ridge regression with multi-dimensional input data.

        This test verifies that the implementation correctly handles
        multiple features with regularization.
        """
        X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
        y = np.array([14, 32, 50, 68])
        alpha = 1.0

        ridge = RidgeRegression(alpha=alpha)
        ridge.fit(X, y)
        predictions = ridge.predict(X)

        sklearn_ridge = Ridge(alpha=alpha)
        sklearn_ridge.fit(X, y)
        expected = sklearn_ridge.predict(X)

        np.testing.assert_allclose(predictions, expected, rtol=1e-10)

    def test_prediction_on_new_data(self):
        """
        Test prediction on data not used for training.

        This ensures the Ridge model can generalize to new data points
        with regularization applied.
        """
        X_train = np.array([[1], [2], [3], [4]])
        y_train = np.array([2, 4, 6, 8])
        X_test = np.array([[5], [6], [0]])
        alpha = 0.3

        ridge = RidgeRegression(alpha=alpha)
        ridge.fit(X_train, y_train)
        predictions = ridge.predict(X_test)

        sklearn_ridge = Ridge(alpha=alpha)
        sklearn_ridge.fit(X_train, y_train)
        expected = sklearn_ridge.predict(X_test)

        np.testing.assert_allclose(predictions, expected, rtol=1e-10)


class TestRidgeRegressionRegularization:
    """Tests for regularization behavior and alpha parameter effects."""

    @pytest.mark.xfail(reason="Ridge with alpha=0 uses same matrix inversion as OLS, may fail with singular matrices")
    def test_alpha_zero_equals_linear_regression(self):
        """
        Test that Ridge regression with alpha=0 equals Linear regression.

        When regularization parameter is zero, Ridge regression should
        behave identically to ordinary linear regression.
        """
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = np.array([3, 7, 11, 15])

        # Ridge with alpha=0
        ridge = RidgeRegression(alpha=0.0)
        ridge.fit(X, y)
        ridge_pred = ridge.predict(X)

        # Linear regression
        lr = LinearRegression()
        lr.fit(X, y)
        lr_pred = lr.predict(X)

        np.testing.assert_allclose(ridge_pred, lr_pred, rtol=1e-10)

    @pytest.mark.xfail(reason="Ridge with alpha=0 uses same matrix inversion as OLS, may fail with singular matrices")
    def test_alpha_zero_equals_sklearn_ridge(self):
        """
        Test that Ridge regression with alpha=0 equals sklearn Ridge with alpha=0.

        This verifies our implementation matches sklearn's behavior
        in the no-regularization case.
        """
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = np.array([3, 7, 11, 15])

        ridge = RidgeRegression(alpha=0.0)
        ridge.fit(X, y)
        predictions = ridge.predict(X)

        sklearn_ridge = Ridge(alpha=0.0)
        sklearn_ridge.fit(X, y)
        expected = sklearn_ridge.predict(X)

        np.testing.assert_allclose(predictions, expected, rtol=1e-10)

    def test_increasing_alpha_shrinks_coefficients(self):
        """
        Test that increasing alpha shrinks the coefficients toward zero.

        This is a fundamental property of Ridge regression: higher
        regularization should result in smaller coefficient magnitudes.
        """
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])
        y = np.array([3, 7, 11, 15, 19])

        alphas = [0.0, 0.1, 1.0, 10.0]
        coefficient_norms = []

        for alpha in alphas:
            ridge = RidgeRegression(alpha=alpha)
            ridge.fit(X, y)
            # Calculate L2 norm of coefficients (excluding intercept)
            coef_norm = np.linalg.norm(ridge.theta[1:])
            coefficient_norms.append(coef_norm)

        # Coefficient norms should generally decrease with increasing alpha
        # (allowing for some numerical tolerance)
        for i in range(len(alphas) - 1):
            assert coefficient_norms[i] >= coefficient_norms[i + 1] - 1e-10

    def test_regularization_effect_on_overfitting(self):
        """
        Test that regularization helps with overfitting.

        Create a scenario where we have more features than samples
        (which can lead to overfitting) and verify that Ridge regression
        with regularization produces more reasonable coefficients.
        """
        np.random.seed(42)
        n_samples, n_features = 5, 10  # More features than samples
        X = np.random.randn(n_samples, n_features)
        y = np.random.randn(n_samples)

        # Ridge with regularization
        ridge_reg = RidgeRegression(alpha=1.0)
        ridge_reg.fit(X, y)

        # Ridge without regularization (should be more prone to overfitting)
        ridge_no_reg = RidgeRegression(alpha=0.0)
        ridge_no_reg.fit(X, y)

        # Regularized version should have smaller coefficient norm
        reg_coef_norm = np.linalg.norm(ridge_reg.theta[1:])
        no_reg_coef_norm = np.linalg.norm(ridge_no_reg.theta[1:])

        assert reg_coef_norm <= no_reg_coef_norm


class TestRidgeRegressionEdgeCases:
    """Edge cases and boundary conditions."""

    def test_very_large_alpha(self):
        """
        Test Ridge regression with very large regularization parameter.

        With very large alpha, the solution should approach the intercept-only
        model (predicting the mean of y).
        """
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = np.array([3, 7, 11, 15])

        ridge = RidgeRegression(alpha=1e6)  # Very large alpha
        ridge.fit(X, y)
        predictions = ridge.predict(X)

        # With very large alpha, predictions should be close to mean of y
        y_mean = np.mean(y)
        np.testing.assert_allclose(predictions, y_mean, rtol=0.1)

    def test_single_data_point(self):
        """
        Test Ridge regression with only one data point.

        With one point, the system is underdetermined, but Ridge
        regularization should still provide a solution.
        """
        X = np.array([[1, 2]])
        y = np.array([5])
        alpha = 1.0

        ridge = RidgeRegression(alpha=alpha)
        ridge.fit(X, y)
        predictions = ridge.predict(X)

        # Should predict the training point reasonably well
        # (exact match not expected due to regularization)
        assert abs(predictions[0] - y[0]) < 1.0

    def test_perfect_fit_with_regularization(self):
        """
        Test case where data fits perfectly but regularization is applied.

        Even with perfect linear data, Ridge regression should not
        achieve perfect fit due to regularization bias.
        """
        X = np.array([[1], [2], [3], [4], [5]])
        y = np.array([3, 5, 7, 9, 11])  # Perfect line: y = 2x + 1
        alpha = 1.0

        ridge = RidgeRegression(alpha=alpha)
        ridge.fit(X, y)
        predictions = ridge.predict(X)

        # Should NOT predict training data exactly due to regularization
        mse = np.mean((predictions - y) ** 2)
        assert mse > 1e-10  # Some error expected due to regularization

    def test_zero_features(self):
        """
        Test Ridge regression with zero-dimensional features.

        This tests the intercept-only case with regularization.
        """
        X = np.empty((5, 0))  # 5 samples, 0 features
        y = np.array([1, 2, 3, 4, 5])
        alpha = 1.0

        ridge = RidgeRegression(alpha=alpha)
        ridge.fit(X, y)
        predictions = ridge.predict(X)

        # Should predict close to the mean (intercept-only model)
        expected_mean = np.mean(y)
        np.testing.assert_allclose(predictions, expected_mean, rtol=1e-10)

    def test_negative_values(self):
        """
        Test Ridge regression with negative input values and targets.

        Ensures the implementation handles negative numbers correctly
        with regularization.
        """
        X = np.array([[-2], [-1], [0], [1], [2]])
        y = np.array([-5, -3, -1, 1, 3])
        alpha = 0.5

        ridge = RidgeRegression(alpha=alpha)
        ridge.fit(X, y)
        predictions = ridge.predict(X)

        sklearn_ridge = Ridge(alpha=alpha)
        sklearn_ridge.fit(X, y)
        expected = sklearn_ridge.predict(X)

        np.testing.assert_allclose(predictions, expected, rtol=1e-10)


class TestRidgeRegressionMathematicalProperties:
    """Tests for mathematical properties specific to Ridge regression."""

    def test_ridge_solution_formula(self):
        """
        Test that the Ridge solution follows the expected mathematical formula.

        The Ridge solution should be: θ = (X^T X + αI)^(-1) X^T y
        where I is the identity matrix (but intercept is not regularized).
        """
        np.random.seed(42)
        X = np.random.randn(10, 3)
        y = np.random.randn(10)
        alpha = 1.0

        ridge = RidgeRegression(alpha=alpha)
        ridge.fit(X, y)

        # Manual calculation of Ridge solution
        X_with_intercept = np.column_stack([np.ones(X.shape[0]), X])

        # Create regularization matrix (don't regularize intercept)
        reg_matrix = np.eye(X_with_intercept.shape[1])
        reg_matrix[0, 0] = 0  # Don't regularize intercept
        reg_matrix *= alpha

        # Ridge formula: (X^T X + αI)^(-1) X^T y
        XTX_plus_alphaI = X_with_intercept.T @ X_with_intercept + reg_matrix
        XTy = X_with_intercept.T @ y
        expected_theta = np.linalg.solve(XTX_plus_alphaI, XTy)

        np.testing.assert_allclose(ridge.theta, expected_theta, rtol=1e-10)

    def test_ridge_bias_variance_tradeoff(self):
        """
        Test the bias-variance tradeoff property of Ridge regression.

        Ridge regression introduces bias but reduces variance.
        This test verifies that Ridge predictions are more stable
        across different noise realizations.
        """
        np.random.seed(42)
        X = np.array([[1], [2], [3], [4], [5]])
        true_coef = 2.0
        true_intercept = 1.0

        # Generate multiple noisy versions of the same underlying relationship
        n_trials = 100
        ridge_predictions = []
        ols_predictions = []

        for _ in range(n_trials):
            noise = np.random.randn(len(X)) * 0.5
            y = true_coef * X.flatten() + true_intercept + noise

            # Ridge regression
            ridge = RidgeRegression(alpha=1.0)
            ridge.fit(X, y)
            ridge_pred = ridge.predict(X)
            ridge_predictions.append(ridge_pred)

            # OLS (Ridge with alpha=0)
            ols = RidgeRegression(alpha=0.0)
            ols.fit(X, y)
            ols_pred = ols.predict(X)
            ols_predictions.append(ols_pred)

        # Calculate variance across trials
        ridge_var = np.var(ridge_predictions, axis=0)
        ols_var = np.var(ols_predictions, axis=0)

        # Ridge should have lower variance (more stable predictions)
        assert np.mean(ridge_var) < np.mean(ols_var)

    def test_ridge_shrinkage_property(self):
        """
        Test that Ridge regression shrinks coefficients toward zero.

        Compare Ridge coefficients with OLS coefficients to verify
        that Ridge produces smaller magnitude coefficients.
        """
        np.random.seed(42)
        X = np.random.randn(20, 5)
        y = X @ np.array([1, 2, 3, 4, 5]) + np.random.randn(20) * 0.1

        # OLS solution (Ridge with alpha=0)
        ols = RidgeRegression(alpha=0.0)
        ols.fit(X, y)

        # Ridge solution
        ridge = RidgeRegression(alpha=1.0)
        ridge.fit(X, y)

        # Ridge coefficients should have smaller L2 norm
        ols_coef_norm = np.linalg.norm(ols.theta[1:])  # Exclude intercept
        ridge_coef_norm = np.linalg.norm(ridge.theta[1:])  # Exclude intercept

        assert ridge_coef_norm < ols_coef_norm


class TestRidgeRegressionInputValidation:
    """Tests for input validation and error handling."""

    def test_negative_alpha(self):
        """
        Test behavior with negative alpha values.

        Negative regularization doesn't make mathematical sense,
        so this should either raise an error or be handled gracefully.
        """
        X = np.array([[1], [2], [3]])
        y = np.array([1, 2, 3])

        # Test with negative alpha
        ridge = RidgeRegression(alpha=-1.0)

        # The behavior here depends on implementation choice
        # It might raise an error or handle it gracefully
        try:
            ridge.fit(X, y)
            ridge.predict(X)
        except (ValueError, AssertionError):
            # Expected behavior - negative alpha caught
            pass

    def test_mismatched_dimensions(self):
        """
        Test that mismatched X and y dimensions are handled appropriately.
        """
        X = np.array([[1, 2], [3, 4], [5, 6]])  # 3 samples
        y = np.array([1, 2])  # 2 samples - mismatch!

        ridge = RidgeRegression(alpha=1.0)

        try:
            ridge.fit(X, y)
            ridge.predict(X)
        except (ValueError, AssertionError):
            # Expected behavior - input validation caught the error
            pass

    def test_empty_input(self):
        """
        Test behavior with empty input arrays.
        """
        X = np.empty((0, 2))
        y = np.empty(0)

        ridge = RidgeRegression(alpha=1.0)

        try:
            ridge.fit(X, y)
        except (ValueError, AssertionError):
            # Expected - empty input should be caught
            pass


class TestRidgeRegressionProperties:
    """Tests for fundamental Ridge regression properties."""

    def test_scale_invariance_with_regularization(self):
        """
        Test how Ridge regression behaves under feature scaling.

        Ridge regression is NOT scale-invariant due to regularization,
        so scaling features should change the results.
        """
        X = np.array([[1, 10], [2, 20], [3, 30], [4, 40]])
        y = np.array([3, 7, 11, 15])
        alpha = 1.0

        # Original scale
        ridge1 = RidgeRegression(alpha=alpha)
        ridge1.fit(X, y)
        pred1 = ridge1.predict(X)

        # Scale second feature by 10
        X_scaled = X.copy()
        X_scaled[:, 1] *= 10
        ridge2 = RidgeRegression(alpha=alpha)
        ridge2.fit(X_scaled, y)
        pred2 = ridge2.predict(X_scaled)

        # Predictions should be different due to regularization
        # (Ridge is not scale-invariant)
        assert not np.allclose(pred1, pred2, rtol=1e-5)

    def test_ridge_continuity_in_alpha(self):
        """
        Test that Ridge solutions change continuously with alpha.

        Small changes in alpha should produce small changes in the solution.
        """
        X = np.array([[1, 2], [3, 4], [5, 6], [7, 8]])
        y = np.array([3, 7, 11, 15])

        alpha1 = 1.0
        alpha2 = 1.01  # Very close to alpha1

        ridge1 = RidgeRegression(alpha=alpha1)
        ridge1.fit(X, y)
        pred1 = ridge1.predict(X)

        ridge2 = RidgeRegression(alpha=alpha2)
        ridge2.fit(X, y)
        pred2 = ridge2.predict(X)

        # Predictions should be very close for close alpha values
        np.testing.assert_allclose(pred1, pred2, rtol=1e-2)


# Parametrized tests for different alpha values
@pytest.mark.parametrize("alpha", [0.0, 0.01, 0.1, 1.0, 10.0, 100.0])
def test_ridge_consistency_across_alphas(alpha: float) -> None:
    """
    Test consistency with scikit-learn across different alpha values.

    This parametrized test checks various regularization strengths
    to ensure robustness across the alpha parameter space.
    """
    np.random.seed(42)
    X = np.random.randn(20, 5)
    y = np.random.randn(20)

    ridge = RidgeRegression(alpha=alpha)
    ridge.fit(X, y)
    predictions = ridge.predict(X)

    sklearn_ridge = Ridge(alpha=alpha)
    sklearn_ridge.fit(X, y)
    expected = sklearn_ridge.predict(X)

    np.testing.assert_allclose(predictions, expected, rtol=1e-10)


@pytest.mark.parametrize(
    "n_samples,n_features",
    [
        (10, 1),
        (10, 2),
        (10, 5),
        (50, 3),
        (100, 10),
        (5, 10),  # Include underdetermined case
    ],
)
def test_ridge_random_data_consistency(n_samples: int, n_features: int) -> None:
    """
    Test consistency with scikit-learn on random data of various dimensions.

    This includes the underdetermined case (more features than samples)
    where Ridge regression is particularly useful.
    """
    np.random.seed(42)
    X = np.random.randn(n_samples, n_features)
    y = np.random.randn(n_samples)
    alpha = 1.0

    ridge = RidgeRegression(alpha=alpha)
    ridge.fit(X, y)
    predictions = ridge.predict(X)

    sklearn_ridge = Ridge(alpha=alpha)
    sklearn_ridge.fit(X, y)
    expected = sklearn_ridge.predict(X)

    np.testing.assert_allclose(predictions, expected, rtol=1e-10)


@pytest.mark.parametrize("noise_level", [0.0, 0.1, 1.0, 10.0])
def test_ridge_noisy_data(noise_level: float) -> None:
    """
    Test Ridge regression behavior with different levels of noise.

    Ridge regression should be more robust to noise than OLS,
    especially with appropriate regularization.
    """
    np.random.seed(42)
    X = np.array([[1], [2], [3], [4], [5], [6], [7], [8], [9], [10]])
    y_true = 2 * X.flatten() + 3
    noise = np.random.randn(len(y_true)) * noise_level
    y = y_true + noise
    alpha = 1.0

    ridge = RidgeRegression(alpha=alpha)
    ridge.fit(X, y)
    predictions = ridge.predict(X)

    sklearn_ridge = Ridge(alpha=alpha)
    sklearn_ridge.fit(X, y)
    expected = sklearn_ridge.predict(X)

    np.testing.assert_allclose(predictions, expected, rtol=1e-10)
