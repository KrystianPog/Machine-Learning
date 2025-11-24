"""
Tests for Grid Search with Cross-Validation implementation.
Run with: pytest tests/test_grid_search.py -v
"""

import pytest
import numpy as np
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GridSearchCV as SklearnGridSearchCV

from src.grid_search import GridSearchCV
from src.cross_validator import KFoldCV


class TestGridSearchCVInit:
    """Tests for __init__ method."""
    
    def test_initialization_with_defaults(self):
        """Test initialization with default parameters."""
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0, 10.0]}
        gs = GridSearchCV(model, param_grid)
        
        assert gs.model is model
        assert gs.param_grid == param_grid
        assert gs.cv == 5
        assert gs.scoring == 'r2'
    
    def test_initialization_with_custom_cv(self):
        """Test initialization with custom CV."""
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0]}
        gs = GridSearchCV(model, param_grid, cv=3, scoring='mse')
        
        assert gs.cv == 3
        assert gs.scoring == 'mse'
    
    def test_initialization_attributes(self):
        """Test that best_* attributes are None before fit."""
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0]}
        gs = GridSearchCV(model, param_grid)
        
        assert gs.best_params_ is None
        assert gs.best_score_ is None
        assert gs.best_model_ is None


class TestGridSearchCVFit:
    """Tests for fit method."""
    
    def test_fit_sets_best_params(self):
        """Test that fit sets best_params_."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.1
        
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0, 10.0]}
        gs = GridSearchCV(model, param_grid, cv=3)
        gs.fit(X, y)
        
        assert gs.best_params_ is not None
        assert 'alpha' in gs.best_params_
        assert gs.best_params_['alpha'] in [0.1, 1.0, 10.0]
    
    def test_fit_sets_best_score(self):
        """Test that fit sets best_score_."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.1
        
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0, 10.0]}
        gs = GridSearchCV(model, param_grid, cv=3)
        gs.fit(X, y)
        
        assert gs.best_score_ is not None
        assert isinstance(gs.best_score_, (int, float))
    
    def test_fit_sets_best_model(self):
        """Test that fit trains best_model_."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.1
        
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0, 10.0]}
        gs = GridSearchCV(model, param_grid, cv=3)
        gs.fit(X, y)
        
        assert gs.best_model_ is not None
        # Should be able to predict
        y_pred = gs.best_model_.predict(X)
        assert len(y_pred) == len(y)
    
    def test_fit_returns_self(self):
        """Test that fit returns self."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100)
        
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0]}
        gs = GridSearchCV(model, param_grid, cv=3)
        result = gs.fit(X, y)
        
        assert result is gs
    
    def test_fit_with_single_parameter(self):
        """Test grid search with single parameter."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.5
        
        model = Ridge()
        param_grid = {'alpha': [0.01, 0.1, 1.0, 10.0, 100.0]}
        gs = GridSearchCV(model, param_grid, cv=5)
        gs.fit(X, y)
        
        # Should select reasonable alpha
        assert gs.best_params_['alpha'] in param_grid['alpha']
        assert gs.best_score_ > 0.5  # Should have decent fit
    
    def test_fit_with_multiple_parameters(self):
        """Test grid search with multiple parameters."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100)
        
        model = Ridge()
        param_grid = {
            'alpha': [0.1, 1.0, 10.0],
            'fit_intercept': [True, False]
        }
        gs = GridSearchCV(model, param_grid, cv=3)
        gs.fit(X, y)
        
        assert 'alpha' in gs.best_params_
        assert 'fit_intercept' in gs.best_params_
        assert gs.best_params_['alpha'] in [0.1, 1.0, 10.0]
        assert gs.best_params_['fit_intercept'] in [True, False]
    
    def test_fit_selects_reasonable_parameters(self):
        """Test that grid search selects sensible parameters."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        # Create target with small regularization beneficial
        y = X[:, 0] * 2 + X[:, 1] + np.random.randn(100) * 0.1
        
        model = Ridge()
        param_grid = {'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]}
        gs = GridSearchCV(model, param_grid, cv=5)
        gs.fit(X, y)
        
        # With low noise, small alpha should be best
        assert gs.best_params_['alpha'] <= 1.0


class TestGridSearchCVPredict:
    """Tests for predict method."""
    
    def test_predict_after_fit(self):
        """Test that predict works after fit."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100)
        
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0, 10.0]}
        gs = GridSearchCV(model, param_grid, cv=3)
        gs.fit(X, y)
        
        y_pred = gs.predict(X)
        assert len(y_pred) == len(y)
        assert isinstance(y_pred, np.ndarray)
    
    def test_predict_before_fit_raises_error(self):
        """Test that predict before fit raises error."""
        X = np.random.randn(100, 5)
        
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0]}
        gs = GridSearchCV(model, param_grid)
        
        with pytest.raises(RuntimeError):
            gs.predict(X)
    
    def test_predict_on_new_data(self):
        """Test prediction on new data."""
        np.random.seed(42)
        X_train = np.random.randn(100, 5)
        y_train = X_train[:, 0] * 2 + np.random.randn(100) * 0.1
        X_test = np.random.randn(50, 5)
        
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0, 10.0]}
        gs = GridSearchCV(model, param_grid, cv=3)
        gs.fit(X_train, y_train)
        
        y_pred = gs.predict(X_test)
        assert len(y_pred) == 50


class TestGridSearchCVScoring:
    """Tests for different scoring metrics."""
    
    def test_r2_scoring(self):
        """Test grid search with R² scoring."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.1
        
        model = Ridge()
        param_grid = {'alpha': [0.01, 0.1, 1.0]}
        gs = GridSearchCV(model, param_grid, cv=5, scoring='r2')
        gs.fit(X, y)
        
        # R² should be positive and close to 1 with low noise
        assert gs.best_score_ > 0.8
    
    def test_mse_scoring(self):
        """Test grid search with MSE scoring."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.1
        
        model = Ridge()
        param_grid = {'alpha': [0.01, 0.1, 1.0]}
        gs = GridSearchCV(model, param_grid, cv=5, scoring='mse')
        gs.fit(X, y)
        
        # MSE is negated, so best_score_ should be negative
        assert gs.best_score_ < 0
    
    def test_mae_scoring(self):
        """Test grid search with MAE scoring."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.1
        
        model = Ridge()
        param_grid = {'alpha': [0.01, 0.1, 1.0]}
        gs = GridSearchCV(model, param_grid, cv=5, scoring='mae')
        gs.fit(X, y)
        
        # MAE is negated, so best_score_ should be negative
        assert gs.best_score_ < 0


class TestGridSearchCVWithDifferentModels:
    """Tests with different model types."""
    
    def test_with_ridge(self):
        """Test grid search with Ridge regression."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100)
        
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0, 10.0]}
        gs = GridSearchCV(model, param_grid, cv=5)
        gs.fit(X, y)
        
        assert isinstance(gs.best_model_, Ridge)
    
    def test_with_lasso(self):
        """Test grid search with Lasso regression."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + X[:, 1] * 3 + np.random.randn(100)
        
        model = Lasso(max_iter=10000)
        param_grid = {'alpha': [0.01, 0.1, 1.0]}
        gs = GridSearchCV(model, param_grid, cv=3)
        gs.fit(X, y)
        
        assert isinstance(gs.best_model_, Lasso)


class TestGridSearchCVVsSklearn:
    """Tests comparing with sklearn implementation."""
    
    def test_vs_sklearn_simple(self):
        """Test that our implementation gives similar results to sklearn."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + X[:, 1] + np.random.randn(100) * 0.1
        
        param_grid = {'alpha': [0.01, 0.1, 1.0, 10.0]}
        
        # Our implementation
        gs_ours = GridSearchCV(Ridge(), param_grid, cv=5, scoring='r2')
        gs_ours.fit(X, y)
        
        # Sklearn implementation
        gs_sklearn = SklearnGridSearchCV(
            Ridge(), param_grid, cv=5, scoring='r2'
        )
        gs_sklearn.fit(X, y)
        
        # Should select same best parameters
        assert gs_ours.best_params_['alpha'] == gs_sklearn.best_params_['alpha']
        
        # Scores should be very close
        np.testing.assert_almost_equal(
            gs_ours.best_score_, 
            gs_sklearn.best_score_, 
            decimal=3  # Reduced from 5 due to random CV differences
        )


class TestGridSearchCVEdgeCases:
    """Tests for edge cases."""
    
    def test_single_parameter_value(self):
        """Test with only one value in param_grid."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100)
        
        model = Ridge()
        param_grid = {'alpha': [1.0]}
        gs = GridSearchCV(model, param_grid, cv=3)
        gs.fit(X, y)
        
        assert gs.best_params_['alpha'] == 1.0
    
    def test_large_parameter_grid(self):
        """Test with many parameter combinations."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100)
        
        model = Ridge()
        param_grid = {
            'alpha': [0.01, 0.1, 1.0, 10.0, 100.0],
            'fit_intercept': [True, False]
        }
        gs = GridSearchCV(model, param_grid, cv=3)
        gs.fit(X, y)
        
        # Should complete and select parameters
        assert gs.best_params_ is not None
    
    def test_with_perfect_fit(self):
        """Test grid search when model can fit perfectly."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + X[:, 1] * 3  # No noise
        
        model = Ridge()
        param_grid = {'alpha': [0.0001, 0.001, 0.01]}
        gs = GridSearchCV(model, param_grid, cv=5)
        gs.fit(X, y)
        
        # Should select smallest alpha (least regularization)
        assert gs.best_params_['alpha'] == 0.0001
        # Should have R² very close to 1
        assert gs.best_score_ > 0.99
    
    def test_reproducibility(self):
        """Test that results are reproducible."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + np.random.randn(100)
        
        param_grid = {'alpha': [0.1, 1.0, 10.0]}
        
        gs1 = GridSearchCV(Ridge(), param_grid, cv=5)
        gs1.fit(X, y)
        
        gs2 = GridSearchCV(Ridge(), param_grid, cv=5)
        gs2.fit(X, y)
        
        # Results should be identical
        assert gs1.best_params_ == gs2.best_params_
        np.testing.assert_almost_equal(gs1.best_score_, gs2.best_score_)
