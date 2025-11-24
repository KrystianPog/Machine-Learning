"""
Tests for K-Fold Cross-Validation implementation.
Run with: pytest tests/test_cross_validator.py -v
"""

import pytest
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold as SklearnKFold
from sklearn.model_selection import cross_val_score as sklearn_cross_val_score

from src.cross_validator import KFoldCV


class TestKFoldCVInit:
    """Tests for __init__ method."""
    
    def test_default_parameters(self):
        """Test initialization with default parameters."""
        cv = KFoldCV()
        assert cv.n_splits == 5
        assert cv.shuffle == True
        assert cv.random_state is None
    
    def test_custom_parameters(self):
        """Test initialization with custom parameters."""
        cv = KFoldCV(n_splits=10, shuffle=False, random_state=42)
        assert cv.n_splits == 10
        assert cv.shuffle == False
        assert cv.random_state == 42
    
    def test_invalid_n_splits(self):
        """Test that n_splits < 2 raises error."""
        with pytest.raises(ValueError):
            cv = KFoldCV(n_splits=1)


class TestKFoldCVSplit:
    """Tests for split method."""
    
    def test_split_returns_generator(self):
        """Test that split returns a generator."""
        cv = KFoldCV(n_splits=5, shuffle=False)
        X = np.random.randn(100, 10)
        splits = cv.split(X)
        # Should be able to iterate
        train_idx, val_idx = next(splits)
        assert isinstance(train_idx, np.ndarray)
        assert isinstance(val_idx, np.ndarray)
    
    def test_split_correct_number_of_folds(self):
        """Test that split generates correct number of folds."""
        cv = KFoldCV(n_splits=5, shuffle=False)
        X = np.random.randn(100, 10)
        splits = list(cv.split(X))
        assert len(splits) == 5
    
    def test_split_fold_sizes(self):
        """Test that fold sizes are approximately equal."""
        cv = KFoldCV(n_splits=5, shuffle=False)
        X = np.random.randn(100, 10)
        
        fold_sizes = []
        for train_idx, val_idx in cv.split(X):
            fold_sizes.append(len(val_idx))
        
        # For 100 samples and 5 folds, each fold should have 20 samples
        assert all(size == 20 for size in fold_sizes)
    
    def test_split_uneven_folds(self):
        """Test splitting when samples don't divide evenly."""
        cv = KFoldCV(n_splits=3, shuffle=False)
        X = np.random.randn(10, 5)  # 10 samples, 3 folds -> sizes: 4, 3, 3
        
        fold_sizes = []
        for train_idx, val_idx in cv.split(X):
            fold_sizes.append(len(val_idx))
        
        # First fold should be larger
        assert fold_sizes == [4, 3, 3]
    
    def test_split_no_overlap(self):
        """Test that training and validation sets don't overlap."""
        cv = KFoldCV(n_splits=5, shuffle=False)
        X = np.random.randn(100, 10)
        
        for train_idx, val_idx in cv.split(X):
            # No indices should appear in both sets
            assert len(np.intersect1d(train_idx, val_idx)) == 0
    
    def test_split_all_indices_used(self):
        """Test that all indices appear exactly once in validation."""
        cv = KFoldCV(n_splits=5, shuffle=False)
        X = np.random.randn(100, 10)
        
        all_val_indices = []
        for train_idx, val_idx in cv.split(X):
            all_val_indices.extend(val_idx)
        
        # Should have all indices from 0 to 99
        assert sorted(all_val_indices) == list(range(100))
    
    def test_split_with_shuffle(self):
        """Test that shuffle=True produces different splits."""
        cv1 = KFoldCV(n_splits=5, shuffle=False)
        cv2 = KFoldCV(n_splits=5, shuffle=True, random_state=42)
        X = np.random.randn(100, 10)
        
        splits1 = list(cv1.split(X))
        splits2 = list(cv2.split(X))
        
        # At least one fold should be different
        same_splits = all(
            np.array_equal(s1[1], s2[1]) 
            for s1, s2 in zip(splits1, splits2)
        )
        assert not same_splits
    
    def test_split_random_state_reproducibility(self):
        """Test that same random_state produces same splits."""
        cv1 = KFoldCV(n_splits=5, shuffle=True, random_state=42)
        cv2 = KFoldCV(n_splits=5, shuffle=True, random_state=42)
        X = np.random.randn(100, 10)
        
        splits1 = list(cv1.split(X))
        splits2 = list(cv2.split(X))
        
        # All folds should be identical
        for (train1, val1), (train2, val2) in zip(splits1, splits2):
            assert np.array_equal(train1, train2)
            assert np.array_equal(val1, val2)
    
    def test_split_train_size(self):
        """Test that training set has (K-1)/K of the data."""
        cv = KFoldCV(n_splits=5, shuffle=False)
        X = np.random.randn(100, 10)
        
        for train_idx, val_idx in cv.split(X):
            # Training set should have 80 samples (4/5 of 100)
            assert len(train_idx) == 80
            assert len(val_idx) == 20


class TestKFoldCVCrossValScore:
    """Tests for cross_val_score method."""
    
    def test_cross_val_score_returns_array(self):
        """Test that cross_val_score returns numpy array."""
        cv = KFoldCV(n_splits=5, shuffle=False, random_state=42)
        X = np.random.randn(100, 10)
        y = np.random.randn(100)
        model = LinearRegression()
        
        scores = cv.cross_val_score(model, X, y)
        assert isinstance(scores, np.ndarray)
        assert len(scores) == 5
    
    def test_cross_val_score_correct_length(self):
        """Test that we get one score per fold."""
        cv = KFoldCV(n_splits=3, shuffle=False)
        X = np.random.randn(100, 10)
        y = np.random.randn(100)
        model = LinearRegression()
        
        scores = cv.cross_val_score(model, X, y)
        assert len(scores) == 3
    
    def test_cross_val_score_r2(self):
        """Test cross_val_score with R² scoring."""
        cv = KFoldCV(n_splits=5, shuffle=False, random_state=42)
        X = np.random.randn(100, 10)
        y = X[:, 0] * 2 + X[:, 1] * 3 + np.random.randn(100) * 0.1
        model = LinearRegression()
        
        scores = cv.cross_val_score(model, X, y, scoring='r2')
        # Should have good fit with low noise
        assert np.mean(scores) > 0.9
    
    def test_cross_val_score_mse(self):
        """Test cross_val_score with MSE scoring."""
        cv = KFoldCV(n_splits=5, shuffle=False, random_state=42)
        X = np.random.randn(100, 10)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.1
        model = LinearRegression()
        
        scores = cv.cross_val_score(model, X, y, scoring='mse')
        # MSE is negated, so scores should be negative
        assert all(score < 0 for score in scores)
    
    def test_cross_val_score_mae(self):
        """Test cross_val_score with MAE scoring."""
        cv = KFoldCV(n_splits=5, shuffle=False, random_state=42)
        X = np.random.randn(100, 10)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.1
        model = LinearRegression()
        
        scores = cv.cross_val_score(model, X, y, scoring='mae')
        # MAE is negated, so scores should be negative
        assert all(score < 0 for score in scores)
    
    def test_cross_val_score_vs_sklearn(self):
        """Test that our implementation matches sklearn."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = X[:, 0] * 2 + X[:, 1] * 3 + np.random.randn(100)
        model = LinearRegression()
        
        # Our implementation
        cv_ours = KFoldCV(n_splits=5, shuffle=False)
        scores_ours = cv_ours.cross_val_score(model, X, y, scoring='r2')
        
        # Sklearn implementation
        cv_sklearn = SklearnKFold(n_splits=5, shuffle=False)
        scores_sklearn = sklearn_cross_val_score(
            LinearRegression(), X, y, cv=cv_sklearn, scoring='r2'
        )
        
        # Should be very close (allowing for numerical differences)
        np.testing.assert_array_almost_equal(scores_ours, scores_sklearn, decimal=10)
    
    def test_cross_val_score_with_shuffle(self):
        """Test cross_val_score with shuffled data."""
        cv = KFoldCV(n_splits=5, shuffle=True, random_state=42)
        X = np.random.randn(100, 10)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.1
        model = LinearRegression()
        
        scores = cv.cross_val_score(model, X, y)
        # Should still get reasonable scores
        assert np.mean(scores) > 0.8


class TestKFoldCVEdgeCases:
    """Tests for edge cases."""
    
    def test_small_dataset(self):
        """Test with very small dataset."""
        cv = KFoldCV(n_splits=3, shuffle=False)
        X = np.random.randn(9, 5)
        y = np.random.randn(9)
        model = LinearRegression()
        
        scores = cv.cross_val_score(model, X, y)
        assert len(scores) == 3
    
    def test_single_feature(self):
        """Test with single feature."""
        cv = KFoldCV(n_splits=5, shuffle=False)
        X = np.random.randn(100, 1)
        y = X[:, 0] * 2 + np.random.randn(100) * 0.1
        model = LinearRegression()
        
        scores = cv.cross_val_score(model, X, y)
        assert len(scores) == 5
        assert np.mean(scores) > 0.5
    
    def test_perfect_prediction(self):
        """Test with perfect linear relationship."""
        cv = KFoldCV(n_splits=5, shuffle=False)
        X = np.random.randn(100, 5)
        y = X[:, 0] * 2 + X[:, 1] * 3  # No noise
        model = LinearRegression()
        
        scores = cv.cross_val_score(model, X, y, scoring='r2')
        # Should get R² ≈ 1.0
        assert all(score > 0.99 for score in scores)
