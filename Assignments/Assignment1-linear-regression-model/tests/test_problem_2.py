"""
Test suite for problem 2.
"""

from src.problem_1 import LinearRegression
from src.problem_2 import RidgeRegression


def test_hello():
    """Dummy test."""
    rr = RidgeRegression(alpha=0)  # noqa
    lr = LinearRegression()  # noqa
    assert 1 == 1
