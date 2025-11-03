"""Linear Regression implementation using closed-form solution."""


class LinearRegression:
    """
    Linear Regression using Ordinary Least Squares (OLS).

    Implements Equation 3.4 from "The Elements of Statistical Learning":
    θ = (X^T X)^(-1) X^T y

    Attributes:
        theta: Coefficient vector including intercept as first element.
    """

    def fit(self, X, y):
        # Fit the linear regression model using the closed-form solution.
        return NotImplementedError("Method not implemented.")

    def predict(self, X):
        # Compute predictions and return: y_pred = X * theta
        return NotImplementedError("Method is not implemented.")
