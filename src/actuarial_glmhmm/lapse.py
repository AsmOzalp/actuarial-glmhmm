"""Lagged pooled logistic lapse regression."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class LapseLogit:
    """Predictive discrete-time pooled logit; caller builds at-risk/lagged data."""
    def __init__(self, ridge=1e-5, max_iter=500):
        self.ridge, self.max_iter = ridge, max_iter

    def fit(self, X, lapse):
        x, y = np.asarray(X, float), np.asarray(lapse, float)
        if x.ndim != 2 or y.shape != (len(x),) or not len(y):
            raise ValueError("X and lapse shapes do not match")
        if np.any(~np.isfinite(x)) or not np.all(np.isin(y, [0, 1])):
            raise ValueError("X must be finite and lapse binary")
        penalty = np.ones(x.shape[1]); penalty[0] = 0
        def objective(beta):
            eta = x @ beta
            return np.logaddexp(0, eta).sum() - y @ eta + .5 * self.ridge * np.dot(penalty * beta, beta)
        result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", options={"maxiter": self.max_iter})
        if not np.isfinite(result.fun):
            raise RuntimeError("logistic optimization failed")
        self.coef_ = result.x
        return self

    def predict_proba(self, X):
        if not hasattr(self, "coef_"):
            raise RuntimeError("fit must be called first")
        x = np.asarray(X, float)
        if x.ndim != 2 or x.shape[1] != len(self.coef_):
            raise ValueError("X has incompatible dimensions")
        return expit(x @ self.coef_)


def lagged_design(static_covariates, observed_cost, estimated_reserve=None):
    """Append log1p features from values already aligned to t-1; no shifting."""
    x, c = np.asarray(static_covariates, float), np.asarray(observed_cost, float)
    if x.ndim != 2 or c.shape != (len(x),) or np.any(~np.isfinite(x)) or np.any(~np.isfinite(c)) or np.any(c < 0):
        raise ValueError("invalid static covariates or cost")
    parts = [x, np.log1p(c)[:, None]]
    if estimated_reserve is not None:
        r = np.asarray(estimated_reserve, float)
        if r.shape != c.shape or np.any(~np.isfinite(r)) or np.any(r < 0):
            raise ValueError("reserve must be finite, nonnegative, and match rows")
        parts.append(np.log1p(r)[:, None])
    return np.column_stack(parts)
