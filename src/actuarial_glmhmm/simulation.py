"""Reproducible toy DGPs for testing code paths, not portfolio representation."""

import numpy as np
from scipy.special import expit


def simulate_lapse_dgp(X, cost, reserve, *, beta, cost_effect=0., reserve_effect=0., intercept=-1.2, seed=None):
    x, c, r, b = map(lambda z: np.asarray(z, float), (X, cost, reserve, beta))
    if x.ndim != 2 or x.shape[1] != b.size or c.shape != (len(x),) or r.shape != c.shape:
        raise ValueError("incompatible DGP inputs")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(c)) or np.any(~np.isfinite(r)) or np.any(c < 0) or np.any(r < 0):
        raise ValueError("DGP inputs must be finite and costs/reserves nonnegative")
    prob = expit(intercept + x @ b + cost_effect*np.log1p(c) + reserve_effect*np.log1p(r))
    return np.random.default_rng(seed).binomial(1, prob), prob
