"""Tweedie compound Poisson-Gamma log density and weighted GLM prototype."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp


def tweedie_logpdf(y, mu, dispersion, power, *, max_terms=10000):
    """Evaluate Tweedie log density/mass via a finite Poisson-Gamma series.

    The positive-value series window is centered on the Poisson mean. This
    simple implementation is for small reference cases only and has not been
    validated for broad parameter ranges or tail probabilities. Use an
    independently validated implementation for scientific/production work.
    """
    yy, mm = np.broadcast_arrays(np.asarray(y, float), np.asarray(mu, float))
    if np.any(~np.isfinite(yy)) or np.any(yy < 0) or np.any(~np.isfinite(mm)) or np.any(mm <= 0):
        raise ValueError("y must be finite/nonnegative and mu finite/positive")
    if not np.isfinite(dispersion) or dispersion <= 0 or not 1 < power < 2:
        raise ValueError("dispersion must be positive and power in (1,2)")
    lam = mm ** (2 - power) / (dispersion * (2 - power))
    alpha = (2 - power) / (power - 1)
    theta = dispersion * (power - 1) * mm ** (power - 1)
    out = np.empty(yy.shape)
    zero = yy == 0
    out[zero] = -lam[zero]
    for idx in zip(*np.where(~zero)):
        yv, lv, tv = float(yy[idx]), float(lam[idx]), float(theta[idx])
        lo = max(1, int(max(0.0, lv - 12 * np.sqrt(lv + 1))))
        hi = int(lv + 12 * np.sqrt(lv + 1) + 20)
        if hi - lo + 1 > max_terms:
            raise RuntimeError("series exceeds max_terms; use a validated alternative")
        j = np.arange(lo, hi + 1, dtype=float)
        shape = j * alpha
        terms = (-lv + j * np.log(lv) - gammaln(j + 1) + (shape - 1) * np.log(yv)
                 - yv / tv - gammaln(shape) - shape * np.log(tv))
        out[idx] = logsumexp(terms)
    return out


def fit_tweedie_glm(X, y, weights, *, dispersion, power, ridge=1e-6, start=None, max_iter=300):
    """Penalized log-link weighted likelihood with fixed power/dispersion."""
    x, yy, w = np.asarray(X, float), np.asarray(y, float), np.asarray(weights, float)
    if x.ndim != 2 or yy.shape != (len(x),) or w.shape != yy.shape:
        raise ValueError("incompatible X, y, weights shapes")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(yy)) or np.any(yy < 0):
        raise ValueError("X/y must be finite and y nonnegative")
    if np.any(~np.isfinite(w)) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be finite, nonnegative, with positive sum")
    beta0 = np.zeros(x.shape[1]) if start is None else np.asarray(start, float)
    if beta0.shape != (x.shape[1],):
        raise ValueError("start has incompatible shape")
    penalty = np.ones(beta0.size); penalty[0] = 0
    def objective(beta):
        mu = np.exp(np.clip(x @ beta, -30, 30))
        return float(-np.dot(w, tweedie_logpdf(yy, mu, dispersion, power))
                     + 0.5 * ridge * np.dot(penalty * beta, beta))
    result = minimize(objective, beta0, method="L-BFGS-B", options={"maxiter": max_iter})
    if not np.isfinite(result.fun):
        raise RuntimeError(f"Tweedie optimization failed: {result.message}")
    return result.x
