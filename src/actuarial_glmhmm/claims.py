"""Experimental claims HMM with a terminal closure destination."""

import numpy as np
from .emissions import fit_tweedie_glm, tweedie_logpdf
from .hmm import forward_backward


class TweedieGLMHMM:
    """Limited K-state estimator with homogeneous active and closure transitions.

    Assumes a uniform initial distribution, common fixed Tweedie power and
    dispersion, conditional independence given state, and non-informative
    right censoring. A closed claim contributes its terminal transition after
    the last payment observation. This is a prototype, not publication-validated.
    """
    def __init__(self, n_states=2, *, power=1.5, dispersion=1.0, ridge=1e-4,
                 max_iter=100, tol=1e-5, random_state=0):
        if n_states < 1 or not 1 < power < 2 or dispersion <= 0:
            raise ValueError("invalid state count, power or dispersion")
        self.n_states, self.power, self.dispersion = n_states, power, dispersion
        self.ridge, self.max_iter, self.tol = ridge, max_iter, tol
        self.random_state = random_state
        self.is_fitted_ = False

    def _expectation(self, ys, xs, closed):
        log_initial = np.full(self.n_states, -np.log(self.n_states))
        active = self.transition_[:, :self.n_states]
        gammas, xis, total = [], [], 0.0
        for y, x, is_closed in zip(ys, xs, closed):
            emission = np.column_stack([tweedie_logpdf(y, np.exp(np.clip(x @ self.coef_[s], -30, 30)),
                                  self.dispersion, self.power) for s in range(self.n_states)])
            if is_closed:
                emission[-1] += np.log(self.transition_[:, -1])
            result = forward_backward(log_initial, np.log(active), emission,
                                      stochastic_transitions=False)
            gammas.append(result.state_probabilities); xis.append(result.transition_probabilities)
            total += result.log_likelihood
        return gammas, xis, float(total)

    def fit(self, y, X, *, closed=None):
        ys, xs = [np.asarray(v, float) for v in y], [np.asarray(v, float) for v in X]
        if not ys or len(ys) != len(xs):
            raise ValueError("y and X must be non-empty matching claim sequences")
        p = xs[0].shape[1] if xs[0].ndim == 2 else 0
        if p == 0:
            raise ValueError("each X must be a matrix with at least one column")
        for yy, xx in zip(ys, xs):
            if yy.ndim != 1 or yy.size == 0 or xx.shape != (yy.size, p):
                raise ValueError("each claim requires non-empty y(T,) and X(T,p)")
        closed = np.zeros(len(ys), bool) if closed is None else np.asarray(closed, bool)
        if closed.shape != (len(ys),):
            raise ValueError("closed must contain one value per claim")
        rng = np.random.default_rng(self.random_state)
        self.coef_ = np.zeros((self.n_states, p))
        self.coef_[:, 0] = np.log(max(float(np.concatenate(ys).mean()), 1e-4))
        self.coef_ += rng.normal(0, .01, self.coef_.shape)
        self.transition_ = np.full((self.n_states, self.n_states + 1), 1 / (self.n_states + 1))
        self.log_likelihood_history_ = []
        for _ in range(self.max_iter):
            gamma, xi, ll = self._expectation(ys, xs, closed)
            self.log_likelihood_history_.append(ll)
            counts = np.zeros_like(self.transition_)
            for i, (g, xip) in enumerate(zip(gamma, xi)):
                counts[:, :self.n_states] += xip.sum(axis=0)
                if closed[i]:
                    counts[:, -1] += g[-1]
            counts += 1e-8
            self.transition_ = counts / counts.sum(axis=1, keepdims=True)
            all_x, all_y = np.concatenate(xs), np.concatenate(ys)
            for state in range(self.n_states):
                weights = np.concatenate([g[:, state] for g in gamma])
                self.coef_[state] = fit_tweedie_glm(all_x, all_y, weights,
                    dispersion=self.dispersion, power=self.power, ridge=self.ridge, start=self.coef_[state])
            _, _, new_ll = self._expectation(ys, xs, closed)
            if abs(new_ll - ll) <= self.tol * (1 + abs(ll)):
                self.log_likelihood_history_.append(new_ll); break
        self.is_fitted_ = True
        return self

    def predict_proba(self, y, X, *, closed=False):
        if not self.is_fitted_:
            raise RuntimeError("fit must be called first")
        yy, xx = np.asarray(y, float), np.asarray(X, float)
        if yy.ndim != 1 or yy.size == 0 or xx.shape != (yy.size, self.coef_.shape[1]):
            raise ValueError("y and X shapes are incompatible")
        emission = np.column_stack([tweedie_logpdf(yy, np.exp(np.clip(xx @ self.coef_[s], -30, 30)),
                                  self.dispersion, self.power) for s in range(self.n_states)])
        if closed:
            emission[-1] += np.log(self.transition_[:, -1])
        return forward_backward(np.full(self.n_states, -np.log(self.n_states)),
            np.log(self.transition_[:, :self.n_states]), emission,
            stochastic_transitions=False).state_probabilities
