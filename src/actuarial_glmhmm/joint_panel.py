"""Motor-only joint panel HMM implementation."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, gammaln, logsumexp


class JointPanelGLMHMM:
    """Joint Poisson frequency and lapse model with source-state transitions.

    This is an experimental panel estimator.  No claim/count outcome or future
    lapse target is used to construct a feature from a future period.
    """

    def __init__(
        self,
        n_states: int = 2,
        max_iter: int = 100,
        tol: float = 1e-6,
        ridge: float = 1e-3,
        random_state: int = 42,
    ):
        if n_states < 2:
            raise ValueError("n_states must be at least 2")
        self.n_states = n_states
        self.max_iter = max_iter
        self.tol = tol
        self.ridge = ridge
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)

    def _validate_fit_arrays(self, X, y_claims, Z, y_lapse, valid_mask, lapse_mask):
        X = np.asarray(X, dtype=float)
        y_claims = np.asarray(y_claims, dtype=float)
        Z = np.asarray(Z, dtype=float)
        y_lapse = np.asarray(y_lapse, dtype=float)
        valid_mask = np.asarray(valid_mask, dtype=bool)
        lapse_mask = np.asarray(lapse_mask, dtype=bool)

        if X.ndim != 3 or Z.ndim != 3:
            raise ValueError("X and Z must be rank-3 tensors")
        if X.shape[:2] != y_claims.shape:
            raise ValueError("X and y_claims have incompatible panel shapes")
        if Z.shape[:2] != y_lapse.shape:
            raise ValueError("Z and y_lapse have incompatible panel shapes")
        if y_claims.shape != valid_mask.shape or y_lapse.shape != lapse_mask.shape:
            raise ValueError("masks must match panel outcomes")
        if y_claims.shape != y_lapse.shape:
            raise ValueError("claim and lapse panels must have matching shapes")
        if np.any(~np.isfinite(X)) or np.any(~np.isfinite(Z)):
            raise ValueError("X and Z must contain finite values")
        if np.any(y_claims[valid_mask] < 0):
            raise ValueError("NClaims1 must be nonnegative")
        if np.any(~np.isin(y_lapse[lapse_mask], [0.0, 1.0])):
            raise ValueError("lapse targets must be binary")
        return X, y_claims, Z, y_lapse, valid_mask, lapse_mask

    def fit(self, X, y_claims, Z, y_lapse, valid_mask, lapse_mask):
        X, y_claims, Z, y_lapse, valid_mask, lapse_mask = self._validate_fit_arrays(
            X, y_claims, Z, y_lapse, valid_mask, lapse_mask
        )
        N, T, p_x = X.shape
        p_z = Z.shape[2]
        K = self.n_states

        self.pi_ = np.full(K, 1.0 / K)
        self.beta_ = self.rng.normal(0.0, 0.05, (K, p_x))
        self.gamma_ = self.rng.normal(0.0, 0.05, (K, p_z))

        # Symmetry-breaking intercepts and a common persistent transition matrix.
        self.beta_[:, 0] += np.linspace(-0.5, 0.5, K)
        self.gamma_[:, 0] += np.linspace(-0.25, 0.25, K)
        self.transition_ = np.full((K, K), 1.0 / K)

        valid_i, valid_t = np.where(valid_mask)
        lapse_i, lapse_t = np.where(lapse_mask)
        Xv = X[valid_i, valid_t]
        yv = y_claims[valid_i, valid_t]
        Zl = Z[lapse_i, lapse_t]
        yl = y_lapse[lapse_i, lapse_t]

        def emission_for_state(state):
            eta_claim = np.clip(X @ self.beta_[state], -30.0, 30.0)
            log_pois = y_claims * eta_claim - np.exp(eta_claim) - gammaln(y_claims + 1.0)

            eta_lapse = np.clip(Z @ self.gamma_[state], -30.0, 30.0)
            log_lapse = y_lapse * eta_lapse - np.logaddexp(0.0, eta_lapse)

            log_joint = log_pois + np.where(lapse_mask, log_lapse, 0.0)
            return np.where(valid_mask, log_joint, 0.0)

        self.log_likelihood_history_ = []

        for iteration in range(self.max_iter):
            log_emissions = np.stack([emission_for_state(k) for k in range(K)], axis=2)
            log_initial = np.log(np.clip(self.pi_, 1e-15, 1.0))
            log_transition = np.log(np.clip(self.transition_, 1e-15, 1.0))

            alpha = np.full((N, T, K), -np.inf)
            beta = np.zeros((N, T, K))
            posterior = np.zeros((N, T, K))
            xis = np.zeros((N, T - 1, K, K))
            loglik = 0.0

            for i in range(N):
                active = np.where(valid_mask[i])[0]
                if len(active) == 0:
                    continue

                times = active
                local_emissions = log_emissions[i, times]

                local_alpha = np.full((len(times), K), -np.inf)
                local_alpha[0] = log_initial + local_emissions[0]
                for t in range(1, len(times)):
                    local_alpha[t] = local_emissions[t] + logsumexp(
                        local_alpha[t - 1, :, None] + log_transition, axis=0
                    )

                ll_i = logsumexp(local_alpha[-1])
                if not np.isfinite(ll_i):
                    raise RuntimeError("sequence has zero probability")
                loglik += ll_i

                local_beta = np.zeros((len(times), K))
                for t in range(len(times) - 2, -1, -1):
                    local_beta[t] = logsumexp(
                        log_transition
                        + local_emissions[t + 1][None, :]
                        + local_beta[t + 1][None, :],
                        axis=1,
                    )

                local_gamma = np.exp(local_alpha + local_beta - ll_i)
                posterior[i, times] = local_gamma

                if len(times) > 1:
                    for t in range(len(times) - 1):
                        lv = (
                            local_alpha[t, :, None]
                            + log_transition
                            + local_emissions[t + 1][None, :]
                            + local_beta[t + 1][None, :]
                            - ll_i
                        )
                        xis[i, times[t], :, :] = np.exp(lv)

                alpha[i, times] = local_alpha
                beta[i, times] = local_beta

            self.log_likelihood_history_.append(float(loglik))
            if iteration > 0 and abs(loglik - self.log_likelihood_history_[-2]) < self.tol:
                break

            self.pi_ = np.clip(posterior[:, 0, :].sum(axis=0), 1e-12, None)
            self.pi_ /= self.pi_.sum()

            for k in range(K):
                weights = posterior[:, :, k][valid_mask]

                def poisson_obj(beta):
                    eta = np.clip(Xv @ beta, -30.0, 30.0)
                    mu = np.exp(eta)
                    penalty = np.dot(beta[1:], beta[1:]) * 0.5 * self.ridge
                    objective = np.sum(weights * (mu - yv * eta)) + penalty
                    grad = Xv.T @ (weights * (mu - yv))
                    grad = grad.copy()
                    grad[1:] += self.ridge * beta[1:]
                    return objective, grad

                beta_result = minimize(
                    poisson_obj,
                    self.beta_[k],
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": 300},
                )
                if not beta_result.success:
                    raise RuntimeError(f"Poisson M-step failed: {beta_result.message}")
                self.beta_[k] = beta_result.x

                lapse_weights = posterior[:, :, k][lapse_mask]

                def lapse_obj(gamma):
                    eta = np.clip(Zl @ gamma, -30.0, 30.0)
                    prob = expit(eta)
                    penalty = np.dot(gamma[1:], gamma[1:]) * 0.5 * self.ridge
                    objective = np.sum(lapse_weights * (np.logaddexp(0.0, eta) - yl * eta)) + penalty
                    grad = Zl.T @ (lapse_weights * (prob - yl))
                    grad = grad.copy()
                    grad[1:] += self.ridge * gamma[1:]
                    return objective, grad

                gamma_result = minimize(
                    lapse_obj,
                    self.gamma_[k],
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": 300},
                )
                if not gamma_result.success:
                    raise RuntimeError(f"Lapse M-step failed: {gamma_result.message}")
                self.gamma_[k] = gamma_result.x

            counts = np.zeros((K, K), dtype=float)
            for i in range(N):
                active = np.where(valid_mask[i])[0]
                if len(active) > 1:
                    counts += xis[i, active[:-1], :, :].sum(axis=0)
            counts += 1e-10
            self.transition_ = counts / counts.sum(axis=1, keepdims=True)

        self.is_fitted_ = True
        return self

    def filter_posteriors(self, X, y_claims, Z, y_lapse, valid_mask, lapse_mask):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("fit must be called first")
        X, y_claims, Z, y_lapse, valid_mask, lapse_mask = self._validate_fit_arrays(
            X, y_claims, Z, y_lapse, valid_mask, lapse_mask
        )
        N, T, _ = X.shape
        K = self.n_states
        log_initial = np.log(np.clip(self.pi_, 1e-15, 1.0))
        log_transition = np.log(np.clip(self.transition_, 1e-15, 1.0))

        emissions = np.zeros((N, T, K))
        for k in range(K):
            eta_claim = np.clip(X @ self.beta_[k], -30.0, 30.0)
            log_pois = y_claims * eta_claim - np.exp(eta_claim) - gammaln(y_claims + 1.0)
            eta_lapse = np.clip(Z @ self.gamma_[k], -30.0, 30.0)
            log_lapse = y_lapse * eta_lapse - np.logaddexp(0.0, eta_lapse)
            emissions[:, :, k] = np.where(valid_mask, log_pois + np.where(lapse_mask, log_lapse, 0.0), 0.0)

        posteriors = np.zeros((N, T, K))
        for i in range(N):
            active = np.where(valid_mask[i])[0]
            if len(active) == 0:
                continue
            alpha = np.full((len(active), K), -np.inf)
            alpha[0] = log_initial + emissions[i, active[0]]
            for t in range(1, len(active)):
                alpha[t] = emissions[i, active[t]] + logsumexp(
                    alpha[t - 1, :, None] + log_transition, axis=0
                )
                alpha[t] -= logsumexp(alpha[t], keepdims=True)
            posteriors[i, active] = np.exp(alpha)
        return posteriors

    def predict_lapse(self, X_last, Z_last):
        if not getattr(self, "is_fitted_", False):
            raise RuntimeError("fit must be called first")
        raise NotImplementedError("Pass a fitted state posterior to predict_lapse_joint.")

    def predict_lapse_joint(self, state_posterior, Z):
        Z = np.asarray(Z, dtype=float)
        posterior = np.asarray(state_posterior, dtype=float)
        if Z.shape[0] != posterior.shape[0]:
            raise ValueError("Z and state_posterior row counts differ")
        lapse_by_state = np.column_stack([
            expit(np.clip(Z @ self.gamma_[k], -30.0, 30.0))
            for k in range(self.n_states)
        ])
        return np.sum(posterior * lapse_by_state, axis=1)

    def predict_claims(self, state_posterior, X):
        X = np.asarray(X, dtype=float)
        posterior = np.asarray(state_posterior, dtype=float)
        if X.shape[0] != posterior.shape[0]:
            raise ValueError("X and state_posterior row counts differ")
        claims_by_state = np.column_stack([
            np.exp(np.clip(X @ self.beta_[k], -30.0, 30.0))
            for k in range(self.n_states)
        ])
        return np.sum(posterior * claims_by_state, axis=1)


__all__ = ["JointPanelGLMHMM"]
