"""Numerically stable forward-backward inference."""

from dataclasses import dataclass
import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class ForwardBackwardResult:
    log_likelihood: float
    state_probabilities: np.ndarray
    transition_probabilities: np.ndarray
    log_forward: np.ndarray
    log_backward: np.ndarray


def forward_backward(log_initial, log_transition, log_emissions, *, stochastic_transitions=True):
    """HMM/survival forward-backward with natural-log inputs.

    Transition array may be fixed `(K,K)` or time-dependent `(T-1,K,K)`.
    Set `stochastic_transitions=False` for sub-stochastic active-state kernels,
    e.g. when probability mass can leave the active states via a terminal event.
    Impossible events may be `-inf`; NaN and `+inf` are rejected.
    """
    initial = np.asarray(log_initial, dtype=float)
    emission = np.asarray(log_emissions, dtype=float)
    trans = np.asarray(log_transition, dtype=float)
    if emission.ndim != 2 or emission.shape[0] == 0:
        raise ValueError("log_emissions must be non-empty (time, states)")
    t_count, states = emission.shape
    if initial.shape != (states,):
        raise ValueError("log_initial must have one value per state")
    if trans.shape == (states, states):
        trans = np.broadcast_to(trans, (max(t_count - 1, 0), states, states))
    if trans.shape != (max(t_count - 1, 0), states, states):
        raise ValueError("log_transition has incompatible dimensions")
    for name, arr in (("log_initial", initial), ("log_transition", trans), ("log_emissions", emission)):
        if np.isnan(arr).any() or np.isposinf(arr).any():
            raise ValueError(f"{name} contains NaN or +inf")
    if not np.isclose(logsumexp(initial), 0.0, atol=1e-8):
        raise ValueError("initial probabilities must sum to one")
    if t_count > 1:
        row_logsum = logsumexp(trans, axis=2)
        if stochastic_transitions and not np.allclose(row_logsum, 0.0, atol=1e-8):
            raise ValueError("transition rows must sum to one")
        if not stochastic_transitions and np.any(row_logsum > 1e-8):
            raise ValueError("sub-stochastic transition rows cannot exceed one")
    forward = np.empty((t_count, states))
    forward[0] = initial + emission[0]
    for t in range(1, t_count):
        forward[t] = emission[t] + logsumexp(forward[t - 1, :, None] + trans[t - 1], axis=0)
    ll = float(logsumexp(forward[-1]))
    if not np.isfinite(ll):
        raise ValueError("sequence has zero probability")
    backward = np.zeros((t_count, states))
    for t in range(t_count - 2, -1, -1):
        backward[t] = logsumexp(trans[t] + emission[t + 1][None, :] + backward[t + 1][None, :], axis=1)
    gamma = np.exp(forward + backward - ll)
    xi = np.empty((max(t_count - 1, 0), states, states))
    for t in range(t_count - 1):
        xi[t] = np.exp(forward[t, :, None] + trans[t] + emission[t + 1][None, :] + backward[t + 1][None, :] - ll)
    return ForwardBackwardResult(ll, gamma, xi, forward, backward)
