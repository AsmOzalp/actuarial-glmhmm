"""Cluster bootstrap index and percentile interval helpers."""

import numpy as np


def cluster_bootstrap_indices(cluster_ids, *, n_bootstrap=1000, random_state=None):
    ids = np.asarray(cluster_ids)
    if ids.ndim != 1 or not len(ids) or n_bootstrap < 1:
        raise ValueError("cluster_ids must be nonempty and n_bootstrap positive")
    unique = np.unique(ids); members = [np.flatnonzero(ids == c) for c in unique]
    rng = np.random.default_rng(random_state)
    for _ in range(n_bootstrap):
        yield np.concatenate([members[j] for j in rng.integers(0, len(unique), len(unique))])


def percentile_interval(estimates, level=.95):
    values = np.asarray(estimates, float); values = values[np.isfinite(values)]
    if not len(values) or not 0 < level < 1:
        raise ValueError("finite estimates and level in (0,1) required")
    alpha = (1-level)/2
    return tuple(np.quantile(values, [alpha, 1-alpha]))
