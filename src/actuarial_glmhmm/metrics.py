"""Ranking and binary prediction metrics; not causal estimators."""

import numpy as np


def action_priority_score(reserve, lapse_probability, *, reserve_weight=.5, form="multiplicative"):
    r, p = np.asarray(reserve, float), np.asarray(lapse_probability, float)
    if r.shape != p.shape or r.ndim != 1 or np.any(~np.isfinite(r)) or np.any(r < 0):
        raise ValueError("reserve and probabilities must be equal-shaped finite vectors")
    if np.any((p < 0) | (p > 1)) or not 0 <= reserve_weight <= 1:
        raise ValueError("probabilities/weight must lie in [0,1]")
    n = len(r)
    percentile = (np.argsort(np.argsort(r, kind="mergesort"), kind="mergesort") + .5) / max(n, 1)
    if form == "multiplicative": return percentile * p
    if form == "additive": return reserve_weight * percentile + (1-reserve_weight) * p
    raise ValueError("form must be additive or multiplicative")


def pr_auc(y_true, score):
    y, s = np.asarray(y_true, int), np.asarray(score, float)
    if y.ndim != 1 or s.shape != y.shape or not len(y) or not np.isin(y, [0, 1]).all() or np.any(~np.isfinite(s)):
        raise ValueError("matching finite scores and binary outcomes are required")
    positives = int(y.sum())
    if positives == 0: return float("nan")
    order = np.argsort(-s, kind="mergesort"); sorted_y = y[order]
    precision = np.cumsum(sorted_y) / np.arange(1, len(y)+1)
    return float(np.sum(precision * sorted_y) / positives)


def ndcg_at_fraction(relevance, score, fraction=.1):
    rel, pred = np.asarray(relevance, float), np.asarray(score, float)
    if rel.ndim != 1 or pred.shape != rel.shape or not len(rel) or np.any(~np.isfinite(rel)) or np.any(~np.isfinite(pred)) or np.any(rel < 0):
        raise ValueError("relevance/score must be matching finite vectors; relevance nonnegative")
    if not 0 < fraction <= 1: raise ValueError("fraction must lie in (0,1]")
    k = max(1, int(np.ceil(fraction * len(rel))))
    order = np.argsort(-pred, kind="mergesort")[:k]
    discount = 1 / np.log2(np.arange(2, k+2))
    dcg = np.dot(rel[order], discount); ideal = np.dot(np.sort(rel)[::-1][:k], discount)
    return float(dcg / ideal) if ideal else 0.0
