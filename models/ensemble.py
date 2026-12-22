"""
Weighted soft-voting ensemble logic.
Ensemble weights are computed strictly from validation-set performance (never test-set).
"""

from typing import Sequence
import numpy as np


def compute_validation_weights(val_scores: dict[str, float]) -> dict[str, float]:
    """
    Derive normalized soft-voting weights from validation macro-F1/accuracy scores.
    Uses squared validation score weighting to reward stronger models without collapsing
    weaker diverse models to zero.
    """
    if not val_scores:
        raise ValueError("val_scores must not be empty.")

    raw = {name: max(float(score), 1e-4) ** 2 for name, score in val_scores.items()}
    total = sum(raw.values())
    return {name: round(val / total, 6) for name, val in raw.items()}


def weighted_soft_vote(
    model_probs: dict[str, np.ndarray], weights: dict[str, float]
) -> np.ndarray:
    """
    Combine class probability vectors/matrices via weighted soft voting.

    Args:
        model_probs: Mapping model_name -> probability array of shape (N, C) or (C,).
        weights: Mapping model_name -> non-negative weight (re-normalized internally).
    """
    active_names = [m for m in model_probs if m in weights]
    if not active_names:
        raise ValueError("No overlapping model names between model_probs and weights.")

    w_sum = sum(float(weights[m]) for m in active_names)
    if w_sum <= 0:
        raise ValueError("Sum of ensemble weights must be positive.")

    combined = None
    for name in active_names:
        w = float(weights[name]) / w_sum
        probs = np.asarray(model_probs[name], dtype=np.float64)
        combined = probs * w if combined is None else combined + probs * w

    return combined
