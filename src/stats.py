"""Paired bootstrap confidence interval for an accuracy difference (decision 14)."""
import numpy as np


def paired_bootstrap(score_a, score_b, n_resamples=1000, seed=0):
    """CI for mean(score_b) - mean(score_a), resampling images.

    score_a, score_b: per-image scores for the SAME images in the same order
    (1/0 correct, or the fraction correct across severities 1-5). One set of
    resampled indices is used for both models, so the comparison stays paired.
    Returns (observed difference, 2.5th percentile, 97.5th percentile).
    """
    a = np.asarray(score_a, dtype=float)
    b = np.asarray(score_b, dtype=float)
    assert a.shape == b.shape
    per_image_diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_resamples, len(a)))
    boot = per_image_diff[idx].mean(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(per_image_diff.mean()), float(low), float(high)


def verdict(low, high):
    if low > 0:
        return "gain"
    if high < 0:
        return "loss"
    return "no detectable difference"
