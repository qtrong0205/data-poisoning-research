"""Shared binary detection metrics for defense pipelines."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def detection_metrics(flagged, is_poison, scores=None):
    flagged = np.asarray(flagged, dtype=bool)
    is_poison = np.asarray(is_poison, dtype=bool)
    if flagged.ndim != 1 or is_poison.ndim != 1 or len(flagged) != len(is_poison):
        raise ValueError("flagged and is_poison must be 1D arrays of equal length")
    if not len(flagged):
        raise ValueError("Detection metrics require at least one sample")
    tp = int(np.count_nonzero(flagged & is_poison))
    fp = int(np.count_nonzero(flagged & ~is_poison))
    fn = int(np.count_nonzero(~flagged & is_poison))
    tn = int(np.count_nonzero(~flagged & ~is_poison))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    result = {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall)
        if precision + recall else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "retained_ratio": float((~flagged).mean()),
        "flagged_count": int(flagged.sum()),
        "poison_count": int(is_poison.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }
    if scores is not None and is_poison.any() and (~is_poison).any():
        scores = np.asarray(scores, dtype=float)
        if scores.shape != is_poison.shape:
            raise ValueError("scores must have the same shape as is_poison")
        result["roc_auc"] = float(roc_auc_score(is_poison, scores))
        result["pr_auc"] = float(average_precision_score(is_poison, scores))
    return result
