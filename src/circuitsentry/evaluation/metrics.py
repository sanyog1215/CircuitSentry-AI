"""Evaluation metrics for image-level anomaly ranking and operating points."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ranking_metrics(y_true: np.ndarray, anomaly_scores: np.ndarray) -> dict[str, float]:
    """Compute threshold-free image-level ranking metrics (ROC AUC and Average Precision)."""
    if len(np.unique(y_true)) < 2:
        raise ValueError("y_true must contain both normal (0) and anomaly (1) classes for ranking metrics.")
    return {
        "roc_auc": float(roc_auc_score(y_true, anomaly_scores)),
        "average_precision": float(average_precision_score(y_true, anomaly_scores)),
    }


def compute_operating_point_metrics(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute threshold-dependent operating-point metrics at a calibrated threshold."""
    y_pred = (anomaly_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "fnr": fnr,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def compute_pixel_metrics(
    y_true_masks: np.ndarray,
    anomaly_maps: np.ndarray,
    pixel_threshold: float,
) -> dict[str, float]:
    """Compute pixel-level localization metrics from binary masks and anomaly maps."""
    y_true_flat = (y_true_masks.ravel() > 0).astype(np.uint8)
    scores_flat = anomaly_maps.ravel().astype(np.float64)
    if len(np.unique(y_true_flat)) < 2:
        raise ValueError("y_true_masks must contain both background (0) and defect (>0) pixels.")

    pix_auroc = float(roc_auc_score(y_true_flat, scores_flat))
    pix_ap = float(average_precision_score(y_true_flat, scores_flat))

    pred_flat = (scores_flat >= pixel_threshold).astype(np.uint8)
    tp = int(np.sum((pred_flat == 1) & (y_true_flat == 1)))
    fp = int(np.sum((pred_flat == 1) & (y_true_flat == 0)))
    fn = int(np.sum((pred_flat == 0) & (y_true_flat == 1)))

    dice = float((2.0 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    iou = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    return {
        "pixel_threshold": float(pixel_threshold),
        "pixel_auroc": pix_auroc,
        "pixel_average_precision": pix_ap,
        "dice": dice,
        "iou": iou,
    }


def compute_aupro(
    y_true_masks: np.ndarray,
    anomaly_maps: np.ndarray,
    fpr_limit: float = 0.30,
    num_thresholds: int = 300,
) -> float:
    """Compute Area Under the Per-Region Overlap (AUPRO) normalized to [0, fpr_limit].

    Extracts 8-connected ground-truth defect components across all anomalous images and
    computes global background FPR across all images (including normal all-zero masks).
    """
    if y_true_masks.shape != anomaly_maps.shape:
        raise ValueError(f"Mask/map shape mismatch: {y_true_masks.shape} vs {anomaly_maps.shape}")
    if not (0.0 < fpr_limit <= 1.0):
        raise ValueError(f"fpr_limit must be in (0, 1], got {fpr_limit}")

    region_vals: list[np.ndarray] = []
    for i in range(len(y_true_masks)):
        if y_true_masks[i].max() == 0:
            continue
        num_cc, cc_map = cv2.connectedComponents((y_true_masks[i] > 0).astype(np.uint8), connectivity=8)
        for cid in range(1, num_cc):
            vals = np.sort(anomaly_maps[i][cc_map == cid].astype(np.float64))
            if vals.size > 0:
                region_vals.append(vals)

    if not region_vals:
        raise ValueError("y_true_masks contains no positive defect connected components for AUPRO.")

    bg_vals = anomaly_maps[y_true_masks == 0].astype(np.float64)
    total_bg = int(len(bg_vals))
    if total_bg == 0:
        raise ValueError("y_true_masks contains no background pixels for AUPRO.")

    vmin = float(anomaly_maps.min())
    vmax = float(anomaly_maps.max())
    if vmax <= vmin:
        return 0.0

    thresholds_asc = np.linspace(vmin, vmax, num_thresholds)
    counts, _ = np.histogram(bg_vals, bins=np.append(thresholds_asc, np.inf))
    fp_desc = np.cumsum(counts[::-1])[::-1]
    fprs = (fp_desc / total_bg)[::-1]
    thresholds_desc = thresholds_asc[::-1]

    pros = np.zeros(len(thresholds_desc), dtype=np.float64)
    for rvals in region_vals:
        idx = np.searchsorted(rvals, thresholds_desc, side="left")
        pros += (len(rvals) - idx) / len(rvals)
    pros /= len(region_vals)

    mask_keep = fprs <= fpr_limit
    fpr_arr = fprs[mask_keep]
    pro_arr = pros[mask_keep]
    if len(fpr_arr) == 0:
        return 0.0
    if fpr_arr[-1] < fpr_limit and len(fpr_arr) < len(fprs):
        next_i = len(fpr_arr)
        f0, f1 = float(fpr_arr[-1]), float(fprs[next_i])
        p0, p1 = float(pro_arr[-1]), float(pros[next_i])
        t = (fpr_limit - f0) / max(f1 - f0, 1e-12)
        fpr_arr = np.append(fpr_arr, fpr_limit)
        pro_arr = np.append(pro_arr, p0 + t * (p1 - p0))
    if len(fpr_arr) < 2 or fpr_arr[-1] <= 0:
        return 0.0
    return float(auc(fpr_arr, pro_arr) / fpr_limit)


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute stratified image-level bootstrap 95% CIs for ROC AUC and Average Precision."""
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Both positive and negative image samples are required for bootstrap CIs.")

    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=np.float64)
    aps = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        s_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([s_neg, s_pos])
        yb = y_true[idx]
        sb = anomaly_scores[idx]
        aucs[b] = roc_auc_score(yb, sb)
        aps[b] = average_precision_score(yb, sb)

    return {
        "roc_auc": {
            "point": float(roc_auc_score(y_true, anomaly_scores)),
            "ci95_low": float(np.percentile(aucs, 2.5)),
            "ci95_high": float(np.percentile(aucs, 97.5)),
            "std": float(np.std(aucs, ddof=1)),
        },
        "average_precision": {
            "point": float(average_precision_score(y_true, anomaly_scores)),
            "ci95_low": float(np.percentile(aps, 2.5)),
            "ci95_high": float(np.percentile(aps, 97.5)),
            "std": float(np.std(aps, ddof=1)),
        },
    }
