"""Integration tests for PatchCore end-to-end pipeline, scoring, and guards."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from circuitsentry.anomaly_detection.classical import calibrate_normal_quantile_thresholds
from circuitsentry.anomaly_detection.patchcore import PatchCoreConfig, PatchCoreDetector
from circuitsentry.data.splits import FinalTestAccessError, assert_partition_allowed
from circuitsentry.evaluation.metrics import compute_pixel_metrics, compute_ranking_metrics


@pytest.mark.integration
def test_patchcore_score_direction_map_dims_calibration_and_determinism() -> None:
    """Verify PatchCore fits normal patches, scores anomalies higher, and repeats deterministically."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(42)

    # 4 normal train images, 2 val_normal images, 4 dev images (2 normal, 2 anomaly with localized patch defect)
    h2, w2 = 8, 8
    d_emb = 32
    padded_hw = (128, 128)

    train_patches = torch.from_numpy(rng.normal(0.0, 0.2, size=(4 * h2 * w2, d_emb)).astype(np.float32))
    val_patches = torch.from_numpy(rng.normal(0.0, 0.2, size=(2 * h2 * w2, d_emb)).astype(np.float32))

    dev_norm = rng.normal(0.0, 0.2, size=(2, h2, w2, d_emb)).astype(np.float32)
    dev_anom = rng.normal(0.0, 0.2, size=(2, h2, w2, d_emb)).astype(np.float32)
    dev_anom[:, 3:5, 3:5, :] += 5.0  # localized anomalous region
    dev_patches = torch.from_numpy(np.concatenate([dev_norm, dev_anom], axis=0).reshape(-1, d_emb))

    cfg = PatchCoreConfig(coreset_ratio=0.25, seed=42, nn_chunk_size=32, gaussian_sigma=2.0)
    det1 = PatchCoreDetector(cfg, device=device)
    meta = det1.fit_memory_bank(train_patches)
    assert meta["bank_vectors"] == int(round(4 * h2 * w2 * 0.25))

    val_scores, val_maps = det1.predict_batch(val_patches, batch_size=2, grid_hw=(h2, w2), padded_hw=padded_hw)
    dev_scores, dev_maps = det1.predict_batch(dev_patches, batch_size=4, grid_hw=(h2, w2), padded_hw=padded_hw)

    assert val_maps.shape == (2, 128, 128)
    assert dev_maps.shape == (4, 128, 128)
    assert float(dev_scores[2:].mean()) > float(dev_scores[:2].mean())

    thresholds = calibrate_normal_quantile_thresholds(val_scores, [0.95])
    assert "p95" in thresholds
    y_true = np.array([0, 0, 1, 1])
    ranking = compute_ranking_metrics(y_true, dev_scores)
    assert ranking["roc_auc"] == 1.0

    # Pixel-level evaluation against synthetic masks matching localized defect
    masks = np.zeros((4, 128, 128), dtype=np.uint8)
    masks[2:, 48:80, 48:80] = 1
    pix_thr = float(np.quantile(val_maps.ravel(), 0.99))
    pix_metrics = compute_pixel_metrics(masks, dev_maps, pix_thr)
    assert pix_metrics["pixel_auroc"] > 0.95
    assert pix_metrics["dice"] > 0.50

    # Deterministic repeat run
    det2 = PatchCoreDetector(cfg, device=device)
    det2.fit_memory_bank(train_patches)
    dev_scores_2, dev_maps_2 = det2.predict_batch(dev_patches, batch_size=4, grid_hw=(h2, w2), padded_hw=padded_hw)
    np.testing.assert_allclose(dev_scores, dev_scores_2)
    np.testing.assert_allclose(dev_maps, dev_maps_2)


@pytest.mark.integration
def test_patchcore_rejects_final_test_access() -> None:
    """Verify final_test guard blocks PatchCore runner inputs."""
    with pytest.raises(FinalTestAccessError):
        assert_partition_allowed("final_test")
