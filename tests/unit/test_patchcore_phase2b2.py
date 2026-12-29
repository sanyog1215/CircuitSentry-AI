"""Unit & integration tests for Phase 2B2 PatchCore enhancements (Task 12)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from circuitsentry.anomaly_detection.classical import calibrate_normal_quantile_thresholds
from circuitsentry.anomaly_detection.patchcore import (
    PatchCoreConfig,
    PatchCoreDetector,
    build_jl_sparse_projection_matrix,
    chunked_nearest_neighbor_search,
    compute_canonical_reweighted_scores,
    greedy_kcenter_coreset,
    postprocess_patch_grid_to_orig,
    project_embeddings_chunked,
)
from circuitsentry.data.splits import FinalTestAccessError, load_dev_partition_csv, validate_no_final_test_rows
from circuitsentry.evaluation.metrics import compute_aupro, stratified_bootstrap_ci


@pytest.mark.unit
def test_jl_projection_dimensions_determinism_and_full_bank_retention() -> None:
    """Verify JL projection determinism, projected coreset selection, and full-dim bank retention."""
    rng = np.random.default_rng(123)
    feats = torch.from_numpy(rng.normal(0.0, 1.0, size=(300, 384)).astype(np.float32))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    m1 = build_jl_sparse_projection_matrix(384, 128, seed=42)
    m2 = build_jl_sparse_projection_matrix(384, 128, seed=42)
    assert m1.shape == (384, 128)
    assert torch.equal(m1, m2)

    p1 = project_embeddings_chunked(feats, proj_dim=128, seed=42, compute_device=device, chunk_size=64)
    p2 = project_embeddings_chunked(feats, proj_dim=128, seed=42, compute_device=device, chunk_size=128)
    assert p1.shape == (300, 128)
    assert torch.allclose(p1, p2, atol=1e-5)

    # Coreset selected via 128-D projection MUST retain original 384-D rows!
    bank1, idx1 = greedy_kcenter_coreset(feats, coreset_ratio=0.1, seed=42, compute_device=device, proj_dim=128)
    bank2, idx2 = greedy_kcenter_coreset(feats, coreset_ratio=0.1, seed=42, compute_device=device, proj_dim=128)
    assert bank1.shape == (30, 384)
    np.testing.assert_array_equal(idx1, idx2)
    assert torch.allclose(bank1.cpu(), feats.index_select(0, torch.from_numpy(idx1).long()), atol=1e-6)
    assert torch.allclose(bank1, bank2)


@pytest.mark.unit
def test_exact_nn_and_canonical_b9_reweighting_formula() -> None:
    """Verify chunked NN indices, canonical b=9 reweighting math, and enabled/disabled toggle."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    # Construct deterministic bank (12 vectors in 16-D)
    rng = np.random.default_rng(7)
    bank = torch.from_numpy(rng.normal(0.0, 1.0, size=(12, 16)).astype(np.float32)).to(device)
    # 2 images x 4 patches = 8 patches
    queries = torch.from_numpy(rng.normal(0.2, 1.5, size=(8, 16)).astype(np.float32)).to(device)

    min_d, min_idx = chunked_nearest_neighbor_search(queries, bank, chunk_size=3)
    ref_mat = torch.cdist(queries, bank, p=2.0)
    ref_d, ref_idx = ref_mat.min(dim=1)
    assert torch.allclose(min_d, ref_d, atol=1e-6)
    assert torch.equal(min_idx, ref_idx)

    # Analytical verification for b=9 reweighting on image 0
    rw = compute_canonical_reweighted_scores(
        patch_embeddings=queries,
        min_dists=min_d,
        min_bank_indices=min_idx,
        memory_bank=bank,
        batch_size=2,
        patches_per_image=4,
        reweight_neighbors=9,
    )
    img0_p = int(torch.argmax(min_d[:4]).item())
    m_star_idx = int(min_idx[img0_p].item())
    d_star = float(min_d[img0_p].item())
    nb9 = torch.topk(torch.cdist(bank[m_star_idx : m_star_idx + 1], bank, p=2.0).squeeze(0), k=9, largest=False).indices
    nb_dists = torch.cdist(queries[img0_p : img0_p + 1], bank[nb9], p=2.0).squeeze(0).cpu().numpy()
    expected_rw0 = (1.0 - np.exp(d_star) / np.sum(np.exp(nb_dists))) * d_star
    np.testing.assert_allclose(rw[0], expected_rw0, rtol=1e-5, atol=1e-5)

    # Toggle consistency via PatchCoreDetector
    det_off = PatchCoreDetector(PatchCoreConfig(coreset_ratio=1.0, seed=42, reweighting_enabled=False), device=device)
    det_on = PatchCoreDetector(PatchCoreConfig(coreset_ratio=1.0, seed=42, reweighting_enabled=True), device=device)
    det_off.fit_memory_bank(bank.cpu())
    det_on.fit_memory_bank(bank.cpu())
    s_off, m_off = det_off.predict_batch(queries.cpu(), batch_size=2, grid_hw=(2, 2), padded_hw=(32, 32))
    s_on, m_on = det_on.predict_batch(queries.cpu(), batch_size=2, grid_hw=(2, 2), padded_hw=(32, 32))
    # Spatial anomaly maps do not change with image-level reweighting toggle
    np.testing.assert_allclose(m_off, m_on, atol=1e-6)
    assert np.all(s_on <= s_off + 1e-6)


@pytest.mark.unit
def test_postcrop_smoothing_eliminates_padding_bleed_and_preserves_orig_shape() -> None:
    """Verify post-crop smoothing avoids zero-padding bleed and restores exact original shape."""
    # Patch grid (1, 1, 4, 4): row 2 active high anomaly (=10), row 3 in padded region (=0)
    grid = torch.ones((1, 1, 4, 4), dtype=torch.float32)
    grid[0, 0, 2, :] = 10.0
    grid[0, 0, 3, :] = 0.0  # simulated bottom padding region

    # Active resized height ends cleanly at row 48 (of 64 padded), orig_hw=(107, 140)
    pre = postprocess_patch_grid_to_orig(
        grid, padded_hw=(64, 64), resized_hw=(48, 64), orig_hw=(107, 140), gaussian_sigma=4.0, smooth_after_crop=False
    )
    post = postprocess_patch_grid_to_orig(
        grid, padded_hw=(64, 64), resized_hw=(48, 64), orig_hw=(107, 140), gaussian_sigma=4.0, smooth_after_crop=True
    )
    assert pre.shape == (1, 107, 140)
    assert post.shape == (1, 107, 140)
    # Post-crop bottom boundary reflects active edge rather than zero-padded bottom rows
    assert float(post[0, -1, :].mean()) > float(pre[0, -1, :].mean())


@pytest.mark.unit
def test_aupro_correctness_and_bootstrap_ci() -> None:
    """Verify AUPRO returns ~1.0 for clean separation and lower value for background spill."""
    masks = np.zeros((2, 32, 32), dtype=np.uint8)
    # Image 0 normal (all-zero mask); Image 1 has two distinct 4x4 defect components
    masks[1, 4:8, 4:8] = 1
    masks[1, 20:24, 20:24] = 1

    perfect_maps = np.full((2, 32, 32), 0.1, dtype=np.float32)
    perfect_maps[1, 4:8, 4:8] = 10.0
    perfect_maps[1, 20:24, 20:24] = 10.0
    aupro_perf = compute_aupro(masks, perfect_maps, fpr_limit=0.30, num_thresholds=200)
    assert aupro_perf > 0.95

    noisy_maps = perfect_maps.copy()
    noisy_maps[0, :20, :20] = 12.0  # strong normal false-positive block reduces AUPRO
    aupro_noisy = compute_aupro(masks, noisy_maps, fpr_limit=0.30, num_thresholds=200)
    assert aupro_noisy < aupro_perf

    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    ci = stratified_bootstrap_ci(y, s, n_boot=100, seed=42)
    assert ci["roc_auc"]["point"] == 1.0
    assert ci["roc_auc"]["ci95_low"] == 1.0


@pytest.mark.integration
def test_per_category_memory_bank_separation_and_guards(tmp_path: Path) -> None:
    """Verify separate category detectors stay independent, val_normal calibrates pixels, and final_test is blocked."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(99)
    pcb1_feats = torch.from_numpy(rng.normal(0.0, 0.2, size=(128, 32)).astype(np.float32))
    pcb3_feats = torch.from_numpy(rng.normal(5.0, 0.2, size=(128, 32)).astype(np.float32))

    cfg = PatchCoreConfig(coreset_ratio=0.25, seed=42, projection_dim=16)
    det1 = PatchCoreDetector(cfg, device=device)
    det3 = PatchCoreDetector(cfg, device=device)
    det1.fit_memory_bank(pcb1_feats)
    det3.fit_memory_bank(pcb3_feats)

    assert not torch.allclose(det1.memory_bank, det3.memory_bank)
    # Cross-category score must flag shifted category features as far out-of-distribution
    cross_s, _ = det1.predict_batch(pcb3_feats[:16], batch_size=1, grid_hw=(4, 4), padded_hw=(32, 32))
    in_s, _ = det1.predict_batch(pcb1_feats[:16], batch_size=1, grid_hw=(4, 4), padded_hw=(32, 32))
    assert float(cross_s[0]) > float(in_s[0]) * 5.0

    # Pixel calibration on val_normal only + final_test blocked
    val_pix_thr = calibrate_normal_quantile_thresholds(np.linspace(0.0, 1.0, 1000), [0.99, 0.995])
    assert abs(val_pix_thr["p99.5"] - 0.995) < 0.01

    with pytest.raises(FinalTestAccessError):
        load_dev_partition_csv(tmp_path, Path("splits"), "final_test", ["pcb1"])
    with pytest.raises(FinalTestAccessError):
        validate_no_final_test_rows(pd.DataFrame({"derived_partition": ["final_test"], "image_label": ["anomaly"]}))
