"""Unit & integration tests for Phase 2C PaDiM module (Task 10)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from circuitsentry.anomaly_detection.classical import calibrate_normal_quantile_thresholds
from circuitsentry.anomaly_detection.padim import (
    PaDiMConfig,
    PaDiMDetector,
    fit_spatial_gaussian_cholesky,
    select_random_feature_indices,
)
from circuitsentry.data.splits import FinalTestAccessError, load_dev_partition_csv, validate_no_final_test_rows


@pytest.mark.unit
def test_random_dimension_selection_determinism_and_count() -> None:
    """Verify fixed seeded random selection count, uniqueness, bounds, and determinism."""
    i1 = select_random_feature_indices(total_dim=384, num_selected=100, seed=42)
    i2 = select_random_feature_indices(total_dim=384, num_selected=100, seed=42)
    i3 = select_random_feature_indices(total_dim=384, num_selected=100, seed=99)

    assert i1.shape == (100,)
    assert len(np.unique(i1)) == 100
    assert int(i1.min()) >= 0 and int(i1.max()) < 384
    np.testing.assert_array_equal(i1, i2)
    assert not np.array_equal(i1, i3)


@pytest.mark.unit
def test_gaussian_cholesky_and_mahalanobis_against_bruteforce_reference() -> None:
    """Verify mean, covariance, regularization, Cholesky, and Mahalanobis vs explicit inverse reference."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(7)
    n_imgs, h2, w2, full_d, sel_d = 30, 3, 4, 24, 8
    n_pos = h2 * w2

    train_feats = torch.from_numpy(rng.normal(0.5, 0.8, size=(n_imgs * n_pos, full_d)).astype(np.float32))
    cfg = PaDiMConfig(n_random_dims=sel_d, seed=42, reg_lambda=0.05, gaussian_sigma=2.0, smooth_after_crop=True)
    det = PaDiMDetector(cfg, device=device)
    meta = det.fit(train_feats, num_images=n_imgs, grid_hw=(h2, w2))

    assert meta["selected_dim"] == sel_d
    assert meta["initial_cholesky_failures"] == 0
    assert meta["final_cholesky_failures"] == 0

    # Query 2 images (1 normal-like, 1 strong anomaly shifted by +6.0 at position (1, 2))
    q_np = rng.normal(0.5, 0.8, size=(2, h2, w2, full_d)).astype(np.float32)
    q_np[1, 1, 2, :] += 6.0
    q_tensor = torch.from_numpy(q_np.reshape(-1, full_d))

    grid_out = det.predict_mahalanobis_grid(q_tensor, batch_size=2, grid_hw=(h2, w2))
    assert grid_out["min_raw_dist2"] >= -1e-6

    # Brute-force numpy float64 verification at position p = 1*w2 + 2 (= 6) for both images
    idx = meta["selected_indices"]
    x_tr_sel = train_feats.numpy()[:, idx].reshape(n_imgs, n_pos, sel_d).astype(np.float64)
    p_target = 1 * w2 + 2
    mu_ref = x_tr_sel[:, p_target, :].mean(axis=0)
    xc_ref = x_tr_sel[:, p_target, :] - mu_ref
    sigma_ref = (xc_ref.T @ xc_ref) / float(n_imgs - 1) + 0.05 * np.eye(sel_d, dtype=np.float64)
    inv_ref = np.linalg.inv(sigma_ref)

    for b_idx in range(2):
        xp = q_np[b_idx, 1, 2, idx].astype(np.float64)
        d_ref = float(np.sqrt(max(0.0, (xp - mu_ref) @ inv_ref @ (xp - mu_ref))))
        d_got = float(grid_out["patch_grid"][b_idx, 0, 1, 2].item())
        np.testing.assert_allclose(d_got, d_ref, rtol=1e-4, atol=1e-4)

    # Full map output & score direction check
    scores, maps_orig, _ = det.predict_batch(
        q_tensor, batch_size=2, grid_hw=(h2, w2), padded_hw=(32, 32), resized_hw=(24, 32), orig_hw=(107, 140)
    )
    assert maps_orig.shape == (2, 107, 140)
    assert np.isfinite(maps_orig).all()
    assert scores[1] > scores[0]


@pytest.mark.unit
def test_ill_conditioned_covariance_handling_and_jitter_logging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify collinear/constant covariances factor cleanly and Cholesky failures trigger logged jitter escalation."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    feats = torch.zeros((4, 2, 4), dtype=torch.float32)
    feats[0, :, 0] = 1.0
    mu, l_mat, meta = fit_spatial_gaussian_cholesky(
        features_npd=feats,
        reg_lambda=1e-3,
        jitter_schedule=(1e-5, 1e-4, 1e-3),
        device=device,
        use_float64=True,
    )
    assert meta["final_cholesky_failures"] == 0
    assert torch.isfinite(mu).all() and torch.isfinite(l_mat).all()

    # Deterministic check of Cholesky failure -> jitter escalation -> logged recovery
    orig_cholesky_ex = torch.linalg.cholesky_ex
    calls = {"count": 0}

    def flaky_cholesky(mat: torch.Tensor):
        l_out, info_out = orig_cholesky_ex(mat)
        calls["count"] += 1
        if calls["count"] == 1:
            info_out = torch.ones_like(info_out)
        return l_out, info_out

    monkeypatch.setattr(torch.linalg, "cholesky_ex", flaky_cholesky)
    _, _, meta_jitter = fit_spatial_gaussian_cholesky(
        features_npd=feats,
        reg_lambda=1e-3,
        jitter_schedule=(1e-4, 1e-3),
        device=device,
        use_float64=True,
    )
    assert meta_jitter["initial_cholesky_failures"] == 2
    assert meta_jitter["final_cholesky_failures"] == 0
    assert meta_jitter["jitter_events"] >= 2
    assert meta_jitter["max_added_jitter"] >= 1e-4


@pytest.mark.integration
def test_padim_determinism_independent_categories_and_guards(tmp_path: Path) -> None:
    """Verify deterministic repeat runs, per-category separation, val_normal calibration, and final_test block."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(101)
    cat1_tr = torch.from_numpy(rng.normal(0.0, 0.5, size=(12 * 16, 48)).astype(np.float32))
    cat2_tr = torch.from_numpy(rng.normal(4.0, 0.5, size=(12 * 16, 48)).astype(np.float32))
    query_cat1 = torch.from_numpy(rng.normal(0.0, 0.5, size=(2 * 16, 48)).astype(np.float32))

    cfg = PaDiMConfig(n_random_dims=16, seed=42, reg_lambda=0.01, gaussian_sigma=2.0)
    det1_a = PaDiMDetector(cfg, device=device)
    det1_b = PaDiMDetector(cfg, device=device)
    det2 = PaDiMDetector(cfg, device=device)

    det1_a.fit(cat1_tr, num_images=12, grid_hw=(4, 4))
    det1_b.fit(cat1_tr, num_images=12, grid_hw=(4, 4))
    det2.fit(cat2_tr, num_images=12, grid_hw=(4, 4))

    s1_a, m1_a, _ = det1_a.predict_batch(query_cat1, 2, (4, 4), (32, 32), (28, 32), (56, 64))
    s1_b, m1_b, _ = det1_b.predict_batch(query_cat1, 2, (4, 4), (32, 32), (28, 32), (56, 64))
    s2, _, _ = det2.predict_batch(query_cat1, 2, (4, 4), (32, 32), (28, 32), (56, 64))

    np.testing.assert_allclose(s1_a, s1_b)
    np.testing.assert_allclose(m1_a, m1_b)
    # Cat2 Gaussian model must score Cat1 features far higher than Cat1's own Gaussian model
    assert float(s2.mean()) > float(s1_a.mean()) * 3.0

    # val_normal calibration only & final_test block
    pix_thr = calibrate_normal_quantile_thresholds(m1_a.ravel(), [0.99, 0.995])
    assert pix_thr["p99.5"] >= pix_thr["p99"]

    with pytest.raises(FinalTestAccessError):
        load_dev_partition_csv(tmp_path, Path("splits"), "final_test", ["pcb1"])
    with pytest.raises(ValueError, match="normal images only"):
        validate_no_final_test_rows(
            pd.DataFrame({"derived_partition": ["val_normal"], "image_label": ["anomaly"]}),
            expected_partition="val_normal",
        )
