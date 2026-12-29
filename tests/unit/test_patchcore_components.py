"""Unit tests for PatchCore preprocessing, feature extraction, coreset, and NN matching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from circuitsentry.anomaly_detection.patchcore import (
    PatchCoreConfig,
    PatchCoreDetector,
    chunked_nearest_neighbor_distances,
    estimate_memory_bank_bytes,
    greedy_kcenter_coreset,
)
from circuitsentry.data.splits import (
    FinalTestAccessError,
    load_dev_partition_csv,
    validate_no_final_test_rows,
)
from circuitsentry.feature_extraction.patchcore import ResNet18FeatureExtractor
from circuitsentry.preprocessing.patchcore import preprocess_for_patchcore, unpad_and_resize_anomaly_map


@pytest.mark.unit
def test_patchcore_preprocess_and_unpad_geometry() -> None:
    """Verify aspect-preserving resize, minimal mod-16 padding, and exact unpad."""
    rgb = np.zeros((107, 140, 3), dtype=np.uint8)
    tensor, geom = preprocess_for_patchcore(rgb, max_side=256, pad_multiple=16)
    assert tensor.dtype == torch.float32
    assert tensor.shape == (3, 208, 256)
    assert geom.orig_hw == (107, 140)
    assert geom.resized_hw == (196, 256)
    assert geom.padded_hw == (208, 256)

    dummy_map = np.ones(geom.padded_hw, dtype=np.float32)
    restored = unpad_and_resize_anomaly_map(dummy_map, geom)
    assert restored.shape == (107, 140)
    assert restored.dtype == np.float32


@pytest.mark.unit
def test_resnet18_extractor_frozen_shapes_and_cuda() -> None:
    """Verify ResNet18 backbone is frozen, eval mode, and outputs finite CUDA patch embeddings."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    extractor = ResNet18FeatureExtractor(device=device)

    assert not extractor.training
    trainable = [p for p in extractor.parameters() if p.requires_grad]
    assert len(trainable) == 0

    x = torch.randn(2, 3, 208, 256, dtype=torch.float32)
    f2, f3 = extractor.forward_feature_maps(x)
    assert f2.shape == (2, 128, 26, 32)
    assert f3.shape == (2, 256, 13, 16)
    assert f2.device.type == device.type

    patches, grid_hw = extractor.extract_patch_embeddings(x)
    assert grid_hw == (26, 32)
    assert patches.shape == (2 * 26 * 32, 384)
    assert torch.isfinite(patches).all()


@pytest.mark.unit
def test_coreset_determinism_memory_estimate_and_nn_bruteforce() -> None:
    """Verify coreset determinism, memory estimation, and exact chunked NN distances."""
    est = estimate_memory_bank_bytes(num_images=766, patches_per_image=832, embedding_dim=384, coreset_ratio=0.01)
    assert est["total_raw_vectors"] == 637312
    assert est["coreset_vectors"] == 6373

    rng = np.random.default_rng(42)
    feats = torch.from_numpy(rng.normal(0.0, 1.0, size=(200, 32)).astype(np.float32))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    b1, idx1 = greedy_kcenter_coreset(feats, coreset_ratio=0.1, seed=42, compute_device=device)
    b2, idx2 = greedy_kcenter_coreset(feats, coreset_ratio=0.1, seed=42, compute_device=device)
    assert b1.shape == (20, 32)
    np.testing.assert_array_equal(idx1, idx2)
    assert torch.allclose(b1, b2)

    queries = torch.from_numpy(rng.normal(0.5, 1.0, size=(53, 32)).astype(np.float32)).to(device)
    chunked_d = chunked_nearest_neighbor_distances(queries, b1, chunk_size=7)
    ref_d = torch.cdist(queries, b1, p=2.0).min(dim=1).values
    assert torch.allclose(chunked_d, ref_d, atol=1e-6)


@pytest.mark.unit
def test_repeated_feature_extraction_determinism_and_calibration_guards(tmp_path: Path) -> None:
    """Verify repeated ResNet18 feature extraction is deterministic and val_normal/final_test guards hold."""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    extractor = ResNet18FeatureExtractor(device=device)

    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 255, size=(107, 140, 3), dtype=np.uint8)
    t_img, geom = preprocess_for_patchcore(rgb, max_side=256, pad_multiple=16)
    batch = t_img.unsqueeze(0)

    p1, g1 = extractor.extract_patch_embeddings(batch)
    p2, g2 = extractor.extract_patch_embeddings(batch)
    assert g1 == g2 == (26, 32)
    assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6)

    # Confirm pixel-map output restoration matches original image shape
    det = PatchCoreDetector(PatchCoreConfig(coreset_ratio=0.1, seed=42, nn_chunk_size=128), device=device)
    det.fit_memory_bank(p1.cpu())
    _, pad_maps = det.predict_batch(p1.cpu(), batch_size=1, grid_hw=g1, padded_hw=geom.padded_hw)
    orig_map = unpad_and_resize_anomaly_map(pad_maps[0], geom)
    assert orig_map.shape == (107, 140)

    # Confirm loader blocks final_test and val_normal rejects non-normal labels
    with pytest.raises(FinalTestAccessError):
        load_dev_partition_csv(tmp_path, Path("splits"), "final_test", ["pcb2"])

    bad_val_df = pd.DataFrame({
        "derived_partition": ["val_normal"],
        "image_label": ["anomaly"],
    })
    with pytest.raises(ValueError, match="normal images only"):
        validate_no_final_test_rows(bad_val_df, expected_partition="val_normal")
