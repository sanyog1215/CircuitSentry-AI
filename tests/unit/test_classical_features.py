"""Unit tests for classical preprocessing and handcrafted feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from circuitsentry.feature_extraction.classical import (
    ClassicalFeatureConfig,
    extract_features_for_image,
)
from circuitsentry.preprocessing.classical import resize_aspect_preserving


@pytest.mark.unit
def test_resize_aspect_preserving_maintains_ratio_and_optional_pad() -> None:
    """Verify aspect-preserving resize keeps proportions and optionally pads cleanly."""
    img = np.zeros((107, 140, 3), dtype=np.uint8)
    img[20:80, 30:110, 1] = 200

    out = resize_aspect_preserving(img, max_side=256, pad_to_square=False)
    assert max(out.shape[:2]) == 256
    assert out.shape[1] == 256
    orig_ratio = 140 / 107
    new_ratio = out.shape[1] / out.shape[0]
    assert abs(orig_ratio - new_ratio) < 0.02

    padded = resize_aspect_preserving(img, max_side=256, pad_to_square=True)
    assert padded.shape == (256, 256, 3)


@pytest.mark.unit
def test_feature_dimensions_and_finiteness_on_synthetic_and_flat_images() -> None:
    """Verify expected feature dimensions and finiteness on normal, zero, and saturated images."""
    cfg_a = ClassicalFeatureConfig(name="config_a", include_hog=False)
    cfg_b = ClassicalFeatureConfig(name="config_b", include_hog=True)

    rng = np.random.default_rng(7)
    synth = rng.integers(0, 256, size=(195, 256, 3), dtype=np.uint8)
    flat_zero = np.zeros((195, 256, 3), dtype=np.uint8)
    flat_max = np.full((195, 256, 3), 255, dtype=np.uint8)

    for arr in (synth, flat_zero, flat_max):
        fa = extract_features_for_image(arr, cfg_a)
        # 48 (HSV) + 14 (GrayStats) + 4*10 + 18 (LBP) = 120
        assert fa.shape == (120,)
        assert np.isfinite(fa).all()

        fb = extract_features_for_image(arr, cfg_b)
        # HOG for (195, 256) with 32x32 cell, 2x2 block, 9 bins: (6-1)*(8-1)*36 = 1260; + 120 = 1380
        assert fb.shape == (1380,)
        assert np.isfinite(fb).all()


@pytest.mark.unit
def test_feature_extraction_is_deterministic() -> None:
    """Repeated feature extraction on identical input produces identical float64 vectors."""
    rng = np.random.default_rng(123)
    img = rng.integers(0, 256, size=(200, 256, 3), dtype=np.uint8)
    cfg_b = ClassicalFeatureConfig(name="config_b", include_hog=True)

    v1 = extract_features_for_image(img, cfg_b)
    v2 = extract_features_for_image(img.copy(), cfg_b)
    np.testing.assert_array_equal(v1, v2)
