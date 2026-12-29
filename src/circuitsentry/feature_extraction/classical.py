"""Deterministic handcrafted feature extractors for classical CV anomaly baselines."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern


@dataclass(frozen=True)
class ClassicalFeatureConfig:
    """Configuration parameters for classical image-level feature extraction."""

    name: str
    include_hog: bool = False
    hsv_bins: tuple[int, int, int] = (16, 16, 16)
    lbp_radius_fine: int = 1
    lbp_points_fine: int = 8
    lbp_radius_coarse: int = 2
    lbp_points_coarse: int = 16
    lbp_grid: tuple[int, int] = (2, 2)
    hog_orientations: int = 9
    hog_pixels_per_cell: tuple[int, int] = (32, 32)
    hog_cells_per_block: tuple[int, int] = (2, 2)


def extract_hsv_histograms(rgb: np.ndarray, bins: tuple[int, int, int] = (16, 16, 16)) -> np.ndarray:
    """Compute L1-normalized 1D HSV channel histograms."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ranges = [(0, 180), (0, 256), (0, 256)]
    parts: list[np.ndarray] = []
    for ch, (n_bins, (lo, hi)) in enumerate(zip(bins, ranges)):
        hist = cv2.calcHist([hsv], [ch], None, [n_bins], [lo, hi]).astype(np.float64).ravel()
        total = hist.sum()
        if total > 0:
            hist /= total
        parts.append(hist)
    return np.concatenate(parts)


def extract_grayscale_statistics(gray: np.ndarray) -> np.ndarray:
    """Compute 14 deterministic grayscale intensity and edge-gradient summary statistics."""
    g = gray.astype(np.float64)
    mean = float(g.mean())
    std = float(g.std())
    g_min = float(g.min())
    g_max = float(g.max())
    p05, p25, p50, p75, p95 = [float(x) for x in np.percentile(g, [5.0, 25.0, 50.0, 75.0, 95.0])]

    if std > 1e-12:
        z = (g - mean) / std
        skew = float(np.mean(z**3))
        kurt = float(np.mean(z**4) - 3.0)
    else:
        skew = 0.0
        kurt = 0.0

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    grad_mean = float(grad_mag.mean())
    grad_std = float(grad_mag.std())

    return np.array(
        [
            mean,
            std,
            g_min,
            g_max,
            p05,
            p25,
            p50,
            p75,
            p95,
            skew,
            kurt,
            lap_var,
            grad_mean,
            grad_std,
        ],
        dtype=np.float64,
    )


def _uniform_lbp_hist(lbp_map: np.ndarray, n_points: int) -> np.ndarray:
    """Compute L1-normalized uniform LBP histogram with fixed P + 2 bins."""
    n_bins = n_points + 2
    hist, _ = np.histogram(lbp_map.ravel(), bins=n_bins, range=(0, n_bins))
    hist_f = hist.astype(np.float64)
    total = hist_f.sum()
    if total > 0:
        hist_f /= total
    return hist_f


def extract_lbp_histograms(
    gray: np.ndarray,
    radius_fine: int = 1,
    points_fine: int = 8,
    radius_coarse: int = 2,
    points_coarse: int = 16,
    grid: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Compute spatial-grid fine uniform LBP plus global coarse uniform LBP histograms."""
    lbp_fine = local_binary_pattern(gray, P=points_fine, R=radius_fine, method="uniform")
    h, w = gray.shape
    rows, cols = grid
    y_edges = np.linspace(0, h, rows + 1, dtype=int)
    x_edges = np.linspace(0, w, cols + 1, dtype=int)

    parts: list[np.ndarray] = []
    for r in range(rows):
        for c in range(cols):
            patch = lbp_fine[y_edges[r] : y_edges[r + 1], x_edges[c] : x_edges[c + 1]]
            parts.append(_uniform_lbp_hist(patch, points_fine))

    lbp_coarse = local_binary_pattern(gray, P=points_coarse, R=radius_coarse, method="uniform")
    parts.append(_uniform_lbp_hist(lbp_coarse, points_coarse))
    return np.concatenate(parts)


def extract_hog_descriptor(
    gray: np.ndarray,
    orientations: int = 9,
    pixels_per_cell: tuple[int, int] = (32, 32),
    cells_per_block: tuple[int, int] = (2, 2),
) -> np.ndarray:
    """Compute deterministic HOG gradient descriptor on grayscale image."""
    vec = hog(
        gray,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return np.asarray(vec, dtype=np.float64)


def extract_features_for_image(rgb: np.ndarray, config: ClassicalFeatureConfig) -> np.ndarray:
    """Extract a 1D finite float64 feature vector for an RGB image under `config`."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb.shape}")

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    parts = [
        extract_hsv_histograms(rgb, bins=config.hsv_bins),
        extract_grayscale_statistics(gray),
        extract_lbp_histograms(
            gray,
            radius_fine=config.lbp_radius_fine,
            points_fine=config.lbp_points_fine,
            radius_coarse=config.lbp_radius_coarse,
            points_coarse=config.lbp_points_coarse,
            grid=config.lbp_grid,
        ),
    ]
    if config.include_hog:
        parts.append(
            extract_hog_descriptor(
                gray,
                orientations=config.hog_orientations,
                pixels_per_cell=config.hog_pixels_per_cell,
                cells_per_block=config.hog_cells_per_block,
            )
        )

    feats = np.concatenate(parts).astype(np.float64)
    if not np.isfinite(feats).all():
        raise ValueError(f"Non-finite features detected for config '{config.name}'")
    return feats
