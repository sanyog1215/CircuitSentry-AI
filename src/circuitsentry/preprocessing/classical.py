"""Aspect-preserving preprocessing utilities for classical CV baselines."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def load_rgb_image(image_path: Path) -> np.ndarray:
    """Load an image from disk as an RGB uint8 NumPy array."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    with Image.open(image_path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def resize_aspect_preserving(
    rgb: np.ndarray,
    max_side: int,
    pad_to_square: bool = False,
    pad_value: int = 0,
) -> np.ndarray:
    """Resize an RGB image while preserving its aspect ratio.

    Scales the longer side to `max_side` using INTER_AREA when downsampling or
    INTER_LINEAR when upsampling. Optionally pads centered to `(max_side, max_side)`
    without stretching geometry.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got shape {rgb.shape}")
    if max_side <= 0:
        raise ValueError(f"max_side must be positive, got {max_side}")

    h, w = rgb.shape[:2]
    if max(h, w) == max_side:
        resized = rgb.copy()
    else:
        scale = max_side / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)

    if not pad_to_square:
        return resized

    rh, rw = resized.shape[:2]
    canvas = np.full((max_side, max_side, 3), fill_value=pad_value, dtype=resized.dtype)
    y_off = (max_side - rh) // 2
    x_off = (max_side - rw) // 2
    canvas[y_off : y_off + rh, x_off : x_off + rw] = resized
    return canvas
