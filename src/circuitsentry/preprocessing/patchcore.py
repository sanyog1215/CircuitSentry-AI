"""Aspect-preserving preprocessing and ImageNet normalization for PatchCore."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PreprocessGeometry:
    """Tracks original, resized, and padded dimensions for exact unpadding."""

    orig_hw: tuple[int, int]
    resized_hw: tuple[int, int]
    padded_hw: tuple[int, int]


def preprocess_for_patchcore(
    rgb: np.ndarray,
    max_side: int,
    pad_multiple: int = 16,
) -> tuple[torch.Tensor, PreprocessGeometry]:
    """Resize RGB image preserving aspect ratio, pad to multiple, and normalize.

    Uses INTER_AREA when downsampling (or INTER_LINEAR when upsampling), applies
    minimal bottom/right zero-padding to reach a multiple of `pad_multiple` so
    ResNet stride-8/16 feature maps align cleanly, and normalizes with ImageNet
    statistics in float32 CHW tensor format.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got {rgb.shape}")
    if max_side <= 0 or pad_multiple <= 0:
        raise ValueError("max_side and pad_multiple must be positive.")

    orig_h, orig_w = rgb.shape[:2]
    scale = max_side / float(max(orig_h, orig_w))
    res_w = max(1, int(round(orig_w * scale)))
    res_h = max(1, int(round(orig_h * scale)))

    if (res_h, res_w) == (orig_h, orig_w):
        resized = rgb
    else:
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(rgb, (res_w, res_h), interpolation=interp)

    pad_h = ((res_h + pad_multiple - 1) // pad_multiple) * pad_multiple
    pad_w = ((res_w + pad_multiple - 1) // pad_multiple) * pad_multiple

    if (pad_h, pad_w) != (res_h, res_w):
        padded = np.zeros((pad_h, pad_w, 3), dtype=np.uint8)
        padded[:res_h, :res_w] = resized
    else:
        padded = resized

    tensor = torch.from_numpy(padded).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    tensor = (tensor - mean) / std

    geom = PreprocessGeometry(
        orig_hw=(orig_h, orig_w),
        resized_hw=(res_h, res_w),
        padded_hw=(pad_h, pad_w),
    )
    return tensor, geom


def unpad_and_resize_anomaly_map(
    padded_map: np.ndarray,
    geom: PreprocessGeometry,
) -> np.ndarray:
    """Crop padding from a (H_pad, W_pad) anomaly map and resize to original (H, W)."""
    if padded_map.shape != geom.padded_hw:
        raise ValueError(f"Expected map shape {geom.padded_hw}, got {padded_map.shape}")
    res_h, res_w = geom.resized_hw
    orig_h, orig_w = geom.orig_hw
    cropped = padded_map[:res_h, :res_w].astype(np.float32)
    if (res_h, res_w) == (orig_h, orig_w):
        return cropped
    return cv2.resize(cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
