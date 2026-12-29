"""Production-style PatchCore 1% inference engine for CircuitSentry AI."""

from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import torch
import yaml
from PIL import Image, ImageOps, UnidentifiedImageError

from circuitsentry.anomaly_detection.patchcore import (
    chunked_nearest_neighbor_search,
    postprocess_patch_grid_to_orig,
)
from circuitsentry.feature_extraction.patchcore import ResNet18FeatureExtractor
from circuitsentry.preprocessing.patchcore import preprocess_for_patchcore

SUPPORTED_CATEGORIES: tuple[str, ...] = ("pcb1", "pcb2", "pcb3", "pcb4")
SUPPORTED_IMAGE_FORMATS: frozenset[str] = frozenset({"JPEG", "JPG", "PNG", "BMP", "TIFF", "WEBP"})
DECISION_REVIEW = "REVIEW"
DECISION_NO_ALERT = "NO_ALERT_ABOVE_THRESHOLD"

DEFAULT_BUNDLE_DIR = Path("artifacts") / "model_release" / "circuitsentry_v1"

MIN_IMAGE_DIMENSION = 64
SMALL_IMAGE_WARN_MIN_SIDE = 256
SMALL_IMAGE_WARN_MAX_SIDE = 384
BLUR_LAPLACIAN_WARN_THRESHOLD = 15.0
EXTREME_DARK_LUMA_THRESHOLD = 15.0
EXTREME_BRIGHT_LUMA_THRESHOLD = 240.0
EXTREME_CLIP_FRACTION = 0.85


class UnsupportedCategoryError(ValueError):
    """Raised when an unknown or empty PCB category is requested."""


class InvalidInputError(ValueError):
    """Raised when an input image fails format, geometry, corruption, or channel validation."""


class BundleIntegrityError(RuntimeError):
    """Raised when the packaged model release bundle fails schema, dimension, or checksum checks."""


@dataclass(frozen=True)
class ROIConfig:
    """Optional post-inference ROI extension point (disabled by default).

    Enabling ROI filtering alters the validated full-image Phase 3 benchmark pipeline
    and requires independent validation on representative data before production reliance.
    """

    enabled: bool = False
    mode: Literal["none", "normalized_box", "binary_mask"] = "none"
    box_xyxy_norm: tuple[float, float, float, float] | None = None
    mask: np.ndarray | None = None


@dataclass(frozen=True)
class InspectionResult:
    """Typed inspection response contract for CircuitSentryEngine."""

    category: str
    model_name: str
    model_version: str
    anomaly_score: float
    image_threshold: float
    requires_review: bool
    decision: str
    original_width: int
    original_height: int
    inference_latency_ms: float
    anomaly_map: np.ndarray
    anomaly_overlay: np.ndarray
    warnings: tuple[str, ...]
    pixel_threshold: float
    roi_applied: bool = False
    raw_anomaly_map: np.ndarray | None = None


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file without reading giant files into RAM at once."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class _LoadedCategoryState:
    category: str
    memory_bank: torch.Tensor
    img_p95: float
    pix_p99_5: float
    calibration: dict[str, Any]
    metadata: dict[str, Any]


class CircuitSentryEngine:
    """Versioned PatchCore 1% inspection engine loading frozen category memory banks."""

    def __init__(
        self,
        bundle_dir: Path | str = DEFAULT_BUNDLE_DIR,
        device: torch.device | str = "auto",
        verify_checksums: bool = True,
        preload_categories: bool = False,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        if not self.bundle_dir.is_dir():
            raise BundleIntegrityError(f"Model release bundle directory not found: {self.bundle_dir}")

        self.verify_checksums = bool(verify_checksums)
        self.device = self._resolve_device(device)

        self.manifest = self._load_and_validate_manifest()
        self.inference_cfg = self._load_and_validate_inference_config()

        if self.verify_checksums:
            self._verify_bundle_sha256sums()

        self.model_name = str(self.manifest["model_name"])
        self.model_version = str(self.manifest["model_version"])

        prep_cfg = self.manifest["preprocessing"]
        self.max_side = int(prep_cfg["resolution_max_side"])
        self.pad_multiple = int(prep_cfg["pad_multiple"])

        post_cfg = self.manifest["postprocessing"]
        self.gaussian_sigma = float(post_cfg["gaussian_sigma"])
        self.smooth_after_crop = bool(post_cfg["smooth_after_crop"])
        self.nn_chunk_size = int(post_cfg["nn_chunk_size"])
        self.embedding_dim = int(self.manifest["model"]["embedding_dim"])

        backbone_info = self.manifest["backbone"]
        weights_rel = str(backbone_info["weights_path"])
        weights_path = self.bundle_dir / weights_rel
        if not weights_path.is_file():
            raise BundleIntegrityError(f"Packaged backbone weights missing: {weights_path}")
        if self.verify_checksums:
            actual_w_sha = compute_sha256(weights_path)
            expected_w_sha = str(backbone_info["sha256"])
            if actual_w_sha != expected_w_sha:
                raise BundleIntegrityError(
                    f"Backbone weights SHA-256 mismatch: expected {expected_w_sha}, got {actual_w_sha}"
                )

        pool_k = int(self.manifest["model"]["pool_kernel_size"])
        self.extractor = ResNet18FeatureExtractor(
            device=self.device,
            pool_kernel_size=pool_k,
            weights_path=weights_path,
        )
        self.extractor.eval()
        self._lock = threading.RLock()

        self._categories: dict[str, _LoadedCategoryState] = {}
        if preload_categories:
            for cat in SUPPORTED_CATEGORIES:
                self.load_category(cat)

    @staticmethod
    def _resolve_device(device: torch.device | str) -> torch.device:
        if isinstance(device, torch.device):
            if device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA device explicitly requested, but torch.cuda.is_available() is False.")
            return device
        norm = str(device).strip().lower()
        if norm == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if norm.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA device explicitly requested, but torch.cuda.is_available() is False.")
        return torch.device(norm)

    def _load_and_validate_manifest(self) -> dict[str, Any]:
        manifest_path = self.bundle_dir / "manifest.json"
        if not manifest_path.is_file():
            raise BundleIntegrityError(f"Release manifest.json missing at {manifest_path}")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise BundleIntegrityError(f"Corrupt manifest.json: {exc}") from exc

        required_top = {
            "schema_version",
            "model_name",
            "model_version",
            "backbone",
            "model",
            "preprocessing",
            "postprocessing",
            "categories",
            "dependencies",
            "attribution",
        }
        missing = required_top - set(manifest.keys())
        if missing:
            raise BundleIntegrityError(f"manifest.json missing required keys: {sorted(missing)}")

        manifest_cats = set(manifest["categories"].keys())
        if manifest_cats != set(SUPPORTED_CATEGORIES):
            raise BundleIntegrityError(
                f"manifest.json categories mismatch: expected {SUPPORTED_CATEGORIES}, got {sorted(manifest_cats)}"
            )
        if int(manifest["model"]["embedding_dim"]) != 384:
            raise BundleIntegrityError(
                f"Unsupported embedding_dim in manifest: {manifest['model']['embedding_dim']} (expected 384)"
            )
        return manifest

    def _load_and_validate_inference_config(self) -> dict[str, Any]:
        cfg_rel = self.manifest.get("inference_config_path", "configs/inference.yaml")
        cfg_path = self.bundle_dir / str(cfg_rel)
        if not cfg_path.is_file():
            raise BundleIntegrityError(f"Inference config YAML missing: {cfg_path}")
        try:
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise BundleIntegrityError(f"Corrupt inference.yaml: {exc}") from exc
        if not isinstance(cfg, dict):
            raise BundleIntegrityError("inference.yaml must parse to a mapping.")
        return cfg

    def _verify_bundle_sha256sums(self) -> None:
        sums_path = self.bundle_dir / "checksums" / "SHA256SUMS"
        if not sums_path.is_file():
            raise BundleIntegrityError(f"Checksum manifest missing: {sums_path}")
        lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            raise BundleIntegrityError("SHA256SUMS is empty.")
        verified_paths: set[str] = set()
        for line in lines:
            parts = line.split(maxsplit=1)
            if len(parts) != 2:
                raise BundleIntegrityError(f"Malformed line in SHA256SUMS: {line}")
            expected_hex, rel_str = parts[0].lower(), parts[1].strip()
            target = self.bundle_dir / rel_str
            if not target.is_file():
                raise BundleIntegrityError(f"Checksummed file missing from bundle: {rel_str}")
            actual_hex = compute_sha256(target)
            if actual_hex != expected_hex:
                raise BundleIntegrityError(
                    f"SHA-256 verification failed for '{rel_str}': expected {expected_hex}, got {actual_hex}"
                )
            verified_paths.add(rel_str)

        required_rel = {
            "manifest.json",
            str(self.manifest["backbone"]["weights_path"]),
            str(self.manifest.get("inference_config_path", "configs/inference.yaml")),
        }
        for cat_info in self.manifest["categories"].values():
            required_rel.update(
                {
                    str(cat_info["memory_bank_path"]),
                    str(cat_info["calibration_path"]),
                    str(cat_info["metadata_path"]),
                }
            )
        missing_in_sums = required_rel - verified_paths
        if missing_in_sums:
            raise BundleIntegrityError(f"SHA256SUMS omits required bundle files: {sorted(missing_in_sums)}")

    @staticmethod
    def validate_category_name(category: str) -> str:
        """Require explicit selection of one of pcb1..pcb4 without automatic classification."""
        if not isinstance(category, str) or not category.strip():
            raise UnsupportedCategoryError(
                f"Category must be explicitly provided and one of {SUPPORTED_CATEGORIES}."
            )
        norm = category.strip().lower()
        if norm not in SUPPORTED_CATEGORIES:
            raise UnsupportedCategoryError(
                f"Unsupported PCB category '{category}'. Expected one of {SUPPORTED_CATEGORIES}."
            )
        return norm

    def load_category(self, category: str) -> _LoadedCategoryState:
        """Independently load and validate a single PCB category memory bank and calibration."""
        cat = self.validate_category_name(category)
        with self._lock:
            if cat in self._categories:
                return self._categories[cat]

            cat_entry = self.manifest["categories"][cat]
            bank_path = self.bundle_dir / str(cat_entry["memory_bank_path"])
            cal_path = self.bundle_dir / str(cat_entry["calibration_path"])
            meta_path = self.bundle_dir / str(cat_entry["metadata_path"])

            for p in (bank_path, cal_path, meta_path):
                if not p.is_file():
                    raise BundleIntegrityError(f"Category '{cat}' artifact missing: {p}")

            if self.verify_checksums:
                for p, expected_key in (
                    (bank_path, "memory_bank_sha256"),
                    (cal_path, "calibration_sha256"),
                    (meta_path, "metadata_sha256"),
                ):
                    actual = compute_sha256(p)
                    expected = str(cat_entry[expected_key])
                    if actual != expected:
                        raise BundleIntegrityError(
                            f"Checksum mismatch for {cat} file '{p.name}': expected {expected}, got {actual}"
                        )

            cal = json.loads(cal_path.read_text(encoding="utf-8"))
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

            with np.load(bank_path, allow_pickle=False) as npz:
                if "memory_bank" not in npz:
                    raise BundleIntegrityError(f"{bank_path} missing 'memory_bank' array.")
                bank_np = np.asarray(npz["memory_bank"], dtype=np.float32)

            if bank_np.ndim != 2 or bank_np.shape[1] != self.embedding_dim:
                raise BundleIntegrityError(
                    f"{cat} memory_bank shape mismatch: got {bank_np.shape}, expected (K, {self.embedding_dim})"
                )
            expected_rows = int(meta["bank_vectors"])
            if bank_np.shape[0] != expected_rows or bank_np.shape[0] < 1:
                raise BundleIntegrityError(
                    f"{cat} memory_bank vector count mismatch: got {bank_np.shape[0]}, metadata says {expected_rows}"
                )
            if not np.isfinite(bank_np).all():
                raise BundleIntegrityError(f"{cat} memory_bank contains non-finite values.")

            img_p95 = float(cal["image_thresholds"]["p95"])
            pix_p99_5 = float(cal["pixel_thresholds"]["p99.5"])
            bank_tensor = torch.from_numpy(np.ascontiguousarray(bank_np)).to(self.device, dtype=torch.float32)

            state = _LoadedCategoryState(
                category=cat,
                memory_bank=bank_tensor,
                img_p95=img_p95,
                pix_p99_5=pix_p99_5,
                calibration=cal,
                metadata=meta,
            )
            self._categories[cat] = state
            return state

    @property
    def loaded_categories(self) -> tuple[str, ...]:
        """Return currently loaded PCB category identifiers."""
        with self._lock:
            return tuple(sorted(self._categories.keys()))

    @staticmethod
    def _validate_and_to_rgb_uint8(image: np.ndarray | Image.Image | bytes) -> tuple[np.ndarray, list[str]]:
        """Validate in-memory image input cleanly and convert to `(H, W, 3)` uint8 RGB without altering content."""
        warnings_list: list[str] = []

        if image is None:
            raise InvalidInputError("Input image cannot be None.")

        if isinstance(image, (bytes, bytearray)):
            raw_bytes = bytes(image)
            if not raw_bytes:
                raise InvalidInputError("Input image byte stream is empty.")
            try:
                with Image.open(io.BytesIO(raw_bytes)) as probe:
                    fmt = (probe.format or "").upper()
                    if fmt and fmt not in SUPPORTED_IMAGE_FORMATS:
                        raise InvalidInputError(
                            f"Unsupported image format '{fmt}'. Supported: {sorted(SUPPORTED_IMAGE_FORMATS)}"
                        )
                    probe.verify()
                with Image.open(io.BytesIO(raw_bytes)) as decoded:
                    decoded_exif = ImageOps.exif_transpose(decoded)
                    if decoded_exif.mode not in {"RGB", "L", "RGBA", "I;16"}:
                        warnings_list.append(f"converted_color_mode:{decoded_exif.mode}->RGB")
                    rgb = np.asarray(decoded_exif.convert("RGB"), dtype=np.uint8)
            except InvalidInputError:
                raise
            except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
                raise InvalidInputError(f"Corrupt or unreadable encoded image bytes: {exc}") from exc

        elif isinstance(image, Image.Image):
            fmt = (image.format or "").upper()
            if fmt and fmt not in SUPPORTED_IMAGE_FORMATS:
                raise InvalidInputError(
                    f"Unsupported PIL image format '{fmt}'. Supported: {sorted(SUPPORTED_IMAGE_FORMATS)}"
                )
            try:
                image.load()
                if image.mode not in {"RGB", "L", "RGBA"}:
                    warnings_list.append(f"converted_color_mode:{image.mode}->RGB")
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            except (OSError, ValueError) as exc:
                raise InvalidInputError(f"Corrupt or unreadable PIL image: {exc}") from exc

        elif isinstance(image, np.ndarray):
            if image.size == 0:
                raise InvalidInputError("Input NumPy image array is empty.")
            if image.ndim not in (2, 3):
                raise InvalidInputError(
                    f"Expected 2D grayscale or 3D HWC NumPy image, got {image.ndim}D shape {image.shape}."
                )
            if image.ndim == 3 and image.shape[2] not in (3, 4):
                raise InvalidInputError(
                    f"Unexpected channel count {image.shape[2]} in array of shape {image.shape}. Expected 3 (RGB) or 4 (RGBA)."
                )
            if np.issubdtype(image.dtype, np.floating):
                if not np.isfinite(image).all():
                    raise InvalidInputError("Floating-point image array contains NaN or Inf values.")
                max_val = float(np.max(image))
                min_val = float(np.min(image))
                if min_val < 0.0:
                    raise InvalidInputError(f"Floating-point image array has negative pixel values (min={min_val:.4f}).")
                if max_val <= 1.0:
                    arr_u8 = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
                elif max_val <= 255.0:
                    arr_u8 = np.clip(np.round(image), 0, 255).astype(np.uint8)
                else:
                    raise InvalidInputError(
                        f"Floating-point image values exceed [0, 255] range (max={max_val:.2f})."
                    )
            elif image.dtype == np.uint8:
                arr_u8 = np.ascontiguousarray(image)
            else:
                raise InvalidInputError(
                    f"Unsupported NumPy image dtype '{image.dtype}'. Expected uint8 or finite float."
                )

            if arr_u8.ndim == 2:
                warnings_list.append("converted_grayscale_2d_to_rgb")
                rgb = np.stack([arr_u8, arr_u8, arr_u8], axis=-1)
            elif arr_u8.shape[2] == 4:
                warnings_list.append("dropped_alpha_channel_rgba_to_rgb")
                rgb = np.ascontiguousarray(arr_u8[:, :, :3])
            else:
                rgb = np.ascontiguousarray(arr_u8)
        else:
            raise InvalidInputError(
                f"Unsupported image input type '{type(image).__name__}'. Expected numpy.ndarray, PIL.Image.Image, or bytes."
            )

        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
        if orig_h < MIN_IMAGE_DIMENSION or orig_w < MIN_IMAGE_DIMENSION:
            raise InvalidInputError(
                f"Image dimensions ({orig_w}x{orig_h}) are below minimum {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}."
            )
        return rgb, warnings_list

    @staticmethod
    def _collect_quality_warnings(rgb: np.ndarray) -> list[str]:
        """Collect non-blocking image-quality warnings without modifying the input image."""
        warnings_list: list[str] = []
        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])
        if min(orig_h, orig_w) < SMALL_IMAGE_WARN_MIN_SIDE or max(orig_h, orig_w) < SMALL_IMAGE_WARN_MAX_SIDE:
            warnings_list.append(
                f"unusually_small_image:{orig_w}x{orig_h} (max_side<{SMALL_IMAGE_WARN_MAX_SIDE} or min_side<{SMALL_IMAGE_WARN_MIN_SIDE})"
            )

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap_var < BLUR_LAPLACIAN_WARN_THRESHOLD:
            warnings_list.append(
                f"excessive_blur:laplacian_var={lap_var:.2f}<{BLUR_LAPLACIAN_WARN_THRESHOLD}"
            )

        mean_luma = float(np.mean(gray))
        dark_frac = float(np.mean(gray <= 5))
        bright_frac = float(np.mean(gray >= 250))
        if mean_luma < EXTREME_DARK_LUMA_THRESHOLD or dark_frac > EXTREME_CLIP_FRACTION:
            warnings_list.append(
                f"extreme_exposure_dark:mean_luma={mean_luma:.1f},near_black_frac={dark_frac:.2f}"
            )
        elif mean_luma > EXTREME_BRIGHT_LUMA_THRESHOLD or bright_frac > EXTREME_CLIP_FRACTION:
            warnings_list.append(
                f"extreme_exposure_bright:mean_luma={mean_luma:.1f},near_white_frac={bright_frac:.2f}"
            )
        return warnings_list

    @staticmethod
    def _apply_optional_roi(
        full_map: np.ndarray,
        roi_config: ROIConfig,
    ) -> tuple[np.ndarray, float, str]:
        """Optional ROI masking hook (only active when roi_config.enabled=True)."""
        h, w = full_map.shape
        if roi_config.mode == "normalized_box":
            if roi_config.box_xyxy_norm is None:
                raise InvalidInputError("ROIConfig mode='normalized_box' requires box_xyxy_norm.")
            x1f, y1f, x2f, y2f = roi_config.box_xyxy_norm
            if not (0.0 <= x1f < x2f <= 1.0 and 0.0 <= y1f < y2f <= 1.0):
                raise InvalidInputError(f"Invalid normalized ROI box {roi_config.box_xyxy_norm}.")
            x1, x2 = int(round(x1f * w)), int(round(x2f * w))
            y1, y2 = int(round(y1f * h)), int(round(y2f * h))
            roi_mask = np.zeros((h, w), dtype=bool)
            roi_mask[y1:max(y1 + 1, y2), x1:max(x1 + 1, x2)] = True
        elif roi_config.mode == "binary_mask":
            if roi_config.mask is None:
                raise InvalidInputError("ROIConfig mode='binary_mask' requires mask array.")
            m_arr = np.asarray(roi_config.mask)
            if m_arr.shape != (h, w):
                raise InvalidInputError(f"ROI mask shape {m_arr.shape} must match image shape {(h, w)}.")
            roi_mask = m_arr > 0
            if not np.any(roi_mask):
                raise InvalidInputError("ROI binary mask has zero foreground pixels.")
        else:
            raise InvalidInputError(f"Unsupported ROIConfig mode '{roi_config.mode}' when enabled=True.")

        masked_map = np.where(roi_mask, full_map, 0.0).astype(np.float32)
        roi_score = float(np.max(full_map[roi_mask]))
        notice = (
            "roi_enabled_unvalidated_pipeline: ROI masking alters the frozen Phase 3 full-image benchmark "
            "behavior and requires independent validation on new data."
        )
        return masked_map, roi_score, notice

    @staticmethod
    def render_anomaly_overlay(
        rgb: np.ndarray,
        anomaly_map: np.ndarray,
        alpha: float = 0.45,
    ) -> np.ndarray:
        """Render deterministic JET heatmap blended cleanly over RGB image."""
        vmin = float(np.percentile(anomaly_map, 5.0))
        vmax = float(np.percentile(anomaly_map, 99.8))
        norm = np.clip((anomaly_map - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
        heat_bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        blended = (1.0 - alpha) * rgb.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

    @torch.no_grad()
    def inspect(
        self,
        image: np.ndarray | Image.Image | bytes,
        category: str,
        roi_config: ROIConfig | None = None,
    ) -> InspectionResult:
        """Inspect one in-memory PCB image for the explicitly specified category."""
        cat_state = self.load_category(category)
        rgb, input_warnings = self._validate_and_to_rgb_uint8(image)
        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])

        quality_warnings = self._collect_quality_warnings(rgb)
        all_warnings = input_warnings + quality_warnings

        img_tensor, geom = preprocess_for_patchcore(
            rgb,
            max_side=self.max_side,
            pad_multiple=self.pad_multiple,
        )
        batch_tensor = img_tensor.unsqueeze(0)
        with self._lock:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()

            patches, grid_hw = self.extractor.extract_patch_embeddings(batch_tensor)

            min_dists, _ = chunked_nearest_neighbor_search(
                query=patches,
                bank=cat_state.memory_bank,
                chunk_size=self.nn_chunk_size,
            )
            if not torch.isfinite(min_dists).all():
                raise RuntimeError("Non-finite nearest-neighbor distances encountered during inference.")

            h2, w2 = grid_hw
            patch_grid = min_dists.reshape(1, 1, h2, w2)
            raw_score = float(patch_grid.max().item())

            full_map = postprocess_patch_grid_to_orig(
                patch_grid=patch_grid,
                padded_hw=geom.padded_hw,
                resized_hw=geom.resized_hw,
                orig_hw=geom.orig_hw,
                gaussian_sigma=self.gaussian_sigma,
                smooth_after_crop=self.smooth_after_crop,
            )[0]

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if not (np.isfinite(raw_score) and np.isfinite(full_map).all()):
            raise RuntimeError("Non-finite anomaly score or anomaly map encountered during inference.")

        roi_applied = False
        raw_diag_map: np.ndarray | None = full_map
        active_map = full_map
        active_score = raw_score

        if roi_config is not None and roi_config.enabled:
            active_map, active_score, roi_notice = self._apply_optional_roi(full_map, roi_config)
            all_warnings.append(roi_notice)
            roi_applied = True

        overlay = self.render_anomaly_overlay(rgb, active_map)
        threshold = cat_state.img_p95
        requires_review = bool(active_score >= threshold)
        decision = DECISION_REVIEW if requires_review else DECISION_NO_ALERT

        return InspectionResult(
            category=cat_state.category,
            model_name=self.model_name,
            model_version=self.model_version,
            anomaly_score=active_score,
            image_threshold=threshold,
            requires_review=requires_review,
            decision=decision,
            original_width=orig_w,
            original_height=orig_h,
            inference_latency_ms=latency_ms,
            anomaly_map=active_map,
            anomaly_overlay=overlay,
            warnings=tuple(all_warnings),
            pixel_threshold=cat_state.pix_p99_5,
            roi_applied=roi_applied,
            raw_anomaly_map=raw_diag_map,
        )
