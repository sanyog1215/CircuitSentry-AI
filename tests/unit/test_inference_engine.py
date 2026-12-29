"""Unit tests for CircuitSentryEngine, manifest/checksum guards, input quality, and ROI hook."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from torchvision.models import resnet18

from circuitsentry.inference import (
    DECISION_NO_ALERT,
    DECISION_REVIEW,
    SUPPORTED_CATEGORIES,
    BundleIntegrityError,
    CircuitSentryEngine,
    InvalidInputError,
    ROIConfig,
    UnsupportedCategoryError,
)
from circuitsentry.preprocessing.patchcore import IMAGENET_MEAN, IMAGENET_STD


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_synthetic_bundle(bundle_dir: Path, img_p95: float = 5.0) -> Path:
    """Create a tiny valid circuitsentry_v1-format bundle offline in tmp_path."""
    (bundle_dir / "backbone").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "configs").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "checksums").mkdir(parents=True, exist_ok=True)

    # Save an uninitialized ResNet18 state_dict (no network download)
    model = resnet18(weights=None)
    w_path = bundle_dir / "backbone" / "resnet18_imagenet1k_v1.pth"
    torch.save(model.state_dict(), w_path)
    w_sha = _sha256(w_path)

    inf_cfg = {
        "model_name": "circuitsentry_patchcore_1pct",
        "model_version": "1.0.0",
        "supported_categories": list(SUPPORTED_CATEGORIES),
        "preprocessing": {
            "aspect_preserving": True,
            "resolution_max_side": 128,
            "pad_multiple": 16,
            "imagenet_mean": list(IMAGENET_MEAN),
            "imagenet_std": list(IMAGENET_STD),
        },
        "postprocessing": {
            "nn_chunk_size": 512,
            "smooth_after_crop": True,
            "gaussian_sigma": 2.0,
        },
    }
    inf_cfg_path = bundle_dir / "configs" / "inference.yaml"
    inf_cfg_path.write_text(yaml.safe_dump(inf_cfg, sort_keys=False), encoding="utf-8")

    rng = np.random.default_rng(123)
    cat_entries: dict[str, dict] = {}
    for idx, cat in enumerate(SUPPORTED_CATEGORIES):
        cat_dir = bundle_dir / "categories" / cat
        cat_dir.mkdir(parents=True, exist_ok=True)
        bank = (rng.normal(size=(12, 384)) + idx * 0.25).astype(np.float32)
        bank_path = cat_dir / "memory_bank.npz"
        np.savez(bank_path, memory_bank=bank, coreset_indices=np.arange(12, dtype=np.int64))

        cal = {
            "category": cat,
            "image_thresholds": {"p95": float(img_p95), "p97.5": float(img_p95 + 1.0), "p99": float(img_p95 + 2.0)},
            "pixel_thresholds": {"p99": float(img_p95 * 0.8), "p99.5": float(img_p95 * 0.9)},
        }
        cal_path = cat_dir / "calibration.json"
        cal_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")

        meta = {
            "category": cat,
            "bank_vectors": 12,
            "embedding_dim": 384,
        }
        meta_path = cat_dir / "metadata.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

        cat_entries[cat] = {
            "memory_bank_path": f"categories/{cat}/memory_bank.npz",
            "memory_bank_sha256": _sha256(bank_path),
            "calibration_path": f"categories/{cat}/calibration.json",
            "calibration_sha256": _sha256(cal_path),
            "metadata_path": f"categories/{cat}/metadata.json",
            "metadata_sha256": _sha256(meta_path),
            "bank_shape": [12, 384],
            "val_p95_threshold": float(img_p95),
            "pix_p99_5_threshold": float(img_p95 * 0.9),
        }

    manifest = {
        "schema_version": "1.0.0",
        "model_name": "circuitsentry_patchcore_1pct",
        "model_version": "1.0.0",
        "inference_config_path": "configs/inference.yaml",
        "backbone": {
            "name": "resnet18",
            "weights_path": "backbone/resnet18_imagenet1k_v1.pth",
            "sha256": w_sha,
        },
        "model": {
            "embedding_dim": 384,
            "pool_kernel_size": 3,
        },
        "preprocessing": inf_cfg["preprocessing"],
        "postprocessing": inf_cfg["postprocessing"],
        "categories": cat_entries,
        "dependencies": {"python": "3.12.10"},
        "attribution": {"dataset_license": "CC BY 4.0"},
    }
    manifest_path = bundle_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    files = sorted(
        p for p in bundle_dir.rglob("*")
        if p.is_file() and p.relative_to(bundle_dir).as_posix() != "checksums/SHA256SUMS"
    )
    sums = [f"{_sha256(p)}  {p.relative_to(bundle_dir).as_posix()}" for p in files]
    (bundle_dir / "checksums" / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return bundle_dir


def test_bundle_manifest_checksum_and_dimension_guards(tmp_path: Path) -> None:
    bundle = _build_synthetic_bundle(tmp_path / "b1")
    engine = CircuitSentryEngine(bundle, device="cpu", verify_checksums=True, preload_categories=False)
    assert engine.loaded_categories == ()

    # Independent category loading: pcb2 stays unloaded when only pcb1 is loaded
    engine.load_category("pcb1")
    assert engine.loaded_categories == ("pcb1",)

    # Unsupported / empty category rejected
    with pytest.raises(UnsupportedCategoryError):
        engine.load_category("pcb99")
    with pytest.raises(UnsupportedCategoryError):
        engine.load_category("")

    # Missing manifest key rejected
    b_bad_manifest = _build_synthetic_bundle(tmp_path / "b_bad_manifest")
    m = json.loads((b_bad_manifest / "manifest.json").read_text(encoding="utf-8"))
    del m["backbone"]
    (b_bad_manifest / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    with pytest.raises(BundleIntegrityError):
        CircuitSentryEngine(b_bad_manifest, device="cpu", verify_checksums=False)

    # Checksum tamper detection
    b_tamper = _build_synthetic_bundle(tmp_path / "b_tamper")
    cal_p = b_tamper / "categories" / "pcb2" / "calibration.json"
    cal_p.write_text(cal_p.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(BundleIntegrityError):
        CircuitSentryEngine(b_tamper, device="cpu", verify_checksums=True)

    # Wrong memory-bank embedding dim detected cleanly
    b_dim = _build_synthetic_bundle(tmp_path / "b_dim")
    bad_bank = np.zeros((12, 128), dtype=np.float32)
    np.savez(b_dim / "categories" / "pcb3" / "memory_bank.npz", memory_bank=bad_bank)
    with pytest.raises(BundleIntegrityError):
        e_dim = CircuitSentryEngine(b_dim, device="cpu", verify_checksums=False)
        e_dim.load_category("pcb3")


def test_input_validation_warnings_decisions_roi_and_determinism(tmp_path: Path) -> None:
    # Threshold 0.0 -> REVIEW, Threshold 1e6 -> NO_ALERT_ABOVE_THRESHOLD
    b_low = _build_synthetic_bundle(tmp_path / "b_low", img_p95=0.0)
    b_high = _build_synthetic_bundle(tmp_path / "b_high", img_p95=1.0e6)

    eng_rev = CircuitSentryEngine(b_low, device="cpu", verify_checksums=True)
    eng_ok = CircuitSentryEngine(b_high, device="cpu", verify_checksums=True)

    rng = np.random.default_rng(9)
    sharp_rgb = rng.integers(30, 220, size=(280, 400, 3), dtype=np.uint8)

    res1 = eng_rev.inspect(sharp_rgb, category="pcb1")
    res2 = eng_rev.inspect(sharp_rgb, category="pcb1")
    assert res1.original_height == 280 and res1.original_width == 400
    assert res1.anomaly_map.shape == (280, 400) and res1.anomaly_map.dtype == np.float32
    assert res1.anomaly_overlay.shape == (280, 400, 3) and res1.anomaly_overlay.dtype == np.uint8
    assert res1.requires_review is True
    assert res1.decision == DECISION_REVIEW
    assert np.isfinite(res1.anomaly_score) and np.isfinite(res1.anomaly_map).all()
    assert abs(res1.anomaly_score - res2.anomaly_score) <= 1e-6
    assert res1.roi_applied is False

    res_no_alert = eng_ok.inspect(Image.fromarray(sharp_rgb), category="pcb2")
    assert res_no_alert.requires_review is False
    assert res_no_alert.decision == DECISION_NO_ALERT

    # Valid encoded PNG bytes accepted cleanly
    buf = io.BytesIO()
    Image.fromarray(sharp_rgb).save(buf, format="PNG")
    res_bytes = eng_ok.inspect(buf.getvalue(), category="pcb2")
    assert res_bytes.original_shape if hasattr(res_bytes, "original_shape") else (
        res_bytes.original_height == 280 and res_bytes.original_width == 400
    )

    # Grayscale & RGBA converted with warnings (no crash)
    res_gray = eng_ok.inspect(sharp_rgb[:, :, 0], category="pcb1")
    assert any("grayscale" in w for w in res_gray.warnings)
    rgba = np.dstack([sharp_rgb, np.full((280, 400), 255, dtype=np.uint8)])
    res_rgba = eng_ok.inspect(rgba, category="pcb1")
    assert any("rgba" in w for w in res_rgba.warnings)

    # Quality warnings for blur, small image, extreme dark / bright
    small_blur_dark = np.full((120, 140, 3), 4, dtype=np.uint8)
    res_w = eng_ok.inspect(small_blur_dark, category="pcb3")
    assert any("unusually_small_image" in w for w in res_w.warnings)
    assert any("excessive_blur" in w for w in res_w.warnings)
    assert any("extreme_exposure_dark" in w for w in res_w.warnings)

    # Optional ROI extension point: disabled by default; when enabled preserves raw_anomaly_map and adds warning
    roi = ROIConfig(enabled=True, mode="normalized_box", box_xyxy_norm=(0.25, 0.25, 0.75, 0.75))
    res_roi = eng_ok.inspect(sharp_rgb, category="pcb1", roi_config=roi)
    assert res_roi.roi_applied is True
    assert res_roi.raw_anomaly_map is not None
    assert float(res_roi.anomaly_map[0, 0]) == 0.0
    assert any("roi_enabled_unvalidated_pipeline" in w for w in res_roi.warnings)

    # Invalid inputs raise InvalidInputError
    for bad in (
        None,
        np.empty((0, 0, 3), dtype=np.uint8),
        np.zeros((32, 32, 3), dtype=np.uint8),
        np.zeros((128, 128, 5), dtype=np.uint8),
        np.full((128, 128, 3), np.nan, dtype=np.float32),
        b"not-a-valid-image-stream",
    ):
        with pytest.raises(InvalidInputError):
            eng_ok.inspect(bad, category="pcb1")

    # Unsupported GIF format rejected
    gif_buf = io.BytesIO()
    Image.fromarray(sharp_rgb).save(gif_buf, format="GIF")
    with pytest.raises(InvalidInputError):
        eng_ok.inspect(gif_buf.getvalue(), category="pcb1")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_and_cpu_parity_on_synthetic_bundle(tmp_path: Path) -> None:
    bundle = _build_synthetic_bundle(tmp_path / "b_cuda", img_p95=5.0)
    eng_cpu = CircuitSentryEngine(bundle, device="cpu", verify_checksums=True)
    eng_gpu = CircuitSentryEngine(bundle, device="cuda", verify_checksums=True)
    rgb = np.random.default_rng(7).integers(20, 230, size=(200, 300, 3), dtype=np.uint8)
    r_cpu = eng_cpu.inspect(rgb, category="pcb4")
    r_gpu = eng_gpu.inspect(rgb, category="pcb4")
    assert np.isclose(r_cpu.anomaly_score, r_gpu.anomaly_score, rtol=1e-3, atol=2e-3)
    assert np.allclose(r_cpu.anomaly_map, r_gpu.anomaly_map, rtol=1e-3, atol=2e-3)
