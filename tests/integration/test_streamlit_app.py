"""Automated UI, workflow, safety, caching, and concurrency tests for the Streamlit application."""

from __future__ import annotations

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from PIL import Image, ImageDraw
from streamlit.testing.v1 import AppTest
from torchvision.models import resnet18

from app.components.config import CATEGORY_DISPLAY_MAP, INDUSTRIAL_CSS
from app.components.design_tokens import BENCHMARK_HIGHLIGHTS, COLORS, GRADIENTS, PALETTE, SPACING
from app.components.model_loader import _load_cached_engine_instance
from app.components.navigation import NAV_INSPECT, NAV_MODEL_INTEL, NAV_OVERVIEW
from app.components.rendering import render_continuous_heatmap
from app.components.validation import validate_uploaded_bytes
from circuitsentry.inference import (
    DECISION_NO_ALERT,
    DECISION_REVIEW,
    SUPPORTED_CATEGORIES,
    UNSUPPORTED_IMAGE_USER_MESSAGE,
    CircuitSentryEngine,
    InvalidInputError,
    ValidationStatus,
)
from circuitsentry.preprocessing.patchcore import IMAGENET_MEAN, IMAGENET_STD

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_FILE = str(PROJECT_ROOT / "app" / "streamlit_app.py")
REAL_BUNDLE_DIR = PROJECT_ROOT / "artifacts" / "model_release" / "circuitsentry_v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_png_bytes(width: int = 384, height: int = 288, seed: int = 42) -> bytes:
    arr = np.random.default_rng(seed).integers(35, 220, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_pcb_like_png_bytes(width: int = 420, height: int = 320, seed: int = 42) -> bytes:
    """Create a synthetic textured board-on-mat PNG with centered component density for structural UI tests."""
    rng = np.random.default_rng(seed)
    # Textured workbench mat background (natural spatial autocorrelation, not flat UI)
    noise = rng.normal(0.0, 14.0, size=(height, width, 3))
    mat = np.clip(78.0 + cv2.GaussianBlur(noise, (5, 5), 1.2), 20, 230).astype(np.uint8)

    # Centered board region (green/blue solder mask with rich angled/circular/pad component textures)
    bx1, by1 = int(width * 0.16), int(height * 0.16)
    bx2, by2 = int(width * 0.84), int(height * 0.84)
    cv2.rectangle(mat, (bx1, by1), (bx2, by2), (24, 98, 56), thickness=-1)

    # Add dense SMD pads, circular transducers/vias, and diagonal copper traces inside center
    step_x = max(12, (bx2 - bx1) // 9)
    step_y = max(12, (by2 - by1) // 7)
    for y in range(by1 + 10, by2 - 10, step_y):
        for x in range(bx1 + 10, bx2 - 10, step_x):
            cv2.circle(mat, (x, y), max(2, min(step_x, step_y) // 4), (205, 210, 215), thickness=2)
            cv2.line(mat, (x, y), (min(bx2 - 4, x + step_x // 2), min(by2 - 4, y + step_y // 2)), (180, 195, 110), 1)
    cv2.circle(mat, (int(width * 0.36), int(height * 0.5)), max(10, min(width, height) // 8), (195, 200, 208), 3)
    cv2.circle(mat, (int(width * 0.64), int(height * 0.5)), max(10, min(width, height) // 8), (195, 200, 208), 3)

    buf = io.BytesIO()
    Image.fromarray(mat).save(buf, format="PNG")
    return buf.getvalue()


def _make_dashboard_screenshot_png_bytes(dark: bool = False) -> bytes:
    """Create a synthetic CircuitSentry UI screenshot matching the reported Phase 4E defect."""
    bg = (234, 246, 255) if not dark else (10, 31, 68)
    card = (255, 255, 255) if not dark else (13, 62, 124)
    txt = (10, 31, 68) if not dark else (234, 246, 255)
    im = Image.new("RGB", (1280, 720), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 250, 720], fill=(10, 31, 68))
    for y in range(70, 360, 70):
        d.rounded_rectangle([20, y, 230, y + 50], radius=8, fill=(13, 62, 124), outline=(91, 175, 249))
        d.text((34, y + 16), f"Status Card {y}", fill=(234, 246, 255))
    d.rectangle([270, 18, 1250, 74], fill=card, outline=(91, 175, 249))
    d.text((295, 38), "CIRCUITSENTRY AI  |  Overview   Inspect PCB   Model Intelligence", fill=txt)
    d.rounded_rectangle([270, 96, 1250, 680], radius=12, fill=card, outline=(91, 175, 249))
    d.text((300, 125), "Inspection Result: REVIEW", fill=txt)
    for x in (300, 540, 780, 1020):
        d.rounded_rectangle([x, 170, x + 210, 250], radius=8, fill=bg, outline=(91, 175, 249))
        d.text((x + 18, 200), "Score: 2.1540", fill=txt)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _build_ui_test_bundle(bundle_dir: Path, img_p95: float) -> Path:
    """Create a lightweight valid circuitsentry_v1 bundle in tmp_path for deterministic AppTest runs."""
    (bundle_dir / "backbone").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "configs").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "checksums").mkdir(parents=True, exist_ok=True)

    w_path = bundle_dir / "backbone" / "resnet18_imagenet1k_v1.pth"
    torch.save(resnet18(weights=None).state_dict(), w_path)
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

    rng = np.random.default_rng(7)
    cat_entries: dict[str, dict] = {}
    for idx, cat in enumerate(SUPPORTED_CATEGORIES):
        cdir = bundle_dir / "categories" / cat
        cdir.mkdir(parents=True, exist_ok=True)
        bank = (rng.normal(size=(10, 384)) + idx * 0.2).astype(np.float32)
        b_path = cdir / "memory_bank.npz"
        np.savez(b_path, memory_bank=bank, coreset_indices=np.arange(10, dtype=np.int64))

        cal = {
            "category": cat,
            "image_thresholds": {"p95": float(img_p95), "p97.5": float(img_p95 + 1.0), "p99": float(img_p95 + 2.0)},
            "pixel_thresholds": {"p99": float(img_p95 * 0.8), "p99.5": float(img_p95 * 0.9)},
        }
        c_path = cdir / "calibration.json"
        c_path.write_text(json.dumps(cal, indent=2), encoding="utf-8")

        m_path = cdir / "metadata.json"
        m_path.write_text(json.dumps({"category": cat, "bank_vectors": 10, "embedding_dim": 384}, indent=2), encoding="utf-8")

        cat_entries[cat] = {
            "memory_bank_path": f"categories/{cat}/memory_bank.npz",
            "memory_bank_sha256": _sha256(b_path),
            "calibration_path": f"categories/{cat}/calibration.json",
            "calibration_sha256": _sha256(c_path),
            "metadata_path": f"categories/{cat}/metadata.json",
            "metadata_sha256": _sha256(m_path),
            "bank_shape": [10, 384],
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
        "model": {"embedding_dim": 384, "pool_kernel_size": 3},
        "preprocessing": inf_cfg["preprocessing"],
        "postprocessing": inf_cfg["postprocessing"],
        "categories": cat_entries,
        "dependencies": {"python": "3.12.10"},
        "attribution": {"dataset_license": "CC BY 4.0"},
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (bundle_dir / "README.md").write_text("Test bundle", encoding="utf-8")

    files = sorted(
        p for p in bundle_dir.rglob("*")
        if p.is_file() and p.relative_to(bundle_dir).as_posix() != "checksums/SHA256SUMS"
    )
    sums = [f"{_sha256(p)}  {p.relative_to(bundle_dir).as_posix()}" for p in files]
    (bundle_dir / "checksums" / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    return bundle_dir


def _go_to_inspect(at: AppTest) -> None:
    """Navigate from Overview landing page to Inspect PCB via query parameter routing."""
    md_text = "\n".join(m.value for m in at.markdown)
    assert 'href="?page=inspect"' in md_text
    at.query_params["page"] = "inspect"
    at.run(timeout=30)


def _click_inspect_action(at: AppTest) -> None:
    """Click the primary Inspect PCB action button (distinct from cs_nav_inspect tab)."""
    btn = next(b for b in at.button if b.key == "cs_btn_inspect")
    assert btn.label == "Inspect PCB"
    assert btn.disabled is False
    btn.click().run(timeout=30)


def test_app_startup_explicit_category_and_upload_gating(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bundle = _build_ui_test_bundle(tmp_path / "ui_bundle_ok", img_p95=1.0e6)
    monkeypatch.setenv("CIRCUITSENTRY_BUNDLE_DIR", str(bundle))

    at = AppTest.from_file(APP_FILE).run(timeout=30)
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert at.session_state["cs_active_section"] == NAV_OVERVIEW
    assert len(at.sidebar.selectbox) == 0
    assert at.session_state["cs_selected_category"] == "pcb1"
    assert at.session_state["cs_result"] is None

    _go_to_inspect(at)
    assert at.session_state["cs_active_section"] == NAV_INSPECT
    assert at.sidebar.selectbox[0].value == "pcb1"
    assert list(at.sidebar.selectbox[0].options) == [CATEGORY_DISPLAY_MAP[c] for c in SUPPORTED_CATEGORIES]

    # Upload a structured PCB-like image with suspicious path-traversal long filename: MUST NOT run inference yet
    pcb_bytes = _make_pcb_like_png_bytes(width=420, height=320)
    evil_long_name = "../../etc/passwd/very_long_circuit_board_capture_sample_000123456789.png"
    at.file_uploader[0].upload(evil_long_name, pcb_bytes, "image/png").run(timeout=30)

    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert at.session_state["cs_result"] is None
    assert at.session_state["cs_inspection_performed"] is False
    assert at.session_state["cs_validation_result"].status == ValidationStatus.ACCEPTED

    # Switch category explicitly -> remains gated until Inspect PCB is clicked
    at.sidebar.selectbox[0].set_value("pcb2").run(timeout=30)
    assert at.sidebar.selectbox[0].value == "pcb2"
    assert at.session_state["cs_result"] is None
    assert at.session_state["cs_inspection_performed"] is False

    # Trigger explicit Inspect PCB
    _click_inspect_action(at)

    assert len(at.exception) == 0
    assert at.session_state["cs_inspection_performed"] is True
    res = at.session_state["cs_result"]
    assert res is not None
    assert res.category == "pcb2"
    assert res.decision == DECISION_NO_ALERT
    assert res.requires_review is False
    assert res.original_width == 420 and res.original_height == 320
    assert res.anomaly_map.shape == (320, 420)
    assert res.anomaly_overlay.shape == (320, 420, 3)

    heat_rgb = render_continuous_heatmap(res.anomaly_map)
    assert heat_rgb.shape == (320, 420, 3) and heat_rgb.dtype == np.uint8

    # Category switch clears stale displayed result
    at.sidebar.selectbox[0].set_value("pcb3").run(timeout=30)
    assert at.session_state["cs_result"] is None
    assert at.session_state["cs_inspection_performed"] is False

    # Inspect on pcb3, then verify Clear Inspection wipes session result
    _click_inspect_action(at)
    assert at.session_state["cs_result"] is not None
    next(b for b in at.button if b.key == "cs_btn_clear").click().run(timeout=30)
    assert at.session_state["cs_result"] is None
    assert at.session_state["cs_inspection_performed"] is False


def test_app_review_threshold_and_metadata_rendering(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bundle = _build_ui_test_bundle(tmp_path / "ui_bundle_review", img_p95=0.0)
    monkeypatch.setenv("CIRCUITSENTRY_BUNDLE_DIR", str(bundle))

    at = AppTest.from_file(APP_FILE).run(timeout=30)
    _go_to_inspect(at)
    pcb_bytes = _make_pcb_like_png_bytes(width=400, height=300)
    at.file_uploader[0].upload("pcb_sample.png", pcb_bytes, "image/png").run(timeout=30)
    _click_inspect_action(at)

    res = at.session_state["cs_result"]
    assert res is not None
    assert res.requires_review is True
    assert res.decision == DECISION_REVIEW
    md_text = "\n".join(m.value for m in at.markdown)
    assert "REVIEW" in md_text
    assert "not exact defect boundaries" in md_text
    assert "pcb1" in md_text
    assert "ResNet18" in md_text
    assert "400 x 300" in md_text


def test_app_screenshot_rejection_blocks_inference_and_displays_exact_message(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Phase 4E critical defect guard: uploading a CircuitSentry screenshot must be blocked before PatchCore."""
    bundle = _build_ui_test_bundle(tmp_path / "ui_bundle_screenshot_gate", img_p95=0.0)
    monkeypatch.setenv("CIRCUITSENTRY_BUNDLE_DIR", str(bundle))

    at = AppTest.from_file(APP_FILE).run(timeout=30)
    _go_to_inspect(at)

    # First run a valid inspection so we also verify stale results are wiped by a rejected upload
    at.file_uploader[0].upload("valid_board.png", _make_pcb_like_png_bytes(420, 320), "image/png").run(timeout=30)
    _click_inspect_action(at)
    assert at.session_state["cs_result"] is not None
    assert at.session_state["cs_inspection_performed"] is True

    # Now upload a screenshot of the CircuitSentry UI
    screenshot_bytes = _make_dashboard_screenshot_png_bytes(dark=False)
    at.file_uploader[0].upload("circuitsentry_screenshot.png", screenshot_bytes, "image/png").run(timeout=30)

    v_res = at.session_state["cs_validation_result"]
    assert v_res is not None
    assert v_res.status == ValidationStatus.UNSUPPORTED_CONTENT
    assert v_res.is_blocked is True
    assert v_res.inspection_performed is False
    assert at.session_state["cs_result"] is None
    assert at.session_state["cs_inspection_performed"] is False

    inspect_btn = next(b for b in at.button if b.key == "cs_btn_inspect")
    assert inspect_btn.disabled is True

    md_text = "\n".join(m.value for m in at.markdown)
    assert "Unsupported image detected." in md_text
    assert "No AI inspection was performed and no anomaly score was generated." in md_text
    assert "cs-val-unsupported" in md_text
    assert "<div class='cs-decision-review'" not in md_text
    assert "REVIEW REQUIRED" not in md_text
    assert UNSUPPORTED_IMAGE_USER_MESSAGE.splitlines()[0] in md_text

    # Random noise is also blocked
    at.file_uploader[0].upload("random_noise.png", _make_png_bytes(400, 300), "image/png").run(timeout=30)
    assert at.session_state["cs_validation_result"].status == ValidationStatus.UNSUPPORTED_CONTENT
    assert next(b for b in at.button if b.key == "cs_btn_inspect").disabled is True
    assert at.session_state["cs_result"] is None


def test_app_corrupt_upload_and_tampered_bundle_handling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bundle_ok = _build_ui_test_bundle(tmp_path / "ui_bundle_corrupt_upload", img_p95=5.0)
    monkeypatch.setenv("CIRCUITSENTRY_BUNDLE_DIR", str(bundle_ok))
    at = AppTest.from_file(APP_FILE).run(timeout=30)
    _go_to_inspect(at)
    at.file_uploader[0].upload("broken.png", b"not-a-png-header", "image/png").run(timeout=30)
    assert len(at.error) >= 1
    assert "validation failed" in at.error[0].value.lower()
    assert at.session_state["cs_result"] is None

    bundle_bad = _build_ui_test_bundle(tmp_path / "ui_bundle_tampered", img_p95=5.0)
    cal_file = bundle_bad / "categories" / "pcb1" / "calibration.json"
    cal_file.write_text(cal_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    monkeypatch.setenv("CIRCUITSENTRY_BUNDLE_DIR", str(bundle_bad))
    at_bad = AppTest.from_file(APP_FILE).run(timeout=30)
    assert len(at_bad.error) >= 1
    assert "initialization failed" in at_bad.error[0].value.lower()
    md_bad = "\n".join(m.value for m in at_bad.markdown)
    assert "System Online" not in md_bad
    assert "Offline · " in md_bad


def test_upload_validation_unit_checks_and_no_disk_persistence() -> None:
    with pytest.raises(InvalidInputError):
        validate_uploaded_bytes(b"", "empty.png")
    with pytest.raises(InvalidInputError):
        validate_uploaded_bytes(b"corrupt", "bad.jpg")
    with pytest.raises(InvalidInputError):
        validate_uploaded_bytes(_make_png_bytes(400, 300), "script.exe")
    with pytest.raises(InvalidInputError):
        validate_uploaded_bytes(_make_png_bytes(32, 32), "tiny.png")
    with pytest.raises(InvalidInputError):
        validate_uploaded_bytes(b"x" * 1024, "too_big.png", max_bytes=512)

    raw_before = sum(1 for _ in (PROJECT_ROOT / "data" / "raw").rglob("*") if _.is_file())
    parsed = validate_uploaded_bytes(_make_pcb_like_png_bytes(384, 256), r"..\..\unsafe\path\long_board_name.png")
    assert parsed.display_name == "long_board_name.png"
    assert parsed.width == 384 and parsed.height == 256
    raw_after = sum(1 for _ in (PROJECT_ROOT / "data" / "raw").rglob("*") if _.is_file())
    assert raw_before == raw_after


def test_resource_caching_and_concurrent_inspection_safety(tmp_path: Path) -> None:
    bundle = _build_ui_test_bundle(tmp_path / "ui_bundle_concurrent", img_p95=5.0)
    eng1 = _load_cached_engine_instance(str(bundle.resolve()))
    eng2 = _load_cached_engine_instance(str(bundle.resolve()))
    assert eng1 is eng2
    assert eng1.loaded_categories == SUPPORTED_CATEGORIES

    payloads = [
        ("pcb1", _make_pcb_like_png_bytes(300, 240, seed=1)),
        ("pcb2", _make_pcb_like_png_bytes(320, 240, seed=2)),
        ("pcb3", _make_pcb_like_png_bytes(360, 240, seed=3)),
        ("pcb4", _make_pcb_like_png_bytes(310, 250, seed=4)),
        ("pcb1", _make_pcb_like_png_bytes(300, 240, seed=1)),
        ("pcb2", _make_pcb_like_png_bytes(320, 240, seed=2)),
    ]

    def _run_one(item: tuple[str, bytes]):
        cat, b = item
        return eng1.inspect(b, category=cat)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_run_one, payloads))

    assert len(results) == len(payloads)
    for (cat, _), r in zip(payloads, results):
        assert r.category == cat
        assert np.isfinite(r.anomaly_score)
        assert np.isfinite(r.anomaly_map).all()
    assert abs(results[0].anomaly_score - results[4].anomaly_score) <= 1e-6
    assert abs(results[1].anomaly_score - results[5].anomaly_score) <= 1e-6


@pytest.mark.skipif(not REAL_BUNDLE_DIR.is_dir(), reason="Packaged circuitsentry_v1 bundle not present.")
def test_real_release_bundle_app_startup_cache_and_dev_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CIRCUITSENTRY_BUNDLE_DIR", raising=False)
    at = AppTest.from_file(APP_FILE).run(timeout=45)
    assert len(at.exception) == 0
    assert len(at.error) == 0
    eng = _load_cached_engine_instance(str(REAL_BUNDLE_DIR.resolve()))
    assert isinstance(eng, CircuitSentryEngine)
    assert eng.loaded_categories == SUPPORTED_CATEGORIES

    anom_path = PROJECT_ROOT / "data" / "raw" / "visa" / "extracted" / "pcb1" / "Data" / "Images" / "Anomaly" / "004.JPG"
    norm_path = PROJECT_ROOT / "data" / "raw" / "visa" / "extracted" / "pcb1" / "Data" / "Images" / "Normal" / "0011.JPG"
    pcb2_path = PROJECT_ROOT / "data" / "raw" / "visa" / "extracted" / "pcb2" / "Data" / "Images" / "Normal" / "0001.JPG"
    if anom_path.is_file() and norm_path.is_file():
        _go_to_inspect(at)
        # 1. Screenshot rejected even against real bundle
        at.file_uploader[0].upload("app_screen.png", _make_dashboard_screenshot_png_bytes(dark=True), "image/png").run(timeout=30)
        assert at.session_state["cs_validation_result"].status == ValidationStatus.UNSUPPORTED_CONTENT
        assert at.session_state["cs_result"] is None
        assert next(b for b in at.button if b.key == "cs_btn_inspect").disabled is True

        # 2. Category mismatch (PCB2 uploaded while PCB1 selected) -> blocked with warning
        if pcb2_path.is_file():
            at.file_uploader[0].upload("0001.JPG", pcb2_path.read_bytes(), "image/jpeg").run(timeout=30)
            v_mm = at.session_state["cs_validation_result"]
            assert v_mm.status == ValidationStatus.CATEGORY_MISMATCH
            assert v_mm.predicted_category == "pcb2"
            assert next(b for b in at.button if b.key == "cs_btn_inspect").disabled is True

        # 3. Anomalous PCB1 accepted for inspection -> REVIEW
        at.file_uploader[0].upload("004.JPG", anom_path.read_bytes(), "image/jpeg").run(timeout=30)
        assert at.session_state["cs_validation_result"].status == ValidationStatus.ACCEPTED
        assert at.session_state["cs_result"] is None
        _click_inspect_action(at)
        res_anom = at.session_state["cs_result"]
        assert res_anom is not None
        assert res_anom.decision == DECISION_REVIEW
        assert res_anom.requires_review is True
        assert res_anom.original_width == 1404 and res_anom.original_height == 1070

        # 4. Normal PCB1 accepted -> NO_ALERT_ABOVE_THRESHOLD
        at.file_uploader[0].upload("0011.JPG", norm_path.read_bytes(), "image/jpeg").run(timeout=30)
        assert at.session_state["cs_validation_result"].status == ValidationStatus.ACCEPTED
        assert at.session_state["cs_result"] is None
        _click_inspect_action(at)
        res_norm = at.session_state["cs_result"]
        assert res_norm is not None
        assert res_norm.decision == DECISION_NO_ALERT
        assert res_norm.requires_review is False
        assert res_norm.original_width == 1404 and res_norm.original_height == 1070


def test_preview_aspect_ratio_replacement_and_12_state_transitions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify preview aspect preservation, CSS isolation, quality-warning acknowledgement, and full state machine."""
    assert ".st-key-cs_upload_preview_box [data-testid=\"stImageContainer\"] img" in INDUSTRIAL_CSS
    assert "height: auto !important;" in INDUSTRIAL_CSS
    assert "overflow-wrap: anywhere;" in INDUSTRIAL_CSS

    bundle = _build_ui_test_bundle(tmp_path / "ui_bundle_phase4c", img_p95=1.0e6)
    monkeypatch.setenv("CIRCUITSENTRY_BUNDLE_DIR", str(bundle))

    at = AppTest.from_file(APP_FILE).run(timeout=30)
    _go_to_inspect(at)
    assert at.session_state["cs_result"] is None
    assert len(at.main.image) == 0

    img_a = _make_pcb_like_png_bytes(width=420, height=280, seed=10)
    at.file_uploader[0].upload("board_a.png", img_a, "image/png").run(timeout=30)
    assert at.session_state["cs_result"] is None
    assert len(at.main.image) == 1
    assert len(at.get_by_key("cs_upload_preview_box")) >= 1
    md_preview_a = "\n".join(m.value for m in at.markdown)
    assert "420 x 280 px" in md_preview_a
    assert "Aspect Ratio: 1.50:1" in md_preview_a

    _click_inspect_action(at)
    res_a = at.session_state["cs_result"]
    assert res_a is not None
    assert res_a.original_width == 420 and res_a.original_height == 280
    assert len(at.main.image) == 4
    captions_text = "\n".join(c.value for c in at.caption)
    assert "Original PCB" in captions_text
    assert "Anomaly Response" in captions_text
    assert "Inspection Overlay" in captions_text

    img_b = _make_pcb_like_png_bytes(width=240, height=400, seed=22)
    at.file_uploader[0].upload("board_b_tall.png", img_b, "image/png").run(timeout=30)
    assert at.session_state["cs_result"] is None
    assert at.session_state["cs_result_rgb"] is None
    assert len(at.main.image) == 1
    md_preview_b = "\n".join(m.value for m in at.markdown)
    assert "240 x 400 px" in md_preview_b
    assert "Aspect Ratio: 0.60:1" in md_preview_b

    at.sidebar.selectbox[0].set_value("pcb2").run(timeout=30)
    assert at.sidebar.selectbox[0].value == "pcb2"
    assert at.session_state["cs_result"] is None
    # Note: 240x400 has min_side < 256 -> QUALITY_WARNING requiring explicit acknowledgement
    if at.session_state["cs_validation_result"].status == ValidationStatus.QUALITY_WARNING:
        assert next(b for b in at.button if b.key == "cs_btn_inspect").disabled is True
        at.checkbox[0].check().run(timeout=30)
    _click_inspect_action(at)
    res_b = at.session_state["cs_result"]
    assert res_b is not None
    assert res_b.category == "pcb2"
    assert res_b.original_width == 240 and res_b.original_height == 400
    assert len(at.main.image) == 4

    at.file_uploader[0].clear().run(timeout=30)
    assert at.session_state["cs_result"] is None
    assert at.session_state["cs_loaded_upload_token"] is None
    assert len(at.main.image) == 0

    img_small = _make_pcb_like_png_bytes(width=160, height=120, seed=33)
    at.file_uploader[0].upload("board_small.png", img_small, "image/png").run(timeout=30)
    assert at.session_state["cs_result"] is None
    assert "160 x 120 px" in "\n".join(m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Clear Inspection").click().run(timeout=30)
    assert at.session_state["cs_result"] is None
    assert at.session_state["cs_loaded_upload_token"] is None

    at.file_uploader[0].upload("corrupt.png", b"invalid-bytes", "image/png").run(timeout=30)
    assert len(at.error) >= 1
    assert at.session_state["cs_result"] is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_repeated_gpu_inspections_have_zero_vram_leak(tmp_path: Path) -> None:
    bundle = _build_ui_test_bundle(tmp_path / "ui_bundle_vram", img_p95=5.0)
    eng = _load_cached_engine_instance(str(bundle.resolve()))
    img = _make_pcb_like_png_bytes(width=400, height=300, seed=99)

    eng.inspect(img, category="pcb1")
    baseline_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    for idx in range(12):
        eng.inspect(img, category=SUPPORTED_CATEGORIES[idx % 4])
    after_mb = torch.cuda.memory_allocated() / (1024.0 * 1024.0)
    assert abs(after_mb - baseline_mb) < 1.0


def test_phase4e1_light_glacier_blue_shell_navigation_and_zero_external_cdns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify light Glacier Blue theme CSS, ?page query routing, dynamic telemetry, and active tab state."""
    assert PALETTE["midnight_blue"] == "#0A1F44"
    assert PALETTE["deep_ocean"] == "#0D3E7C"
    assert PALETTE["electric_blue"] == "#1579E6"
    assert PALETTE["glacier_blue"] == "#5BAFF9"
    assert PALETTE["ice_blue"] == "#B9DEFF"
    assert PALETTE["arctic_white"] == "#EAF6FF"
    assert COLORS["bg_canvas"] == "#EAF6FF"
    assert COLORS["bg_secondary"] == "#0A1F44"
    assert COLORS["surface_card"] == "#FFFFFF"
    assert COLORS["text_primary"] == "#0A1F44"
    assert COLORS["text_secondary"] == "#0D3E7C"
    assert SPACING["max_width"] == "100%"
    assert "#1579E6" in GRADIENTS["primary_action"] and "#5BAFF9" in GRADIENTS["primary_action"]

    # Ensure main canvas & cards are light Glacier Blue while sidebar preserves #0A1F44 dark navy contrast
    toml_txt = (PROJECT_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'base = "light"' in toml_txt
    assert 'backgroundColor = "#EAF6FF"' in toml_txt
    assert 'secondaryBackgroundColor = "#DCEEFF"' in toml_txt
    assert 'textColor = "#0A1F44"' in toml_txt

    assert "#MainMenu" in INDUSTRIAL_CSS
    assert '[data-testid="stExpandSidebarButton"]' in INDUSTRIAL_CSS
    assert "prefers-reduced-motion: reduce" in INDUSTRIAL_CSS
    assert ":focus-visible" in INDUSTRIAL_CSS
    assert "@media (max-width: 1100px)" in INDUSTRIAL_CSS
    assert "@media (max-width: 768px)" in INDUSTRIAL_CSS
    assert ".top-nav" in INDUSTRIAL_CSS
    assert ".nav-tab.active" in INDUSTRIAL_CSS
    assert ".inspect-header" in INDUSTRIAL_CSS
    assert ".inspect-header-svg" in INDUSTRIAL_CSS
    assert ".stepper-bar" in INDUSTRIAL_CSS
    assert ".scanner-empty-card" in INDUSTRIAL_CSS
    assert "@keyframes laserSweep" in INDUSTRIAL_CSS
    assert ".pulse-dot-blue" in INDUSTRIAL_CSS
    assert 'section[data-testid="stFileUploaderDropzone"]' in INDUSTRIAL_CSS
    assert 'div[data-testid="stFileUploaderDropzoneInstructions"]' in INDUSTRIAL_CSS or '[data-testid="stFileUploaderDropzoneInstructions"]' in INDUSTRIAL_CSS
    assert "Drop PCB board image here to inspect" in INDUSTRIAL_CSS
    assert ".hero-card" in INDUSTRIAL_CSS
    assert ".hero-circuit-svg" in INDUSTRIAL_CSS
    assert "background-color: #EAF6FF !important;" in INDUSTRIAL_CSS
    assert "background-color: #0A1F44 !important;" in INDUSTRIAL_CSS
    assert "data:image/svg+xml" in INDUSTRIAL_CSS
    assert ".sidebar-section-label" in INDUSTRIAL_CSS
    assert ".sidebar-nav-btn.active" in INDUSTRIAL_CSS
    assert ".status-dot-live" in INDUSTRIAL_CSS
    assert ".gpu-bars" in INDUSTRIAL_CSS
    assert "background: #0D3E7C !important;" in INDUSTRIAL_CSS
    assert "linear-gradient(135deg, #1579E6 0%, #5BAFF9 100%)" in INDUSTRIAL_CSS
    assert ".cs-val-unsupported" in INDUSTRIAL_CSS
    assert ".cs-val-mismatch" in INDUSTRIAL_CSS
    assert ".cs-val-uncertain" in INDUSTRIAL_CSS
    assert ".cs-val-quality" in INDUSTRIAL_CSS
    assert ".cs-val-accepted" in INDUSTRIAL_CSS
    assert ".overview-grid" in INDUSTRIAL_CSS
    assert ".telemetry-card" in INDUSTRIAL_CSS
    assert ".cs-app-footer" in INDUSTRIAL_CSS

    for rel in (
        "app/components/design_tokens.py",
        "app/components/styles.py",
        "app/components/brand.py",
        "app/components/overview.py",
        "app/components/model_intelligence.py",
    ):
        txt = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "#8b5cf6" not in txt.lower(), f"Legacy violet token #8B5CF6 found in {rel}"
        assert "#6366f1" not in txt.lower(), f"Legacy indigo token #6366F1 found in {rel}"
        stripped = (
            txt.replace("http://www.w3.org/2000/svg", "")
            .replace("https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap", "")
        )
        assert "http://" not in stripped and "https://" not in stripped, f"Unexpected external URL in {rel}"

    bundle = _build_ui_test_bundle(tmp_path / "ui_bundle_nav", img_p95=5.0)
    monkeypatch.setenv("CIRCUITSENTRY_BUNDLE_DIR", str(bundle))

    at = AppTest.from_file(APP_FILE).run(timeout=30)
    assert at.session_state["cs_active_section"] == NAV_OVERVIEW
    assert len(at.sidebar.selectbox) == 0
    md_overview = "\n".join(m.value for m in at.markdown)
    assert '<a class="nav-tab active" href="?page=overview" target="_self">Overview</a>' in md_overview
    assert '<a class="sidebar-nav-btn active" href="?page=overview" target="_self">' in md_overview
    assert "status-dot-live" in md_overview
    assert '<a class="nav-tab" href="?page=inspect" target="_self">Inspect PCB</a>' in md_overview
    assert '<a class="nav-tab" href="?page=model" target="_self">Model Intelligence</a>' in md_overview
    assert "Intelligence at every pixel." in md_overview
    assert 'class="hero-circuit-svg"' in md_overview
    assert "4 / 4 (40 vectors)" in md_overview
    assert BENCHMARK_HIGHLIGHTS["image_macro_auroc"] in md_overview
    assert md_overview.lower().count("human-in-the-loop research prototype:") == 1
    assert 'class="cs-app-footer"' in md_overview

    at.query_params["page"] = "model"
    at.run(timeout=30)
    assert at.session_state["cs_active_section"] == NAV_MODEL_INTEL
    assert len(at.sidebar.selectbox) == 0
    md_intel = "\n".join(m.value for m in at.markdown)
    assert '<a class="nav-tab active" href="?page=model" target="_self">Model Intelligence</a>' in md_intel
    assert '<a class="sidebar-nav-btn active" href="?page=model" target="_self">' in md_intel
    assert "PCB Image" in md_intel and "ResNet18" in md_intel and "Category Memory Bank" in md_intel

    at.query_params["page"] = "inspect"
    at.run(timeout=30)
    assert at.session_state["cs_active_section"] == NAV_INSPECT
    assert len(at.sidebar.selectbox) == 1
    md_inspect = "\n".join(m.value for m in at.markdown)
    assert '<a class="nav-tab active" href="?page=inspect" target="_self">Inspect PCB</a>' in md_inspect
    assert '<a class="sidebar-nav-btn active" href="?page=inspect" target="_self">' in md_inspect
    assert 'class="inspect-header-svg"' in md_inspect
    assert 'class="stepper-bar"' in md_inspect
    assert "Awaiting Board Image" in md_inspect
    assert "Ready for PCB1 Visual Inspection" in md_inspect

    at.file_uploader[0].upload("sample.png", _make_pcb_like_png_bytes(width=400, height=300, seed=5), "image/png").run(timeout=30)
    md_uploaded = "\n".join(m.value for m in at.markdown)
    assert "Awaiting Board Image" not in md_uploaded
    assert '<div class="step-item completed"><div class="step-badge">&#10003;</div><div><div class="step-title">2. Upload &amp; Validate Board</div>' in md_uploaded
    assert '<div class="step-item active"><div class="step-badge">3</div><div><div class="step-title">3. Run Defect Scan</div>' in md_uploaded

    _click_inspect_action(at)
    md_scanned = "\n".join(m.value for m in at.markdown)
    assert '<div class="step-item completed"><div class="step-badge">&#10003;</div><div><div class="step-title">3. Run Defect Scan</div>' in md_scanned

    at.query_params["page"] = "overview"
    at.run(timeout=30)
    assert at.session_state["cs_active_section"] == NAV_OVERVIEW


def test_local_file_path_loader_validation_and_clear(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify optional local-path loader enforces technical/PCB validation, blocks final_test, and clears cleanly."""
    bundle = _build_ui_test_bundle(tmp_path / "ui_bundle_local_path", img_p95=1.0e6)
    monkeypatch.setenv("CIRCUITSENTRY_BUNDLE_DIR", str(bundle))

    sample_pcb = tmp_path / "pcb_sample_local.png"
    sample_pcb.write_bytes(_make_pcb_like_png_bytes(420, 320, seed=19))
    sample_ss = tmp_path / "dashboard_ss.png"
    sample_ss.write_bytes(_make_dashboard_screenshot_png_bytes(dark=False))

    at = AppTest.from_file(APP_FILE).run(timeout=30)
    _go_to_inspect(at)

    # 1. Missing path shows clear error
    at.text_input[0].set_value(str(tmp_path / "does_not_exist.png")).run(timeout=30)
    assert len(at.error) >= 1
    assert "not found" in at.error[0].value.lower()

    # 2. final_test path blocked
    at.text_input[0].set_value("data/splits/derived/phase_1c/final_test.csv").run(timeout=30)
    assert len(at.error) >= 1
    assert "final_test" in at.error[0].value.lower()

    # 3. Screenshot via local path is rejected by PCBInputValidator
    at.text_input[0].set_value(str(sample_ss)).run(timeout=30)
    assert at.session_state["cs_validation_result"].status == ValidationStatus.UNSUPPORTED_CONTENT
    assert next(b for b in at.button if b.key == "cs_btn_inspect").disabled is True

    # 4. Valid PCB-like path accepted -> Inspect PCB runs -> Clear Inspection resets path input
    at.text_input[0].set_value(str(sample_pcb)).run(timeout=30)
    assert at.session_state["cs_validation_result"].status == ValidationStatus.ACCEPTED
    _click_inspect_action(at)
    assert at.session_state["cs_inspection_performed"] is True
    next(b for b in at.button if b.key == "cs_btn_clear").click().run(timeout=30)
    assert at.session_state["cs_result"] is None
    assert at.text_input[0].value == ""
