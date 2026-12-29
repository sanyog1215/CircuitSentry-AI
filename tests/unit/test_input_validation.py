"""Comprehensive unit and integration tests for Phase 4E PCBInputValidator."""

from __future__ import annotations

import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from circuitsentry.data.splits import FinalTestAccessError, load_dev_partition_csv
from circuitsentry.inference import (
    SUPPORTED_CATEGORIES,
    UNSUPPORTED_IMAGE_USER_MESSAGE,
    CircuitSentryEngine,
    PCBInputValidator,
    ValidationStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_WEIGHTS = (
    PROJECT_ROOT
    / "artifacts"
    / "model_release"
    / "circuitsentry_v1"
    / "backbone"
    / "resnet18_imagenet1k_v1.pth"
)
REAL_BUNDLE = PROJECT_ROOT / "artifacts" / "model_release" / "circuitsentry_v1"
SPLIT_DIR = Path("data/splits/derived/phase_1c")


def _encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_screenshot_fixture(
    dark: bool = False,
    embed_pcb: np.ndarray | None = None,
    embed_size: tuple[int, int] = (240, 180),
) -> np.ndarray:
    bg = (234, 246, 255) if not dark else (10, 31, 68)
    card = (255, 255, 255) if not dark else (13, 62, 124)
    txt = (10, 31, 68) if not dark else (234, 246, 255)
    im = Image.new("RGB", (1280, 720), bg)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 250, 720], fill=(10, 31, 68))
    for y in range(70, 360, 70):
        d.rounded_rectangle([20, y, 230, y + 50], radius=8, fill=(13, 62, 124), outline=(91, 175, 249))
        d.text((34, y + 16), f"Telemetry {y}", fill=(234, 246, 255))
    d.rectangle([270, 18, 1250, 74], fill=card, outline=(91, 175, 249))
    d.text((295, 38), "CIRCUITSENTRY AI  |  Overview   Inspect PCB   Model Intelligence", fill=txt)
    d.rounded_rectangle([270, 96, 1250, 680], radius=12, fill=card, outline=(91, 175, 249))
    d.text((300, 125), "Inspection Result: REVIEW", fill=txt)
    for x in (300, 540, 780, 1020):
        d.rounded_rectangle([x, 170, x + 210, 250], radius=8, fill=bg, outline=(91, 175, 249))
        d.text((x + 18, 200), "Score: 2.154", fill=txt)
    if embed_pcb is not None:
        pcb_pil = Image.fromarray(embed_pcb).resize(embed_size)
        im.paste(pcb_pil, (310, 280))
    return np.asarray(im, dtype=np.uint8)


def _make_document_fixture() -> np.ndarray:
    im = Image.new("RGB", (850, 1100), (252, 252, 252))
    d = ImageDraw.Draw(im)
    d.text((60, 50), "CIRCUITSENTRY TECHNICAL REPORT", fill=(20, 20, 20))
    d.line([60, 82, 790, 82], fill=(60, 60, 60), width=2)
    for y in range(110, 960, 26):
        w = 680 if (y % 78 != 0) else 410
        d.rectangle([60, y, 60 + w, y + 10], fill=(45, 50, 60))
    return np.asarray(im, dtype=np.uint8)


def _make_diagram_fixture() -> np.ndarray:
    im = Image.new("RGB", (1000, 500), (245, 250, 255))
    d = ImageDraw.Draw(im)
    for idx, x in enumerate((60, 300, 540, 780)):
        d.rounded_rectangle([x, 180, x + 170, 280], radius=10, fill=(255, 255, 255), outline=(21, 121, 230), width=3)
        d.text((x + 30, 222), f"Stage {idx + 1}", fill=(10, 31, 68))
        if idx < 3:
            d.line([x + 170, 230, x + 240, 230], fill=(21, 121, 230), width=3)
    return np.asarray(im, dtype=np.uint8)


def _make_unrelated_photo_proxy() -> np.ndarray:
    """Create a synthetic natural-scene gradient+horizon+foliage non-PCB photograph proxy."""
    h, w = 480, 640
    sky = np.linspace(140, 230, h // 2, dtype=np.uint8)[:, None, None]
    sky_rgb = np.concatenate([sky * 0 + 120, sky * 0 + 175, sky], axis=2)
    sky_rgb = np.broadcast_to(sky_rgb, (h // 2, w, 3)).copy()
    ground = np.zeros((h - h // 2, w, 3), dtype=np.uint8)
    ground[:, :, 0] = 65
    ground[:, :, 1] = 115
    ground[:, :, 2] = 52
    scene = np.vstack([sky_rgb, ground])
    rng = np.random.default_rng(11)
    tex = cv2.GaussianBlur(rng.normal(0.0, 18.0, size=(h, w, 3)), (9, 9), 2.5)
    return np.clip(scene.astype(np.float32) + tex, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def validator() -> PCBInputValidator:
    if REAL_WEIGHTS.is_file():
        return PCBInputValidator(weights_path=REAL_WEIGHTS)
    return PCBInputValidator(weights_path=None, use_semantic_backbone=False)


@pytest.mark.unit
def test_final_test_guard_remains_intact() -> None:
    with pytest.raises(FinalTestAccessError):
        load_dev_partition_csv(PROJECT_ROOT, SPLIT_DIR, "final_test")


@pytest.mark.unit
def test_negative_fixtures_rejected_with_exact_message_and_no_gpu(validator: PCBInputValidator) -> None:
    negatives = {
        "light_dashboard_screenshot": _make_screenshot_fixture(dark=False),
        "dark_dashboard_screenshot": _make_screenshot_fixture(dark=True),
        "document_page": _make_document_fixture(),
        "flowchart_diagram": _make_diagram_fixture(),
        "unrelated_scene": _make_unrelated_photo_proxy(),
        "blank_white": np.full((480, 640, 3), 255, dtype=np.uint8),
        "blank_dark": np.full((480, 640, 3), 12, dtype=np.uint8),
        "random_noise": np.random.default_rng(42).integers(0, 256, size=(480, 640, 3), dtype=np.uint8),
    }
    for name, img in negatives.items():
        res = validator.validate(img, category="pcb1")
        assert res.status == ValidationStatus.UNSUPPORTED_CONTENT, f"{name} got {res.status}: {res.explanation}"
        assert res.is_blocked is True
        assert res.allows_inference is False
        assert res.can_run_inference(warning_acknowledged=True) is False
        assert res.inspection_performed is False
        assert res.gpu_used is False
        assert res.user_message == UNSUPPORTED_IMAGE_USER_MESSAGE


@pytest.mark.skipif(not REAL_WEIGHTS.is_file(), reason="Real frozen ResNet18 weights and dev images required.")
def test_dev_validation_normal_anomaly_orientations_and_embedded_pcb_screenshot(
    validator: PCBInputValidator,
) -> None:
    assert validator.semantic_cue_available is True
    dev_df = load_dev_partition_csv(PROJECT_ROOT, SPLIT_DIR, "dev_validation", list(SUPPORTED_CATEGORIES))

    # 1. Valid normal + anomalous PCB1..PCB4 across orientations (0, 90, 180, 270)
    sample_pcb1 = None
    for cat in SUPPORTED_CATEGORIES:
        norm_row = dev_df[(dev_df["category"] == cat) & (dev_df["image_label"] == "normal")].iloc[0]
        anom_row = dev_df[(dev_df["category"] == cat) & (dev_df["image_label"] == "anomaly")].iloc[0]
        for label_kind, row in (("normal", norm_row), ("anomaly", anom_row)):
            rgb = cv2.cvtColor(cv2.imread(str(PROJECT_ROOT / row["relative_image_path"])), cv2.COLOR_BGR2RGB)
            if cat == "pcb1" and label_kind == "normal":
                sample_pcb1 = rgb
            for rot_code in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
                test_img = rgb if rot_code is None else cv2.rotate(rgb, rot_code)
                res = validator.validate(test_img, category=cat)
                assert res.status == ValidationStatus.ACCEPTED, (
                    f"{cat}/{label_kind} rot={rot_code} got {res.status}: {res.explanation}"
                )
                assert res.can_run_inference() is True
                assert res.gpu_used is False

    # 2. Screenshot containing an embedded PCB image MUST still be rejected
    assert sample_pcb1 is not None
    embedded_ss = _make_screenshot_fixture(dark=False, embed_pcb=sample_pcb1, embed_size=(260, 200))
    res_emb = validator.validate(_encode_png(embedded_ss), category="pcb1")
    assert res_emb.status == ValidationStatus.UNSUPPORTED_CONTENT
    assert res_emb.user_message == UNSUPPORTED_IMAGE_USER_MESSAGE
    assert res_emb.can_run_inference() is False

    # 3. Category mismatch detection
    pcb3_row = dev_df[dev_df["category"] == "pcb3"].iloc[0]
    pcb3_rgb = cv2.cvtColor(cv2.imread(str(PROJECT_ROOT / pcb3_row["relative_image_path"])), cv2.COLOR_BGR2RGB)
    res_mm = validator.validate(pcb3_rgb, category="pcb1")
    assert res_mm.status == ValidationStatus.CATEGORY_MISMATCH
    assert res_mm.predicted_category == "pcb3"
    assert res_mm.selected_category == "pcb1"
    assert res_mm.is_blocked is True
    assert res_mm.can_run_inference() is False

    # 4. Quality warning on low-resolution / blurred valid PCB (never mutates pixels; requires acknowledgement)
    low_res_pcb = cv2.resize(sample_pcb1, (200, 150), interpolation=cv2.INTER_AREA)
    res_low = validator.validate(low_res_pcb, category="pcb1")
    assert res_low.status in (ValidationStatus.QUALITY_WARNING, ValidationStatus.UNCERTAIN)
    if res_low.status == ValidationStatus.QUALITY_WARNING:
        assert res_low.requires_acknowledgement is True
        assert res_low.can_run_inference(warning_acknowledged=False) is False
        assert res_low.can_run_inference(warning_acknowledged=True) is True

    blur_pcb = cv2.GaussianBlur(sample_pcb1, (15, 15), 3.5)
    res_blur = validator.validate(blur_pcb, category="pcb1")
    assert res_blur.status in (ValidationStatus.QUALITY_WARNING, ValidationStatus.UNCERTAIN)
    assert res_blur.can_run_inference(warning_acknowledged=False) is False


@pytest.mark.unit
def test_uncertain_handling_and_no_engine_call_on_blocked_inputs(validator: PCBInputValidator) -> None:
    """Verify UNCERTAIN policy under both structural fallback and semantic domain check."""
    val_fb = PCBInputValidator(weights_path=None, use_semantic_backbone=False)

    # Textured non-flat background with sparse angled marks across 5/16 center blocks -> UNCERTAIN
    rng = np.random.default_rng(77)
    noise = rng.normal(0.0, 12.0, size=(384, 512, 3))
    img = np.clip(95.0 + cv2.GaussianBlur(noise, (5, 5), 1.2), 20, 230).astype(np.uint8)
    for r_i, c_i in ((0, 0), (0, 2), (1, 1), (2, 0), (2, 2)):
        y0 = 96 + r_i * 48 + 6
        x0 = 128 + c_i * 64 + 6
        cv2.line(img, (x0, y0), (x0 + 48, y0 + 34), (235, 235, 235), 2)
        cv2.line(img, (x0 + 48, y0), (x0, y0 + 34), (235, 235, 235), 2)
        cv2.circle(img, (x0 + 24, y0 + 17), 10, (220, 220, 220), 2)
    res_unc = val_fb.validate(img, category="pcb1")
    assert res_unc.status == ValidationStatus.UNCERTAIN
    assert res_unc.is_blocked is True
    assert res_unc.inspection_performed is False
    assert res_unc.can_run_inference(warning_acknowledged=True) is False

    # Also check semantic UNCERTAIN band on real weights when available
    pcb1_dev = PROJECT_ROOT / "data" / "raw" / "visa" / "extracted" / "pcb1" / "Data" / "Images" / "Normal" / "0011.JPG"
    if validator.semantic_cue_available and pcb1_dev.is_file():
        rgb = cv2.cvtColor(cv2.imread(str(pcb1_dev)), cv2.COLOR_BGR2RGB)
        heavy_blur = cv2.GaussianBlur(rgb, (19, 19), 19.0 / 3.5)
        res_sem_unc = validator.validate(heavy_blur, category="pcb1")
        assert res_sem_unc.status == ValidationStatus.UNCERTAIN
        assert res_sem_unc.is_blocked is True
        assert res_sem_unc.can_run_inference(warning_acknowledged=True) is False


@pytest.mark.skipif(not REAL_BUNDLE.is_dir(), reason="Packaged circuitsentry_v1 bundle not present.")
def test_engine_inspect_not_called_on_rejected_or_uncertain_ui_uploads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spy on CircuitSentryEngine.inspect to prove rejected/uncertain uploads never execute PatchCore."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("CIRCUITSENTRY_BUNDLE_DIR", raising=False)
    calls: list[str] = []
    orig_inspect = CircuitSentryEngine.inspect

    def _spy_inspect(self, image, category, roi_config=None):
        calls.append(category)
        return orig_inspect(self, image, category, roi_config=roi_config)

    monkeypatch.setattr(CircuitSentryEngine, "inspect", _spy_inspect)

    app_file = str(PROJECT_ROOT / "app" / "streamlit_app.py")
    at = AppTest.from_file(app_file).run(timeout=45)
    at.query_params["page"] = "inspect"
    at.run(timeout=30)

    # Upload screenshot -> rejected, zero engine.inspect calls
    at.file_uploader[0].upload("screenshot.png", _encode_png(_make_screenshot_fixture()), "image/png").run(timeout=30)
    assert len(calls) == 0
    assert at.session_state["cs_validation_result"].status == ValidationStatus.UNSUPPORTED_CONTENT
    assert at.session_state["cs_inspection_performed"] is False

    # Upload blank -> rejected, zero engine.inspect calls
    at.file_uploader[0].upload("blank.png", _encode_png(np.full((400, 500, 3), 240, dtype=np.uint8)), "image/png").run(timeout=30)
    assert len(calls) == 0
    assert at.session_state["cs_validation_result"].status == ValidationStatus.UNSUPPORTED_CONTENT

    # Upload valid dev PCB1 -> still 0 calls until Inspect PCB clicked, then 1 call
    pcb1_dev = PROJECT_ROOT / "data" / "raw" / "visa" / "extracted" / "pcb1" / "Data" / "Images" / "Normal" / "0011.JPG"
    if pcb1_dev.is_file():
        at.file_uploader[0].upload("0011.JPG", pcb1_dev.read_bytes(), "image/jpeg").run(timeout=30)
        assert len(calls) == 0
        assert at.session_state["cs_validation_result"].status == ValidationStatus.ACCEPTED
        btn = next(b for b in at.button if b.key == "cs_btn_inspect")
        btn.click().run(timeout=30)
        assert len(calls) == 1
        assert at.session_state["cs_inspection_performed"] is True
