"""Application configuration, constants, and centralized stylesheet export."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
ASSETS_DIR = PROJECT_ROOT / "app" / "assets"


def ensure_src_on_path() -> None:
    """Ensure local src/ package is importable when launched from the project root."""
    src_str = str(SRC_ROOT)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


APP_TITLE = "CircuitSentry AI"
APP_TAGLINE = "Intelligence at every pixel."
APP_SUBTITLE = "Industrial PCB Visual Inspection & Defect Localization"

MAX_UPLOAD_MB = 25
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
SUPPORTED_UPLOAD_EXTENSIONS: tuple[str, ...] = ("jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp")

CATEGORY_DISPLAY_MAP: dict[str, str] = {
    "pcb1": "PCB1 — HC-SR04 Ultrasonic (Front)",
    "pcb2": "PCB2 — HC-SR04 Ultrasonic (Back)",
    "pcb3": "PCB3 — IR Obstacle Sensor",
    "pcb4": "PCB4 — TP4056 Micro-USB Charger",
}

DEFAULT_BUNDLE_DIR = PROJECT_ROOT / "artifacts" / "model_release" / "circuitsentry_v1"

from app.components.styles import build_design_system_css  # noqa: E402

INDUSTRIAL_CSS = build_design_system_css()


def resolve_bundle_dir() -> Path:
    """Resolve model release bundle path, honoring optional test override env var."""
    override = os.environ.get("CIRCUITSENTRY_BUNDLE_DIR", "").strip()
    if override:
        return Path(override)
    return DEFAULT_BUNDLE_DIR


def sanitize_display_filename(raw_name: str, max_len: int = 48) -> str:
    """Return a safe basename-only display string without treating input as a filesystem path."""
    base = raw_name.replace("\\", "/").split("/")[-1].strip() or "uploaded_pcb_image"
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base)
    if len(cleaned) <= max_len:
        return cleaned
    stem_part = cleaned[: max_len - 13]
    tail_part = cleaned[-10:]
    return f"{stem_part}...{tail_part}"
