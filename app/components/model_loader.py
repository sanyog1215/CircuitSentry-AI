"""Offline manifest loading and thread-safe cached CircuitSentryEngine & PCBInputValidator management."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st
import torch

from app.components.config import ensure_src_on_path

ensure_src_on_path()

from circuitsentry.inference import (  # noqa: E402
    BundleIntegrityError,
    CircuitSentryEngine,
    PCBInputValidator,
)


@dataclass(frozen=True)
class EngineLoadStatus:
    """Loaded engine bundle plus safe human-readable status summary."""

    engine: CircuitSentryEngine | None
    manifest: dict[str, Any] | None
    device_label: str
    error_message: str | None = None


def load_manifest_summary(bundle_dir: Path) -> dict[str, Any]:
    """Read the release bundle manifest.json as single source of truth for UI metadata."""
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise BundleIntegrityError(f"Release manifest missing: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Verifying checksums and loading CircuitSentry PatchCore engine...")
def _load_cached_engine_instance(bundle_dir_str: str) -> CircuitSentryEngine:
    """Load the frozen offline engine and all four category memory banks once per server process."""
    return CircuitSentryEngine(
        bundle_dir=Path(bundle_dir_str),
        device="auto",
        verify_checksums=True,
        preload_categories=True,
    )


@st.cache_resource(show_spinner=False)
def _load_cached_input_validator_instance(weights_path_str: str) -> PCBInputValidator:
    """Load the independent CPU-only PCB suitability validator once per server process."""
    weights_path = Path(weights_path_str) if weights_path_str else None
    return PCBInputValidator(weights_path=weights_path)


def load_input_validator_safely(bundle_dir: Path) -> PCBInputValidator:
    """Return cached PCBInputValidator using the bundle's ResNet18 weights path."""
    weights_path = bundle_dir / "backbone" / "resnet18_imagenet1k_v1.pth"
    return _load_cached_input_validator_instance(str(weights_path.resolve()))


def get_hardware_device_label(engine: CircuitSentryEngine | None = None) -> str:
    """Return concise hardware execution label without exposing system paths."""
    if engine is not None:
        if engine.device.type == "cuda":
            return f"CUDA ({torch.cuda.get_device_name(engine.device)})"
        return "CPU"
    if torch.cuda.is_available():
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    return "CPU"


def load_engine_safely(bundle_dir: Path) -> EngineLoadStatus:
    """Initialize cached engine and handle missing/corrupt bundle errors cleanly."""
    try:
        manifest = load_manifest_summary(bundle_dir)
        engine = _load_cached_engine_instance(str(bundle_dir.resolve()))
        return EngineLoadStatus(
            engine=engine,
            manifest=manifest,
            device_label=get_hardware_device_label(engine),
            error_message=None,
        )
    except (BundleIntegrityError, FileNotFoundError, RuntimeError, ValueError, OSError, json.JSONDecodeError) as exc:
        return EngineLoadStatus(
            engine=None,
            manifest=None,
            device_label=get_hardware_device_label(None),
            error_message=f"Model bundle initialization failed: {exc}",
        )
