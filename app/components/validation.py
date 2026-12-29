"""Safe in-memory upload validation without disk persistence or image mutation."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.components.config import (
    MAX_UPLOAD_BYTES,
    SUPPORTED_UPLOAD_EXTENSIONS,
    ensure_src_on_path,
    sanitize_display_filename,
)

ensure_src_on_path()

from circuitsentry.inference import (  # noqa: E402
    CircuitSentryEngine,
    InvalidInputError,
    PCBInputValidator,
    PCBValidationResult,
)
from circuitsentry.inference.engine import SUPPORTED_IMAGE_FORMATS  # noqa: E402


@dataclass(frozen=True)
class ValidatedUpload:
    """Validated in-memory upload payload ready for preview and explicit inspection."""

    display_name: str
    content_hash: str
    size_bytes: int
    width: int
    height: int
    format_name: str
    color_mode: str
    raw_bytes: bytes
    rgb_preview: np.ndarray


def format_file_size(num_bytes: int) -> str:
    """Format byte count into human-readable KB/MB."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.1f} KB"
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MB"


def validate_uploaded_bytes(
    raw_bytes: bytes,
    raw_filename: str,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> ValidatedUpload:
    """Validate uploaded bytes strictly in memory using engine input rules."""
    display_name = sanitize_display_filename(raw_filename)
    if not raw_bytes:
        raise InvalidInputError(f"Uploaded file '{display_name}' is empty (0 bytes).")

    size_bytes = len(raw_bytes)
    if size_bytes > max_bytes:
        raise InvalidInputError(
            f"Uploaded file '{display_name}' ({format_file_size(size_bytes)}) exceeds maximum allowed size "
            f"({format_file_size(max_bytes)})."
        )

    ext = raw_filename.rsplit(".", 1)[-1].lower() if "." in raw_filename else ""
    if ext and ext not in SUPPORTED_UPLOAD_EXTENSIONS:
        raise InvalidInputError(
            f"Unsupported file extension '.{ext}'. Supported: {', '.join(SUPPORTED_UPLOAD_EXTENSIONS)}."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            fmt = (probe.format or "UNKNOWN").upper()
            mode = str(probe.mode)
            if fmt not in SUPPORTED_IMAGE_FORMATS:
                raise InvalidInputError(
                    f"Unsupported image format '{fmt}'. Supported formats: {sorted(SUPPORTED_IMAGE_FORMATS)}."
                )
    except InvalidInputError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise InvalidInputError(f"Corrupt or unreadable image file '{display_name}': {exc}") from exc

    # Reuse the exact CircuitSentryEngine validation & lossless RGB decode without altering original geometry/pixels
    rgb, _ = CircuitSentryEngine._validate_and_to_rgb_uint8(raw_bytes)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    content_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]

    return ValidatedUpload(
        display_name=display_name,
        content_hash=content_hash,
        size_bytes=size_bytes,
        width=w,
        height=h,
        format_name=fmt,
        color_mode=mode,
        raw_bytes=raw_bytes,
        rgb_preview=rgb,
    )


def validate_pcb_suitability(
    validator: PCBInputValidator,
    validated_upload: ValidatedUpload,
    category: str,
) -> PCBValidationResult:
    """Run independent CPU-only PCB suitability validation prior to PatchCore inference."""
    return validator.validate(validated_upload.rgb_preview, category=category)
