"""Independent offline PCB input-suitability and category-compatibility validator.

Executes strictly BEFORE PatchCore (CircuitSentryEngine.inspect) on CPU using
multi-cue structural, UI/screenshot/document, board-occupancy, image-quality,
and frozen ResNet18 global domain-prototype evidence.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models import resnet18

from circuitsentry.inference.engine import (
    SUPPORTED_CATEGORIES,
    CircuitSentryEngine,
    compute_sha256,
)
from circuitsentry.preprocessing.patchcore import IMAGENET_MEAN, IMAGENET_STD

CATEGORY_HUMAN_LABELS: dict[str, str] = {
    "pcb1": "HC-SR04 front",
    "pcb2": "HC-SR04 back",
    "pcb3": "IR obstacle sensor",
    "pcb4": "TP4056 charger board",
}

UNSUPPORTED_IMAGE_USER_MESSAGE = (
    "Unsupported image detected.\n\n"
    "This upload does not appear to be a supported physical PCB photograph. "
    "CircuitSentry AI currently inspects four PCB categories: HC-SR04 front, "
    "HC-SR04 back, IR obstacle sensor and TP4056 charger board.\n\n"
    "Please upload a clear photograph of one complete supported PCB.\n\n"
    "No AI inspection was performed and no anomaly score was generated."
)

DEFAULT_WEIGHTS_PATH = (
    Path("artifacts") / "model_release" / "circuitsentry_v1" / "backbone" / "resnet18_imagenet1k_v1.pth"
)
DEFAULT_PROFILES_PATH = Path(__file__).resolve().with_name("pcb_domain_profiles.json")


class ValidationStatus(str, Enum):
    """Structured PCB input-suitability gate outcomes."""

    ACCEPTED = "ACCEPTED"
    UNSUPPORTED_CONTENT = "UNSUPPORTED_CONTENT"
    CATEGORY_MISMATCH = "CATEGORY_MISMATCH"
    UNCERTAIN = "UNCERTAIN"
    QUALITY_WARNING = "QUALITY_WARNING"


@dataclass(frozen=True)
class PCBValidationResult:
    """Typed output from PCBInputValidator before any PatchCore execution."""

    status: ValidationStatus
    allows_inference: bool
    requires_acknowledgement: bool
    is_blocked: bool
    inspection_performed: bool
    selected_category: str
    predicted_category: str | None
    category_confidence: float | None
    category_scores: dict[str, float]
    user_message: str
    explanation: str
    evidence: dict[str, Any]
    quality_issues: tuple[str, ...]
    warnings: tuple[str, ...]
    validation_latency_ms: float
    gpu_used: bool = False
    input_sha256_prefix: str = ""

    def can_run_inference(self, warning_acknowledged: bool = False) -> bool:
        """Return True only when status permits PatchCore execution."""
        if self.status == ValidationStatus.ACCEPTED:
            return True
        if self.status == ValidationStatus.QUALITY_WARNING:
            return bool(warning_acknowledged)
        return False


class PCBInputValidator:
    """Independent CPU-only multi-cue validator guarding CircuitSentryEngine."""

    def __init__(
        self,
        weights_path: Path | str | None = DEFAULT_WEIGHTS_PATH,
        profiles_path: Path | str | None = DEFAULT_PROFILES_PATH,
        use_semantic_backbone: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self.profiles_path = Path(profiles_path) if profiles_path is not None else None
        self.weights_path = Path(weights_path) if weights_path is not None else None

        self._protos_0: dict[str, np.ndarray] = {}
        self._protos_90: dict[str, np.ndarray] = {}
        self._expected_weights_sha: str = ""
        self._backbone_model: torch.nn.Module | None = None
        self._resnet_cue_available = False
        self._semantic_unavailable_reason = "semantic_backbone_disabled"

        self._mean_tensor = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
        self._std_tensor = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)

        if use_semantic_backbone:
            self._init_semantic_backbone()

    def _init_semantic_backbone(self) -> None:
        if self.profiles_path is None or not self.profiles_path.is_file():
            self._semantic_unavailable_reason = "domain_profiles_missing"
            return
        if self.weights_path is None or not self.weights_path.is_file():
            self._semantic_unavailable_reason = "backbone_weights_missing"
            return

        payload = json.loads(self.profiles_path.read_text(encoding="utf-8"))
        self._expected_weights_sha = str(payload.get("backbone_weights_sha256", "")).lower()
        actual_sha = compute_sha256(self.weights_path).lower()
        if not self._expected_weights_sha or actual_sha != self._expected_weights_sha:
            self._semantic_unavailable_reason = "backbone_weights_sha_mismatch_synthetic_or_unverified"
            return

        cats = payload.get("categories", {})
        if set(cats.keys()) != set(SUPPORTED_CATEGORIES):
            self._semantic_unavailable_reason = "domain_profiles_incomplete"
            return

        for cat in SUPPORTED_CATEGORIES:
            p0 = np.asarray(cats[cat]["proto_0"], dtype=np.float32)
            p90 = np.asarray(cats[cat]["proto_90"], dtype=np.float32)
            p0 = p0 / max(float(np.linalg.norm(p0)), 1e-8)
            p90 = p90 / max(float(np.linalg.norm(p90)), 1e-8)
            self._protos_0[cat] = p0
            self._protos_90[cat] = p90

        model = resnet18(weights=None)
        state_dict = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self._backbone_model = model
        self._resnet_cue_available = True
        self._semantic_unavailable_reason = ""

    @property
    def semantic_cue_available(self) -> bool:
        """Whether verified frozen ResNet18 CPU domain prototypes are active."""
        return self._resnet_cue_available

    @torch.no_grad()
    def _extract_global_embedding(self, rgb: np.ndarray) -> np.ndarray:
        assert self._backbone_model is not None
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).to(dtype=torch.float32) / 255.0
        x = ((tensor - self._mean_tensor) / self._std_tensor).unsqueeze(0)
        with self._lock:
            h = self._backbone_model.conv1(x)
            h = self._backbone_model.bn1(h)
            h = self._backbone_model.relu(h)
            h = self._backbone_model.maxpool(h)
            h = self._backbone_model.layer1(h)
            h = self._backbone_model.layer2(h)
            h = self._backbone_model.layer3(h)
            h = self._backbone_model.layer4(h)
            pooled = self._backbone_model.avgpool(h).flatten()
            emb = pooled / (pooled.norm() + 1e-8)
        return emb.cpu().numpy().astype(np.float32)

    @staticmethod
    def _compute_structural_and_quality_cues(rgb: np.ndarray) -> dict[str, Any]:
        orig_h, orig_w = int(rgb.shape[0]), int(rgb.shape[1])

        # Exact-flat adjacent pixel fraction (strided if very large for fast CPU latency)
        stride = max(1, max(orig_h, orig_w) // 1024)
        sampled = rgb[::stride, ::stride, :]
        s_i16 = sampled.astype(np.int16)
        dx0 = float((np.abs(s_i16[:, 1:, :] - s_i16[:, :-1, :]).max(axis=2) == 0).mean())
        dy0 = float((np.abs(s_i16[1:, :, :] - s_i16[:-1, :, :]).max(axis=2) == 0).mean())
        exact_flat_ratio = 0.5 * (dx0 + dy0)

        # Standardized structural grid (256x192) for aspect-agnostic UI/board-occupancy cues
        small = cv2.resize(rgb, (256, 192), interpolation=cv2.INTER_AREA)
        gray_s = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        edges_s = cv2.Canny(gray_s, 50, 150) > 0

        gx = np.abs(cv2.Sobel(gray_s, cv2.CV_32F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(gray_s, cv2.CV_32F, 0, 1, ksize=3))
        grad = np.hypot(gx, gy)
        near_flat_gradient_ratio = float((grad < 6.0).mean())
        strong_grad_frac = float((grad > 25.0).mean())
        axis_aligned_mask = ((gx > 25.0) & (gy < 5.0)) | ((gy > 25.0) & (gx < 5.0))
        axis_aligned_edge_ratio = float(axis_aligned_mask.mean()) / max(strong_grad_frac, 1e-6)

        row_max_run = float(np.max(np.mean(edges_s, axis=1)))
        col_max_run = float(np.max(np.mean(edges_s, axis=0)))
        long_line_score = max(row_max_run, col_max_run)

        # Quantized 16-level RGB concentration (top-8 bins)
        q = (small // 16).astype(np.int32)
        q_idx = q[:, :, 0] * 256 + q[:, :, 1] * 16 + q[:, :, 2]
        _, cnts = np.unique(q_idx, return_counts=True)
        top8_color_coverage = float(np.sort(cnts)[-8:].sum() / q_idx.size)

        # Multi-cue UI / Document / Diagram / Collage score in [0, 1]
        s_axis = float(np.clip((axis_aligned_edge_ratio - 0.18) / 0.25, 0.0, 1.0))
        s_flat = float(np.clip((near_flat_gradient_ratio - 0.24) / 0.35, 0.0, 1.0))
        s_ex = float(np.clip((exact_flat_ratio - 0.30) / 0.40, 0.0, 1.0))
        s_line = float(np.clip((long_line_score - 0.72) / 0.22, 0.0, 1.0))
        ui_document_score = 0.35 * s_axis + 0.25 * s_flat + 0.20 * s_ex + 0.20 * s_line

        # Board-region (center 50%) vs outer border (16px frame) occupancy
        sh, sw = gray_s.shape
        center_mask = np.zeros((sh, sw), dtype=bool)
        center_mask[sh // 4 : (3 * sh) // 4, sw // 4 : (3 * sw) // 4] = True
        border_mask = np.zeros((sh, sw), dtype=bool)
        border_mask[:16, :] = True
        border_mask[-16:, :] = True
        border_mask[:, :16] = True
        border_mask[:, -16:] = True

        center_edge_density = float(edges_s[center_mask].mean())
        border_edge_density = float(edges_s[border_mask].mean())
        edge_density_all = float(edges_s.mean())

        # 4x4 sub-blocks inside center region to confirm distributed component texture
        center_edges = edges_s[sh // 4 : (3 * sh) // 4, sw // 4 : (3 * sw) // 4]
        ch, cw = center_edges.shape
        active_blocks = 0
        for r_i in range(4):
            for c_i in range(4):
                blk = center_edges[
                    (r_i * ch) // 4 : ((r_i + 1) * ch) // 4,
                    (c_i * cw) // 4 : ((c_i + 1) * cw) // 4,
                ]
                if blk.size > 0 and float(blk.mean()) >= 0.04:
                    active_blocks += 1

        # Spatial autocorrelation (detects uncorrelated random static/noise)
        g_f = gray_s.astype(np.float32)
        g_std = float(g_f.std())
        if g_std > 1e-4:
            a = g_f[:, :-1] - g_f.mean()
            b = g_f[:, 1:] - g_f.mean()
            spatial_autocorr = float((a * b).mean() / (g_std * g_std))
        else:
            spatial_autocorr = 1.0

        # Quality cues on full/sampled gray (matching engine.py thresholds cleanly)
        gray_q = cv2.cvtColor(sampled, cv2.COLOR_RGB2GRAY)
        laplacian_var = float(cv2.Laplacian(gray_q, cv2.CV_64F).var())
        mean_luma = float(np.mean(gray_q))
        dark_clip_frac = float(np.mean(gray_q <= 5))
        bright_clip_frac = float(np.mean(gray_q >= 250))

        return {
            "width": orig_w,
            "height": orig_h,
            "min_side": min(orig_w, orig_h),
            "max_side": max(orig_w, orig_h),
            "gray_std": round(g_std, 4),
            "dynamic_range": round(float(np.ptp(gray_s)), 2),
            "spatial_autocorr": round(spatial_autocorr, 4),
            "exact_flat_ratio": round(exact_flat_ratio, 4),
            "near_flat_gradient_ratio": round(near_flat_gradient_ratio, 4),
            "axis_aligned_edge_ratio": round(axis_aligned_edge_ratio, 4),
            "long_line_score": round(long_line_score, 4),
            "top8_color_coverage": round(top8_color_coverage, 4),
            "ui_document_score": round(ui_document_score, 4),
            "center_edge_density": round(center_edge_density, 4),
            "border_edge_density": round(border_edge_density, 4),
            "edge_density_all": round(edge_density_all, 4),
            "center_active_blocks": int(active_blocks),
            "laplacian_var": round(laplacian_var, 4),
            "mean_luma": round(mean_luma, 4),
            "dark_clip_frac": round(dark_clip_frac, 4),
            "bright_clip_frac": round(bright_clip_frac, 4),
        }

    def validate(
        self,
        image: np.ndarray | Image.Image | bytes,
        category: str,
    ) -> PCBValidationResult:
        """Validate whether an uploaded image is a suitable PCB photograph for `category`."""
        t0 = time.perf_counter()
        selected_cat = CircuitSentryEngine.validate_category_name(category)

        sha_prefix = ""
        if isinstance(image, (bytes, bytearray)):
            sha_prefix = hashlib.sha256(bytes(image)).hexdigest()[:16]

        rgb, decode_warnings = CircuitSentryEngine._validate_and_to_rgb_uint8(image)
        if not sha_prefix:
            sha_prefix = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()[:16]

        cues = self._compute_structural_and_quality_cues(rgb)

        category_scores: dict[str, float] = {}
        predicted_cat: str | None = None
        max_pcb_sim: float | None = None
        selected_pcb_sim: float | None = None
        category_margin: float | None = None

        if self._resnet_cue_available and self._backbone_model is not None:
            emb = self._extract_global_embedding(rgb)
            for cat in SUPPORTED_CATEGORIES:
                s0 = float(np.dot(emb, self._protos_0[cat]))
                s90 = float(np.dot(emb, self._protos_90[cat]))
                category_scores[cat] = round(max(s0, s90), 5)
            predicted_cat = max(category_scores, key=lambda c: category_scores[c])
            max_pcb_sim = float(category_scores[predicted_cat])
            selected_pcb_sim = float(category_scores[selected_cat])
            category_margin = round(max_pcb_sim - selected_pcb_sim, 5)

        evidence: dict[str, Any] = {
            **cues,
            "resnet_cue_used": self._resnet_cue_available,
            "resnet_unavailable_reason": self._semantic_unavailable_reason or None,
            "category_scores": category_scores,
            "predicted_category": predicted_cat,
            "max_pcb_similarity": max_pcb_sim,
            "selected_pcb_similarity": selected_pcb_sim,
            "category_margin": category_margin,
        }

        def _finish(
            status: ValidationStatus,
            user_message: str,
            explanation: str,
            quality_issues: tuple[str, ...] = (),
            extra_warnings: tuple[str, ...] = (),
        ) -> PCBValidationResult:
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            evidence["validation_latency_ms"] = latency_ms
            evidence["gpu_used"] = False
            all_warnings = tuple(decode_warnings) + extra_warnings
            return PCBValidationResult(
                status=status,
                allows_inference=(status == ValidationStatus.ACCEPTED),
                requires_acknowledgement=(status == ValidationStatus.QUALITY_WARNING),
                is_blocked=(
                    status
                    in {
                        ValidationStatus.UNSUPPORTED_CONTENT,
                        ValidationStatus.CATEGORY_MISMATCH,
                        ValidationStatus.UNCERTAIN,
                    }
                ),
                inspection_performed=False,
                selected_category=selected_cat,
                predicted_category=predicted_cat,
                category_confidence=max_pcb_sim,
                category_scores=category_scores,
                user_message=user_message,
                explanation=explanation,
                evidence=evidence,
                quality_issues=quality_issues,
                warnings=all_warnings,
                validation_latency_ms=latency_ms,
                gpu_used=False,
                input_sha256_prefix=sha_prefix,
            )

        # 1. Blank / near-uniform / textureless image rejection
        if (cues["gray_std"] < 6.5 and cues["dynamic_range"] < 24.0) or (
            cues["near_flat_gradient_ratio"] > 0.96 and cues["center_edge_density"] < 0.015
        ):
            return _finish(
                ValidationStatus.UNSUPPORTED_CONTENT,
                UNSUPPORTED_IMAGE_USER_MESSAGE,
                (
                    f"Rejected as blank or near-uniform image (gray_std={cues['gray_std']:.2f}, "
                    f"dynamic_range={cues['dynamic_range']:.1f}, "
                    f"near_flat={cues['near_flat_gradient_ratio']:.3f})."
                ),
            )

        # 2. Synthetic uncorrelated random noise rejection
        if (
            cues["spatial_autocorr"] < 0.25
            and cues["edge_density_all"] > 0.30
            and cues["laplacian_var"] > 2000.0
        ):
            return _finish(
                ValidationStatus.UNSUPPORTED_CONTENT,
                UNSUPPORTED_IMAGE_USER_MESSAGE,
                (
                    f"Rejected as uncorrelated synthetic noise/static "
                    f"(spatial_autocorr={cues['spatial_autocorr']:.3f}, "
                    f"edge_density={cues['edge_density_all']:.3f})."
                ),
            )

        # 3. Multi-cue Screenshot / UI / Document / Diagram / Collage rejection
        ui_score = float(cues["ui_document_score"])
        strong_ui_layout = (
            cues["axis_aligned_edge_ratio"] >= 0.26
            and cues["long_line_score"] >= 0.78
            and (cues["near_flat_gradient_ratio"] >= 0.25 or cues["exact_flat_ratio"] >= 0.30)
        )
        if (
            ui_score >= 0.62
            or (ui_score >= 0.45 and (not self._resnet_cue_available or (max_pcb_sim or 0.0) < 0.82))
            or (strong_ui_layout and (not self._resnet_cue_available or (max_pcb_sim or 0.0) < 0.82))
        ):
            return _finish(
                ValidationStatus.UNSUPPORTED_CONTENT,
                UNSUPPORTED_IMAGE_USER_MESSAGE,
                (
                    f"Rejected due to screenshot/document/UI structure indicators "
                    f"(ui_document_score={ui_score:.3f}, axis_edge_ratio={cues['axis_aligned_edge_ratio']:.3f}, "
                    f"near_flat={cues['near_flat_gradient_ratio']:.3f}, "
                    f"exact_flat={cues['exact_flat_ratio']:.3f}, long_line={cues['long_line_score']:.3f}"
                    + (f", max_pcb_sim={max_pcb_sim:.3f}" if max_pcb_sim is not None else "")
                    + ")."
                ),
            )

        # 4. Domain suitability gate (ResNet18 semantic cue when active, structural fallback otherwise)
        if self._resnet_cue_available and max_pcb_sim is not None:
            if max_pcb_sim < 0.75:
                return _finish(
                    ValidationStatus.UNSUPPORTED_CONTENT,
                    UNSUPPORTED_IMAGE_USER_MESSAGE,
                    (
                        f"Rejected: image representation is outside the supported PCB1-PCB4 domain "
                        f"(max_pcb_similarity={max_pcb_sim:.3f} < 0.75, best_match={predicted_cat})."
                    ),
                )
            if max_pcb_sim < 0.81:
                return _finish(
                    ValidationStatus.UNCERTAIN,
                    (
                        "Uncertain input: CircuitSentry AI cannot confidently confirm whether this upload is a "
                        "complete supported PCB photograph (HC-SR04 front/back, IR obstacle sensor, or TP4056 charger).\n\n"
                        "Please upload a clearer, complete photograph of one supported PCB. "
                        "No AI inspection was performed and no anomaly score was generated."
                    ),
                    (
                        f"Borderline PCB domain similarity (max_pcb_similarity={max_pcb_sim:.3f} in [0.75, 0.81), "
                        f"best_match={predicted_cat}). Blocked conservatively from PatchCore scoring."
                    ),
                )
        else:
            # Structural fallback when verified frozen ResNet18 weights are not loaded (e.g. unit test fixtures)
            if cues["center_edge_density"] < 0.04 or cues["center_active_blocks"] < 4:
                return _finish(
                    ValidationStatus.UNSUPPORTED_CONTENT,
                    UNSUPPORTED_IMAGE_USER_MESSAGE,
                    (
                        f"Rejected under structural fallback: insufficient centered PCB component edge structure "
                        f"(center_edge_density={cues['center_edge_density']:.3f}, "
                        f"center_active_blocks={cues['center_active_blocks']}/16)."
                    ),
                )
            if cues["center_edge_density"] < 0.07 or cues["center_active_blocks"] < 6:
                return _finish(
                    ValidationStatus.UNCERTAIN,
                    (
                        "Uncertain input: insufficient PCB component detail detected in the center region. "
                        "Please upload a clearer, complete PCB photograph. No anomaly score was generated."
                    ),
                    (
                        f"Borderline structural detail (center_edge_density={cues['center_edge_density']:.3f}, "
                        f"center_active_blocks={cues['center_active_blocks']}/16)."
                    ),
                )

        # 5. Category compatibility check (cautious: never auto-switches category)
        if (
            self._resnet_cue_available
            and predicted_cat is not None
            and max_pcb_sim is not None
            and category_margin is not None
            and predicted_cat != selected_cat
            and max_pcb_sim >= 0.85
            and category_margin >= 0.05
        ):
            sel_desc = CATEGORY_HUMAN_LABELS.get(selected_cat, selected_cat.upper())
            pred_desc = CATEGORY_HUMAN_LABELS.get(predicted_cat, predicted_cat.upper())
            return _finish(
                ValidationStatus.CATEGORY_MISMATCH,
                (
                    f"Possible PCB category mismatch detected.\n\n"
                    f"You selected {selected_cat.upper()} ({sel_desc}), but the uploaded board visually aligns "
                    f"more closely with {predicted_cat.upper()} ({pred_desc}) "
                    f"(similarity {max_pcb_sim:.3f} vs {selected_pcb_sim:.3f}).\n\n"
                    f"Please verify and update the PCB Category in the left panel before running inspection. "
                    f"No AI inspection was performed and no anomaly score was generated."
                ),
                (
                    f"Category mismatch: selected={selected_cat} (sim={selected_pcb_sim:.4f}) vs "
                    f"predicted={predicted_cat} (sim={max_pcb_sim:.4f}, margin={category_margin:.4f})."
                ),
            )

        # 6. Non-mutating image-quality checks
        quality_issues: list[str] = []
        if cues["min_side"] < 256 or cues["max_side"] < 384:
            quality_issues.append(
                f"Low resolution ({cues['width']}x{cues['height']} px; recommended >= 384 px longest side)."
            )
        if cues["laplacian_var"] < 15.0:
            quality_issues.append(
                f"Excessive blur detected (Laplacian variance={cues['laplacian_var']:.2f} < 15.0)."
            )
        if cues["mean_luma"] < 15.0 or cues["dark_clip_frac"] > 0.85:
            quality_issues.append(
                f"Extreme dark underexposure (mean_luma={cues['mean_luma']:.1f}, "
                f"near_black={cues['dark_clip_frac']:.2f})."
            )
        elif cues["mean_luma"] > 240.0 or cues["bright_clip_frac"] > 0.85:
            quality_issues.append(
                f"Extreme bright overexposure (mean_luma={cues['mean_luma']:.1f}, "
                f"near_white={cues['bright_clip_frac']:.2f})."
            )
        if cues["center_edge_density"] < 0.08 or cues["center_active_blocks"] < 6:
            quality_issues.append(
                f"Low centered board texture/possible occlusion "
                f"(center_edge_density={cues['center_edge_density']:.3f}, "
                f"active_blocks={cues['center_active_blocks']}/16)."
            )

        if quality_issues:
            return _finish(
                ValidationStatus.QUALITY_WARNING,
                (
                    "Image quality warning: this appears to be a supported PCB photograph, "
                    "but image quality issues were detected (" + "; ".join(quality_issues) + "). "
                    "Original pixels will not be altered. Acknowledge the warning to proceed or upload a clearer image."
                ),
                "Supported PCB domain verified with non-blocking quality warnings requiring operator acknowledgement.",
                quality_issues=tuple(quality_issues),
                extra_warnings=tuple(quality_issues),
            )

        # 7. Accepted
        sim_note = (
            f"domain_similarity={selected_pcb_sim:.3f}, best_match={predicted_cat}"
            if selected_pcb_sim is not None
            else f"structural_center_edges={cues['center_edge_density']:.3f}"
        )
        return _finish(
            ValidationStatus.ACCEPTED,
            (
                f"PCB input suitability verified for {selected_cat.upper()} "
                f"({CATEGORY_HUMAN_LABELS.get(selected_cat, selected_cat)}). Ready for PatchCore inspection."
            ),
            (
                f"Accepted: {sim_note}, ui_document_score={ui_score:.3f}, "
                f"center_active_blocks={cues['center_active_blocks']}/16, "
                f"laplacian_var={cues['laplacian_var']:.1f}."
            ),
        )
