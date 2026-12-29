"""Inspection result summary cards, framed visual panels, and technical metadata."""

from __future__ import annotations

import html
from typing import Any

import numpy as np
import streamlit as st

from app.components.config import ensure_src_on_path
from app.components.rendering import render_continuous_heatmap

ensure_src_on_path()

from circuitsentry.inference.engine import InspectionResult  # noqa: E402


def render_inspection_results(
    result: InspectionResult,
    original_rgb: np.ndarray,
    display_name: str,
    device_label: str,
    manifest: dict[str, Any],
) -> None:
    """Display typed InspectionResult decision banner, white Glacier Blue KPIs, panels, and metadata."""
    st.markdown('<h2 class="section-heading">Inspection Result</h2>', unsafe_allow_html=True)

    if result.requires_review:
        banner_cls = "cs-decision-review"
        headline = f"[REVIEW REQUIRED] Decision: {html.escape(result.decision)} — Operator Visual Inspection Recommended"
        subtext = (
            f"Image anomaly score ({result.anomaly_score:.4f}) is at or above the frozen "
            f"{html.escape(result.category.upper())} val_normal p95 calibration threshold ({result.image_threshold:.4f}). "
            "Inspect highlighted regions before disposition; never rely on automated rejection alone."
        )
    else:
        banner_cls = "cs-decision-ok"
        headline = f"[WITHIN THRESHOLD] Decision: {html.escape(result.decision)} — No Score Outlier Above Frozen Threshold"
        subtext = (
            f"Image anomaly score ({result.anomaly_score:.4f}) is below the frozen "
            f"{html.escape(result.category.upper())} val_normal p95 threshold ({result.image_threshold:.4f}). "
            "Note: This status is not proof that the PCB is defect-free and does not authorize automatic production approval."
        )

    st.markdown(
        f"<div class='{banner_cls}'>"
        f"<p class='cs-decision-title'>{headline}</p>"
        f"<p class='cs-decision-sub'>{subtext}</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4, gap="small")
    metrics = [
        ("Anomaly Score (L2 Distance)", f"{result.anomaly_score:.4f}"),
        ("Frozen Threshold (val_p95)", f"{result.image_threshold:.4f}"),
        ("Inference Latency", f"{result.inference_latency_ms:.2f} ms"),
        ("Dimensions (W x H)", f"{result.original_width} x {result.original_height}"),
    ]
    for col, (lbl, val) in zip((m1, m2, m3, m4), metrics):
        with col:
            st.markdown(
                "<div class='metric-card'>"
                f"<div class='metric-label'>{html.escape(lbl)}</div>"
                f"<div class='metric-value'>{html.escape(val)}</div>"
                "</div>",
                unsafe_allow_html=True,
            )

    if result.warnings:
        st.warning(
            "Input quality notice (non-blocking — original image evaluated without alteration): "
            + "; ".join(result.warnings)
        )

    heatmap_rgb = render_continuous_heatmap(result.anomaly_map)

    c1, c2, c3 = st.columns(3, gap="small")
    with c1:
        with st.container(border=True, key="cs_result_panel_orig"):
            st.caption("Original PCB")
            st.image(original_rgb, caption=f"Original ({display_name})", width="stretch")
    with c2:
        with st.container(border=True, key="cs_result_panel_heat"):
            st.caption("Anomaly Response")
            st.image(heatmap_rgb, caption="Continuous Inferno Model Response", width="stretch")
    with c3:
        with st.container(border=True, key="cs_result_panel_overlay"):
            st.caption("Inspection Overlay")
            st.image(result.anomaly_overlay, caption="Spatial Localization Overlay", width="stretch")

    st.markdown(
        "<div class='cs-caption-note'>"
        "<strong>Localization Note:</strong> The anomaly heatmap shows model response, not exact defect boundaries."
        "</div>",
        unsafe_allow_html=True,
    )

    cat_meta = manifest["categories"][result.category]
    with st.expander("Technical Details & Calibration Metadata", expanded=False):
        st.markdown(
            f"- **Uploaded Display Name (Unsaved):** `{display_name}`\n"
            f"- **Selected PCB Category:** `{result.category}` (`{cat_meta['bank_shape'][0]:,} x {cat_meta['bank_shape'][1]}` bank)\n"
            f"- **Model Name & Version:** `{result.model_name}` (`v{result.model_version}`)\n"
            f"- **Backbone:** `ResNet18 (IMAGENET1K_V1, layer2 + layer3, 384-D)`\n"
            f"- **Image Dimensions:** `{result.original_width} x {result.original_height}` (exact aspect-preserving inference)\n"
            f"- **Image-Level Anomaly Score:** `{result.anomaly_score:.6f}` _(uncalibrated Euclidean L2 max patch distance — not a percentage or probability)_\n"
            f"- **Frozen Image Threshold (`val_normal p95`):** `{result.image_threshold:.6f}`\n"
            f"- **Pixel Reference Threshold (`val_normal p99.5`):** `{result.pixel_threshold:.6f}` _(reference only; heatmaps shown unthresholded)_\n"
            f"- **Inference Latency:** `{result.inference_latency_ms:.3f} ms`\n"
            f"- **Processing Device:** `{device_label}`\n"
            f"- **ROI Cropping / Masking:** `Disabled (Frozen Phase 3 Pipeline Preserved)`\n"
            f"- **Input-Quality Warnings:** `{', '.join(result.warnings) if result.warnings else 'None'}`"
        )
