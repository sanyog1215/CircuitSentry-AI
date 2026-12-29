"""Glacier Blue dark-navy sidebar navigation, interactive telemetry cards, preview, scanning beam, and heatmaps."""

from __future__ import annotations

import base64
import html
from typing import Any

import cv2
import numpy as np
import streamlit as st

from app.components.config import CATEGORY_DISPLAY_MAP, ensure_src_on_path
from app.components.navigation import (
    NAV_INSPECT,
    NAV_MODEL_INTEL,
    NAV_OVERVIEW,
    SECTION_TO_SLUG,
)

ensure_src_on_path()

from circuitsentry.inference.engine import SUPPORTED_CATEGORIES  # noqa: E402


def _render_sidebar_nav_html(active_section: str) -> str:
    """Render compact Workspace button-style navigation wired to ?page= routing."""
    nav_items = (
        (
            NAV_OVERVIEW,
            '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<rect x="3" y="3" width="7" height="7"></rect><rect x="14" y="3" width="7" height="7"></rect>'
            '<rect x="14" y="14" width="7" height="7"></rect><rect x="3" y="14" width="7" height="7"></rect>'
            "</svg>",
        ),
        (
            NAV_INSPECT,
            '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line>'
            "</svg>",
        ),
        (
            NAV_MODEL_INTEL,
            '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<rect x="4" y="4" width="16" height="16" rx="2"></rect><rect x="9" y="9" width="6" height="6"></rect>'
            "</svg>",
        ),
    )
    links: list[str] = []
    for label, icon_svg in nav_items:
        slug = SECTION_TO_SLUG[label]
        active_cls = " active" if label == active_section else ""
        links.append(
            f'<a class="sidebar-nav-btn{active_cls}" href="?page={slug}" target="_self">'
            f"{icon_svg}{html.escape(label)}</a>"
        )
    return '<div class="sidebar-section-label">Workspace</div><div class="sidebar-nav">' + "".join(links) + "</div>"


def _telemetry_card_html(
    icon_svg: str,
    label: str,
    value: str,
    status_cls: str = "",
    label_extra_html: str = "",
    value_prefix_html: str = "",
) -> str:
    icon_box_cls = f"telemetry-icon-box {status_cls}".strip()
    return (
        '<div class="telemetry-card">'
        f'<div class="{icon_box_cls}">{icon_svg}</div>'
        '<div class="telemetry-body">'
        '<div class="telemetry-head">'
        f'<div class="telemetry-label">{html.escape(label)}</div>'
        f"{label_extra_html}"
        "</div>"
        f'<div class="telemetry-value">{value_prefix_html}{html.escape(value)}</div>'
        "</div>"
        "</div>"
    )


def _sidebar_tip_html(tip_html: str) -> str:
    return (
        '<div class="sidebar-tip">'
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#5BAFF9" stroke-width="2" '
        'style="min-width:16px; margin-top:2px;" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"></circle>'
        '<line x1="12" y1="16" x2="12" y2="12"></line>'
        '<line x1="12" y1="8" x2="12.01" y2="8"></line>'
        "</svg>"
        f"<span>{tip_html}</span>"
        "</div>"
    )


def _gpu_bars_html(device_label: str) -> str:
    if "CUDA" in device_label.upper():
        return '<span class="gpu-bars" aria-hidden="true"><span></span><span></span><span></span></span>'
    return ""


def _render_telemetry_cards(
    manifest: dict[str, Any] | None,
    device_label: str,
    loaded_categories: tuple[str, ...],
    title_text: str,
    tip_html: str,
    active_section: str,
) -> None:
    """Render dark-navy sidebar with Workspace nav and interactive Glacier Blue telemetry cards."""
    num_cats = len(SUPPORTED_CATEGORIES)
    cat_list = ", ".join(c.upper() for c in SUPPORTED_CATEGORIES)

    if manifest is not None and len(loaded_categories) == num_cats:
        status_cls = "online"
        status_dot = '<div class="status-dot-live"></div>'
        status_inline = '<span class="status-dot-inline" aria-hidden="true"></span>'
        status_val = "Online · Offline SHA-256 Verified"
        rel_val = f"v{manifest['model_version']}"
        total_vecs = sum(int(c["bank_shape"][0]) for c in manifest["categories"].values())
        banks_val = f"{len(loaded_categories)} / {num_cats} ({total_vecs:,} vectors)"
    else:
        status_cls = "offline"
        status_dot = '<div class="status-dot-lg offline"></div>'
        status_inline = ""
        status_val = "Offline · Verification Failed"
        rel_val = f"v{manifest['model_version']}" if manifest is not None else "Unavailable"
        banks_val = f"{len(loaded_categories)} / {num_cats} loaded"

    tag_svg = (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"></path>'
        '<line x1="7" y1="7" x2="7.01" y2="7"></line>'
        "</svg>"
    )
    chip_svg = (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="4" y="4" width="16" height="16" rx="2"></rect>'
        '<rect x="9" y="9" width="6" height="6"></rect>'
        '<path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"></path>'
        "</svg>"
    )
    grid_svg = (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="3" y="3" width="7" height="7"></rect><rect x="14" y="3" width="7" height="7"></rect>'
        '<rect x="14" y="14" width="7" height="7"></rect><rect x="3" y="14" width="7" height="7"></rect>'
        "</svg>"
    )
    db_svg = (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<ellipse cx="12" cy="5" rx="9" ry="3"></ellipse>'
        '<path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"></path>'
        '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path>'
        "</svg>"
    )

    with st.sidebar:
        st.markdown(
            '<div class="sidebar-title">'
            '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#5BAFF9" '
            'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
            '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>'
            "</svg>"
            f"{html.escape(title_text)}"
            "</div>"
            + _render_sidebar_nav_html(active_section)
            + '<div class="sidebar-section-label">System Telemetry</div>'
            + _telemetry_card_html(
                status_dot,
                "Status:",
                status_val,
                status_cls=status_cls,
                value_prefix_html=status_inline,
            )
            + _telemetry_card_html(tag_svg, "Release:", rel_val)
            + _telemetry_card_html(
                chip_svg,
                "Hardware:",
                device_label,
                label_extra_html=_gpu_bars_html(device_label),
            )
            + _telemetry_card_html(grid_svg, "Supported Categories:", cat_list)
            + _telemetry_card_html(db_svg, "Banks Loaded:", banks_val)
            + _sidebar_tip_html(tip_html),
            unsafe_allow_html=True,
        )


def render_sidebar(
    manifest: dict[str, Any] | None,
    device_label: str,
    loaded_categories: tuple[str, ...],
    active_section: str = NAV_OVERVIEW,
) -> str:
    """Render dark Glacier Blue sidebar adapted cleanly to the active view."""
    saved_cat = str(st.session_state.get("cs_selected_category", "pcb1"))
    if saved_cat not in SUPPORTED_CATEGORIES:
        saved_cat = "pcb1"

    if active_section == NAV_INSPECT:
        with st.sidebar:
            st.markdown(
                '<div class="sidebar-title">'
                '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#5BAFF9" '
                'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
                '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline>'
                "</svg>"
                "Inspection Setup"
                "</div>"
                + _render_sidebar_nav_html(active_section),
                unsafe_allow_html=True,
            )
            selected_cat = st.selectbox(
                "PCB Category (Required)",
                options=list(SUPPORTED_CATEGORIES),
                format_func=lambda c: CATEGORY_DISPLAY_MAP.get(c, c.upper()),
                index=list(SUPPORTED_CATEGORIES).index(saved_cat),
                key="cs_selected_category",
                help="Explicit category selection is required; automatic PCB classification is disabled.",
            )

            chip_svg = (
                '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
                '<rect x="4" y="4" width="16" height="16" rx="2"></rect>'
                '<rect x="9" y="9" width="6" height="6"></rect>'
                "</svg>"
            )
            db_svg = (
                '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
                '<ellipse cx="12" cy="5" rx="9" ry="3"></ellipse>'
                '<path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"></path>'
                '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path>'
                "</svg>"
            )
            tag_svg = (
                '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
                'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
                '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>'
                '<polyline points="9 12 11 14 15 10"></polyline>'
                "</svg>"
            )

            if manifest is not None and len(loaded_categories) == len(SUPPORTED_CATEGORIES):
                cat_info = manifest["categories"][selected_cat]
                bank_rows, bank_dim = cat_info["bank_shape"]
                ram_mb = (bank_rows * bank_dim * 4) / (1024.0 * 1024.0)
                st.markdown(
                    '<div class="sidebar-section-label">System Telemetry</div>'
                    + _telemetry_card_html(
                        tag_svg,
                        f"Selected Bank ({selected_cat.upper()}):",
                        f"{bank_rows:,} x {bank_dim} ({ram_mb:.2f} MB) · val_p95 = {cat_info['val_p95_threshold']:.4f}",
                    )
                    + _telemetry_card_html(
                        db_svg,
                        "Frozen Model Profile:",
                        f"{manifest['model_name']} v{manifest['model_version']} · ResNet18 {manifest['preprocessing']['resolution_max_side']} px",
                    )
                    + _telemetry_card_html(
                        chip_svg,
                        "Hardware:",
                        device_label,
                        label_extra_html=_gpu_bars_html(device_label),
                    )
                    + _sidebar_tip_html(
                        "1. Confirm matching PCB category. 2. Upload image. 3. Click <b>Inspect PCB</b>. "
                        "Uploaded bytes stay strictly in temporary RAM."
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.error("Release bundle unavailable — verify offline SHA-256 checksums.")
        return selected_cat

    if active_section == NAV_MODEL_INTEL:
        _render_telemetry_cards(
            manifest=manifest,
            device_label=device_label,
            loaded_categories=loaded_categories,
            title_text="Architecture Telemetry",
            tip_html="Switch to <b>Inspect PCB</b> from the workspace nav or action button to run live inference.",
            active_section=active_section,
        )
        return saved_cat

    _render_telemetry_cards(
        manifest=manifest,
        device_label=device_label,
        loaded_categories=loaded_categories,
        title_text="System Telemetry",
        tip_html="Select <b>Inspect PCB</b> from the workspace nav or hero CTA to run board inspection.",
        active_section=active_section,
    )
    return saved_cat


def render_uploaded_preview(
    rgb_preview: np.ndarray,
    display_name: str,
    width: int,
    height: int,
) -> None:
    """Render aspect-preserving uploaded PCB preview visually distinct from result images."""
    aspect = (width / float(height)) if height > 0 else 0.0
    with st.container(border=True, key="cs_upload_preview_box"):
        st.caption("Inspection Bay — Pre-Inference Upload Preview (Native Aspect Ratio)")
        st.image(
            rgb_preview,
            caption=f"Uploaded Preview — {display_name}",
            width="content",
        )
        st.markdown(
            f"<div class='cs-preview-badge'>Source Geometry: {int(width)} x {int(height)} px | "
            f"Aspect Ratio: {aspect:.2f}:1 | Pre-inspection only</div>",
            unsafe_allow_html=True,
        )


def render_scanning_indicator(rgb_preview: np.ndarray, category: str) -> None:
    """Render Glacier Blue scanning beam over the preview strictly while engine.inspect() runs."""
    safe_cat = html.escape(category.upper())
    h, w = rgb_preview.shape[:2]
    scale = min(1.0, 640.0 / float(max(h, w)))
    disp = (
        cv2.resize(
            rgb_preview,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0
        else rgb_preview
    )
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(disp, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    img_html = (
        f"<img src='data:image/jpeg;base64,{base64.b64encode(enc.tobytes()).decode('ascii')}' alt='Scanning PCB preview' />"
        if ok
        else ""
    )
    st.markdown(
        "<div class='cs-scan-stage' role='status' aria-live='polite'>"
        "<div class='cs-scan-img-wrap'>"
        f"{img_html}"
        "<div class='cs-scan-beam'></div>"
        "</div>"
        f"<div class='cs-scan-label'>Extracting ResNet18 layer2+layer3 features &amp; computing "
        f"{safe_cat} PatchCore 384-D distances...</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_continuous_heatmap(anomaly_map: np.ndarray) -> np.ndarray:
    """Render continuous model-response heatmap (INFERNO) visually distinct from binary masks."""
    vmin = float(np.percentile(anomaly_map, 5.0))
    vmax = float(np.percentile(anomaly_map, 99.8))
    norm = np.clip((anomaly_map - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    heat_bgr = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_INFERNO)
    return cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
