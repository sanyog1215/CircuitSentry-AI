"""Top navbar and grounded footer HTML matching Glacier Blue light-theme shell."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from app.components.config import APP_TITLE
from app.components.navigation import (
    NAV_INSPECT,
    NAV_MODEL_INTEL,
    NAV_OVERVIEW,
    SECTION_TO_SLUG,
)


def render_shell_header(
    manifest: dict[str, Any] | None,
    device_label: str,
    engine_ready: bool,
    active_section: str,
) -> str:
    """Render exact top navbar with active tab highlighting and live telemetry pills."""
    if manifest is not None and engine_ready:
        dot_cls = ""
        status_label = f"Online · {device_label}"
        ver_label = f"v{manifest['model_version']}"
    else:
        dot_cls = " offline"
        status_label = f"Offline · {device_label}"
        ver_label = "Unavailable"

    nav_links: list[str] = []
    for label in (NAV_OVERVIEW, NAV_INSPECT, NAV_MODEL_INTEL):
        slug = SECTION_TO_SLUG[label]
        active_cls = " active" if label == active_section else ""
        nav_links.append(
            f'<a class="nav-tab{active_cls}" href="?page={slug}" target="_self">{html.escape(label)}</a>'
        )

    st.markdown(
        '<div class="top-nav">'
        '<div class="brand-group">'
        '<svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#1579E6" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="6" y="6" width="12" height="12" rx="2"></rect>'
        '<rect x="9.5" y="9.5" width="5" height="5" rx="0.5"></rect>'
        '<path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"></path>'
        "</svg>"
        "<div>"
        f'<div class="brand-name">{html.escape(APP_TITLE.upper())}</div>'
        '<div class="brand-sub">Industrial Intelligence</div>'
        "</div>"
        "</div>"
        '<div class="nav-tabs">'
        + "".join(nav_links)
        + "</div>"
        '<div class="nav-right">'
        '<div class="status-pill-nav">'
        f'<span class="status-dot-sm{dot_cls}"></span>'
        f"{html.escape(status_label)}"
        "</div>"
        f'<div class="model-chip">Model {html.escape(ver_label)}</div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    return active_section


def render_app_footer(
    manifest: dict[str, Any] | None,
    active_section: str,
) -> None:
    """Render grounded footer with single research disclaimer and contextual navigation CTA."""
    version_str = f"v{manifest['model_version']}" if manifest is not None else "v1.0.0"
    license_str = (
        str(manifest["attribution"]["dataset_license"])
        if manifest is not None
        else "Creative Commons Attribution 4.0 International (CC BY 4.0)"
    )
    if active_section == NAV_MODEL_INTEL:
        cta_slug = SECTION_TO_SLUG[NAV_INSPECT]
        cta_label = "Open Inspect PCB"
    else:
        cta_slug = SECTION_TO_SLUG[NAV_MODEL_INTEL]
        cta_label = "Model Information"

    st.markdown(
        '<div class="cs-app-footer">'
        '<div class="brand-group">'
        '<svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="#1579E6" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="6" y="6" width="12" height="12" rx="2"></rect>'
        '<rect x="9.5" y="9.5" width="5" height="5" rx="0.5"></rect>'
        '<path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"></path>'
        "</svg>"
        "<div>"
        f'<div class="cs-footer-brand">{html.escape(APP_TITLE)} · {html.escape(version_str)}</div>'
        '<div class="cs-footer-sub">Industrial PCB Visual Inspection &amp; Defect Localization</div>'
        "</div>"
        "</div>"
        '<div class="cs-footer-disclaimer">'
        "<strong>Human-in-the-Loop Research Prototype:</strong> Designed solely to support operator inspection. "
        "Not a certified manufacturing quality-control system; never issues automated pass/reject rulings. "
        f"Dataset attribution: Amazon Science VisA PCB1–PCB4 ({html.escape(license_str)})."
        "</div>"
        f'<a class="btn-secondary" href="?page={cta_slug}" target="_self">{html.escape(cta_label)}</a>'
        "</div>",
        unsafe_allow_html=True,
    )
