"""Overview landing dashboard matching exact Glacier Blue light-theme shell and dynamic telemetry."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from app.components.config import APP_SUBTITLE, APP_TAGLINE, APP_TITLE, ensure_src_on_path
from app.components.design_tokens import BENCHMARK_HIGHLIGHTS
from app.components.navigation import NAV_INSPECT, NAV_MODEL_INTEL, SECTION_TO_SLUG

ensure_src_on_path()

from circuitsentry.inference.engine import SUPPORTED_CATEGORIES  # noqa: E402


def render_overview_section(
    manifest: dict[str, Any] | None,
    device_label: str,
    engine_ready: bool,
    loaded_categories: tuple[str, ...],
) -> None:
    """Render Overview landing view with exact Glacier Blue hero card, telemetry grid, and Phase 3 highlights."""
    num_cats = len(SUPPORTED_CATEGORIES)
    cat_list_text = ", ".join(c.upper() for c in SUPPORTED_CATEGORIES)

    if manifest is not None and engine_ready:
        release_text = f"Release v{manifest['model_version']} · {manifest['model_name']}"
        status_text = f"System Online · {device_label}"
        dot_cls = ""
        total_vectors = sum(int(c["bank_shape"][0]) for c in manifest["categories"].values())
        banks_val = f"{len(loaded_categories)} / {num_cats} Loaded"
        banks_sub = f"{total_vectors:,} normal 384-D vectors verified"
        rel_val = f"v{manifest['model_version']}"
        rel_sub = f"{device_label} · Offline SHA-256 verified"
    else:
        release_text = "Release Bundle Unavailable"
        status_text = f"Initialization Failed · {device_label}"
        dot_cls = " offline"
        banks_val = f"0 / {num_cats} Loaded"
        banks_sub = "Checksum or bundle verification failed"
        rel_val = "Unavailable"
        rel_sub = f"{device_label} · Bundle verification failed"

    inspect_slug = SECTION_TO_SLUG[NAV_INSPECT]
    model_slug = SECTION_TO_SLUG[NAV_MODEL_INTEL]

    st.markdown(
        '<div class="hero-card">'
        '<svg class="hero-circuit-svg" viewBox="0 0 560 320" preserveAspectRatio="xMaxYMid slice" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        "<defs>"
        '<linearGradient id="pulseGrad" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#5BAFF9" stop-opacity="0" />'
        '<stop offset="50%" stop-color="#1579E6" stop-opacity="1" />'
        '<stop offset="100%" stop-color="#5BAFF9" stop-opacity="0" />'
        "</linearGradient>"
        "</defs>"
        '<path class="circuit-base" d="M 40 60 H 210 L 250 100 H 410 L 450 60 H 560" />'
        '<path class="circuit-base" d="M 0 165 H 165 L 220 110 H 360 L 415 165 H 560" />'
        '<path class="circuit-base" d="M 70 265 H 240 L 290 215 H 445 L 485 255 H 560" />'
        '<path class="circuit-base" d="M 360 110 V 0" />'
        '<path class="circuit-base" d="M 290 215 V 320" />'
        '<path class="circuit-pulse" d="M 40 60 H 210 L 250 100 H 410 L 450 60 H 560" />'
        '<path class="circuit-pulse delay-1" d="M 0 165 H 165 L 220 110 H 360 L 415 165 H 560" />'
        '<path class="circuit-pulse delay-2" d="M 70 265 H 240 L 290 215 H 445 L 485 255 H 560" />'
        '<circle class="circuit-node-glow" cx="250" cy="100" r="4" />'
        '<circle class="circuit-node" cx="250" cy="100" r="3.5" />'
        '<circle class="circuit-node-glow delay-1" cx="360" cy="110" r="4" />'
        '<circle class="circuit-node" cx="360" cy="110" r="3.5" />'
        '<circle class="circuit-node-glow delay-2" cx="415" cy="165" r="4" />'
        '<circle class="circuit-node" cx="415" cy="165" r="3.5" />'
        '<circle class="circuit-node-glow delay-1" cx="290" cy="215" r="4" />'
        '<circle class="circuit-node" cx="290" cy="215" r="3.5" />'
        '<circle class="circuit-node-glow" cx="450" cy="60" r="4" />'
        '<circle class="circuit-node" cx="450" cy="60" r="3.5" />'
        "</svg>"
        '<div class="hero-content">'
        '<svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="#1579E6" stroke-width="2.1" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="5" y="5" width="14" height="14" rx="2"></rect>'
        '<rect x="9" y="9" width="6" height="6"></rect>'
        '<path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"></path>'
        "</svg>"
        f'<div class="hero-eyebrow">{html.escape(APP_TITLE.upper())} · INDUSTRIAL VISION PLATFORM</div>'
        f'<h1 class="hero-title">{html.escape(APP_TAGLINE)}</h1>'
        '<p class="hero-subtitle">'
        f"{html.escape(APP_SUBTITLE)} powered by frozen PatchCore 1% "
        "category-specific memory banks and ResNet18 multi-scale patch embeddings."
        "</p>"
        '<div class="hero-pills">'
        '<span class="hero-pill">'
        f'<span class="status-dot-sm{dot_cls}"></span>'
        f"{html.escape(status_text)}"
        "</span>"
        f'<span class="hero-pill">{html.escape(release_text)}</span>'
        "</div>"
        '<div class="hero-actions">'
        f'<a class="btn-primary" href="?page={inspect_slug}" target="_self">'
        '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polygon points="5 3 19 12 5 21 5 3"></polygon>'
        "</svg>"
        "Start Inspection"
        "</a>"
        f'<a class="btn-secondary" href="?page={model_slug}" target="_self">Explore Model Intelligence</a>'
        "</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<h2 class="section-heading">System Overview</h2>'
        '<div class="overview-grid">'
        '<div class="metric-card">'
        '<div class="metric-icon">'
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<rect x="3" y="3" width="18" height="18" rx="2"></rect>'
        '<path d="M9 3v18M3 9h18M15 9v12"></path>'
        "</svg>"
        "</div>"
        '<div class="metric-label">Supported Categories</div>'
        f'<div class="metric-value">{num_cats} PCB Classes</div>'
        f'<div class="metric-desc">Explicit selection: {html.escape(cat_list_text)}</div>'
        "</div>"
        '<div class="metric-card">'
        '<div class="metric-icon">'
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<ellipse cx="12" cy="5" rx="9" ry="3"></ellipse>'
        '<path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"></path>'
        '<path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"></path>'
        "</svg>"
        "</div>"
        '<div class="metric-label">Memory Banks</div>'
        f'<div class="metric-value">{html.escape(banks_val)}</div>'
        f'<div class="metric-desc">{html.escape(banks_sub)}</div>'
        "</div>"
        '<div class="metric-card">'
        '<div class="metric-icon">'
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="3"></circle>'
        '<circle cx="12" cy="4" r="1.5"></circle><circle cx="12" cy="20" r="1.5"></circle>'
        '<circle cx="4" cy="12" r="1.5"></circle><circle cx="20" cy="12" r="1.5"></circle>'
        '<circle cx="6.3" cy="6.3" r="1.5"></circle><circle cx="17.7" cy="6.3" r="1.5"></circle>'
        '<circle cx="6.3" cy="17.7" r="1.5"></circle><circle cx="17.7" cy="17.7" r="1.5"></circle>'
        "</svg>"
        "</div>"
        '<div class="metric-label">Frozen Architecture</div>'
        '<div class="metric-value">PatchCore 1%</div>'
        '<div class="metric-desc">ResNet18 IMAGENET1K_V1 · layer2+layer3</div>'
        "</div>"
        '<div class="metric-card">'
        '<div class="metric-icon">'
        '<svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path>'
        '<polyline points="9 12 11 14 15 10"></polyline>'
        "</svg>"
        "</div>"
        '<div class="metric-label">Release &amp; Device</div>'
        f'<div class="metric-value">{html.escape(rel_val)}</div>'
        f'<div class="metric-desc">{html.escape(rel_sub)}</div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<h2 class="section-heading section-heading--spaced">{html.escape(BENCHMARK_HIGHLIGHTS["section_title"])}</h2>'
        f'<p class="section-caption">{html.escape(BENCHMARK_HIGHLIGHTS["protocol_note"])}</p>'
        '<div class="overview-grid">'
        '<div class="metric-card">'
        '<div class="metric-label">Image Macro AUROC</div>'
        f'<div class="metric-value">{html.escape(BENCHMARK_HIGHLIGHTS["image_macro_auroc"])}</div>'
        '<div class="metric-desc">4-category equal-weight mean</div>'
        "</div>"
        '<div class="metric-card">'
        '<div class="metric-label">Pixel Macro AUROC</div>'
        f'<div class="metric-value">{html.escape(BENCHMARK_HIGHLIGHTS["pixel_macro_auroc"])}</div>'
        '<div class="metric-desc">Full-image localization AUROC</div>'
        "</div>"
        '<div class="metric-card">'
        '<div class="metric-label">AUPRO @ FPR&lt;=0.30</div>'
        f'<div class="metric-value">{html.escape(BENCHMARK_HIGHLIGHTS["aupro_030"])}</div>'
        '<div class="metric-desc">Per-region overlap benchmark</div>'
        "</div>"
        '<div class="metric-card">'
        '<div class="metric-label">Final Eval Population</div>'
        f'<div class="metric-value">{html.escape(BENCHMARK_HIGHLIGHTS["final_eval_population"])}</div>'
        '<div class="metric-desc">Custom reserved clean holdout</div>'
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )
