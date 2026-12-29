"""Model Intelligence technical documentation in consistent light Glacier Blue styling."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from app.components.design_tokens import BENCHMARK_HIGHLIGHTS, PALETTE
from app.components.navigation import NAV_INSPECT, NAV_OVERVIEW, SECTION_TO_SLUG


def _pipeline_architecture_svg() -> str:
    """Return a clean 7-stage light Glacier Blue SVG diagram of the frozen PatchCore 1% pipeline."""
    midnight = PALETTE["midnight_blue"]
    deep_ocean = PALETTE["deep_ocean"]
    electric = PALETTE["electric_blue"]
    glacier = PALETTE["glacier_blue"]
    ice = PALETTE["ice_blue"]
    arctic = PALETTE["arctic_white"]
    white = PALETTE["white"]

    stages = [
        (12, 132, "1. PCB Image", "384 px Aspect", "Pad mult-16", electric),
        (166, 128, "2. ResNet18", "IMAGENET1K_V1", "Frozen eval()", deep_ocean),
        (316, 148, "3. Layer2 + Layer3", "128-D + 256-D", "3x3 AvgPool", electric),
        (486, 148, "4. Patch Embeddings", "384-D Vectors", "Bilinear Align", glacier),
        (656, 166, "5. Category Memory Bank", "1% JL Coreset", "PCB1-PCB4 Isolated", midnight),
        (844, 166, "6. Nearest-Neighbour", "Exact L2 Search", "raw_max Score", electric),
        (1032, 148, "7. Anomaly Map", "Post-Crop s=4.0", "Inferno Overlay", deep_ocean),
    ]

    blocks: list[str] = []
    for idx, (x, w, title, line1, line2, stroke_c) in enumerate(stages):
        cx = x + (w / 2.0)
        blocks.append(
            f"<rect x='{x}' y='22' width='{w}' height='86' rx='10' fill='{white}' "
            f"stroke='{stroke_c}' stroke-width='1.6'/>"
            f"<text x='{cx:.1f}' y='49' fill='{midnight}' font-size='11.2' font-weight='700'>{html.escape(title)}</text>"
            f"<text x='{cx:.1f}' y='69' fill='{deep_ocean}' font-size='10.2'>{html.escape(line1)}</text>"
            f"<text x='{cx:.1f}' y='87' fill='{electric}' font-size='9.8' font-weight='600'>{html.escape(line2)}</text>"
        )
        if idx < len(stages) - 1:
            next_x = stages[idx + 1][0]
            x1 = x + w + 2
            x2 = next_x - 3
            blocks.append(
                f"<line x1='{x1}' y1='65' x2='{x2}' y2='65' stroke='{electric}' "
                "stroke-width='1.8' marker-end='url(#csLightArrow)'/>"
            )

    return (
        "<div class='cs-pipeline-box'>"
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1192 132' width='100%' "
        "role='img' aria-label='PatchCore 1% Seven-Stage Inference Architecture'>"
        "<defs>"
        f"<marker id='csLightArrow' viewBox='0 0 10 10' refX='8' refY='5' "
        "markerWidth='6' markerHeight='6' orient='auto-start-reverse'>"
        f"<path d='M 0 1 L 10 5 L 0 9 z' fill='{electric}'/>"
        "</marker>"
        "</defs>"
        f"<rect x='0' y='0' width='1192' height='132' rx='10' fill='{arctic}' stroke='{ice}'/>"
        "<g font-family='ui-monospace, Consolas, monospace' text-anchor='middle'>"
        + "".join(blocks)
        + "</g>"
        "</svg>"
        "</div>"
    )


def _intel_card(title: str, subtitle: str, bullets: list[str]) -> str:
    items = "".join(f"<li>{b}</li>" for b in bullets)
    return (
        '<div class="cs-intel-card">'
        f'<div class="cs-intel-title">{html.escape(title)}</div>'
        f'<div class="cs-intel-sub">{html.escape(subtitle)}</div>'
        f'<ul class="cs-intel-list">{items}</ul>'
        "</div>"
    )


def render_model_intelligence_section(manifest: dict[str, Any] | None) -> None:
    """Render visual Model Intelligence view with white Glacier Blue cards and 7-stage pipeline SVG."""
    st.markdown(
        '<div class="cs-page-header-card">'
        '<h1 class="cs-page-header-title">Model Intelligence &amp; Technical Architecture</h1>'
        '<p class="cs-page-header-sub">Frozen PatchCore 1% architecture specifications from circuitsentry_v1. '
        "Zero dataset images are rendered in this technical reference.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown(_pipeline_architecture_svg(), unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown(
            _intel_card(
                "1. Backbone & Multi-Scale Feature Fusion",
                "Frozen ResNet18 + Local Patch Aggregation",
                [
                    "<strong>Backbone:</strong> TorchVision <code>ResNet18</code> (<code>IMAGENET1K_V1</code>, 46.8 MB), executed strictly in <code>eval()</code> mode with gradients disabled.",
                    "<strong>Layer Aggregation:</strong> Extracts <code>layer2</code> (128-D) and <code>layer3</code> (256-D), applies <code>3x3</code> average pooling (<code>stride=1, padding=1</code>), aligns spatially via bilinear interpolation, and concatenates into <strong>384-D</strong> patch vectors.",
                    "<strong>Geometry Preservation:</strong> Longest side resized to <code>384 px</code> (<code>INTER_AREA</code>), zero-padded to multiples of 16 without cropping or distortion.",
                ],
            )
            + _intel_card(
                "3. Four Independent Category Models",
                "Isolated Memory Banks & Normal-Only Fitting",
                [
                    "<strong>Category Isolation:</strong> <code>PCB1</code>, <code>PCB2</code>, <code>PCB3</code>, and <code>PCB4</code> keep separate normal memory banks (16.2–21.6 MB each) due to distinct component layouts.",
                    "<strong>Normal-Only Fitting:</strong> Banks are built solely from normal <code>train_core</code> captures (~766–769 images per category).",
                    "<strong>JL Coreset Subsampling (1%):</strong> 128-D Johnson–Lindenstrauss <code>SparseRandomProjection</code> (<code>seed=42</code>) selects representative vectors, retaining full <strong>384-D <code>float32</code></strong> embeddings for inference.",
                ],
            ),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _intel_card(
                "2. Exact Scoring, Localization & Calibration",
                "Uncalibrated L2 Distance + Post-Crop Smoothing",
                [
                    "<strong>Chunked Nearest-Neighbour:</strong> Exact Euclidean (<code>L2</code>) distances between query patches and the selected memory bank (<code>chunk_size=4096</code>).",
                    "<strong>Image Score (<code>raw_max</code>):</strong> Maximum pre-smoothing patch distance compared against the category <code>val_normal p95</code> threshold.",
                    "<strong>Continuous Heatmap:</strong> Unpadded patch response smoothed with Gaussian <code>sigma=4.0</code>, resized to source dimensions, and rendered in <code>COLORMAP_INFERNO</code>.",
                    "<strong>Calibration Boundary:</strong> Thresholds (<code>val_p95</code>, <code>val_p97.5</code>, <code>val_p99</code>, <code>pix_p99.5</code>) calibrated strictly from held-out normal <code>val_normal</code> boards.",
                ],
            )
            + _intel_card(
                "4. Historical Phase 3 Benchmark Summary",
                BENCHMARK_HIGHLIGHTS["protocol_note"],
                [
                    f"<strong>Image Macro AUROC:</strong> <code>{BENCHMARK_HIGHLIGHTS['image_macro_auroc']}</code> (equal-weight mean across PCB1–PCB4).",
                    f"<strong>Pixel Macro AUROC:</strong> <code>{BENCHMARK_HIGHLIGHTS['pixel_macro_auroc']}</code> | <strong>AUPRO @ FPR&lt;=0.30:</strong> <code>{BENCHMARK_HIGHLIGHTS['aupro_030']}</code>.",
                    f"<strong>Holdout Scope:</strong> <code>{BENCHMARK_HIGHLIGHTS['final_eval_population']}</code> reserved clean VisA PCB evaluation set.",
                    "<strong>Known Limitations:</strong> Requires explicit category selection; ROI remains disabled; uncalibrated L2 scores; <code>NO_ALERT_ABOVE_THRESHOLD</code> never certifies zero defects.",
                ],
            ),
            unsafe_allow_html=True,
        )

    if manifest is not None:
        st.markdown('<h2 class="section-heading section-heading--spaced">Packaged Category Specifications</h2>', unsafe_allow_html=True)
        rows_md = [
            "| Category | Memory Bank Shape | Uncompressed RAM | Frozen `val_p95` (Image) | Reference `pix_p99.5` | Feature Grid |",
            "|---|---|---:|---:|---:|---|",
        ]
        grids = {"pcb1": "38 x 48", "pcb2": "38 x 48", "pcb3": "30 x 48", "pcb4": "40 x 48"}
        for cat, entry in manifest["categories"].items():
            vec_count, dim = entry["bank_shape"]
            ram_mb = (vec_count * dim * 4) / (1024.0 * 1024.0)
            rows_md.append(
                f"| `{cat.upper()}` | `{vec_count:,} x {dim}` | `{ram_mb:.2f} MB` | "
                f"`{entry['val_p95_threshold']:.6f}` | `{entry['pix_p99_5_threshold']:.6f}` | `{grids.get(cat, '—')}` |"
            )
        st.markdown("\n".join(rows_md))

    inspect_slug = SECTION_TO_SLUG[NAV_INSPECT]
    overview_slug = SECTION_TO_SLUG[NAV_OVERVIEW]
    st.markdown(
        '<div class="hero-actions" style="margin-top: 1.5rem;">'
        f'<a class="btn-primary" href="?page={inspect_slug}" target="_self">Start Inspection</a>'
        f'<a class="btn-secondary" href="?page={overview_slug}" target="_self">Back to Overview</a>'
        "</div>",
        unsafe_allow_html=True,
    )
