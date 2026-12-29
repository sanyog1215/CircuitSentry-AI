"""Compact prototype disclaimer footer / legacy About helper."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app.components.model_intelligence import render_model_intelligence_section


def render_about_panel(manifest: dict[str, Any] | None) -> None:
    """Render concise non-certification disclaimer footer (full docs live in Model Intelligence)."""
    st.info(
        "**Prototype Notice:** CircuitSentry AI is a research and engineering portfolio prototype "
        "designed strictly for human-in-the-loop review support. It is **not** a certified "
        "manufacturing quality-control system and must not perform automated pass/reject disposition."
    )
    if manifest is not None:
        st.caption(
            f"Release Bundle: {manifest['model_name']} v{manifest['model_version']} | "
            f"License Attribution: {manifest['attribution']['dataset_license']}"
        )


__all__ = ["render_about_panel", "render_model_intelligence_section"]
