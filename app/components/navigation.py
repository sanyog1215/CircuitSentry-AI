"""Navigation state and query-parameter routing for CircuitSentry AI."""

from __future__ import annotations

import streamlit as st

NAV_OVERVIEW = "Overview"
NAV_INSPECT = "Inspect PCB"
NAV_MODEL_INTEL = "Model Intelligence"
NAV_SECTIONS: tuple[str, ...] = (NAV_OVERVIEW, NAV_INSPECT, NAV_MODEL_INTEL)

PAGE_SLUGS: dict[str, str] = {
    "overview": NAV_OVERVIEW,
    "inspect": NAV_INSPECT,
    "model": NAV_MODEL_INTEL,
}

SECTION_TO_SLUG: dict[str, str] = {section: slug for slug, section in PAGE_SLUGS.items()}

NAV_BUTTON_KEYS: dict[str, str] = {
    NAV_OVERVIEW: "cs_nav_overview",
    NAV_INSPECT: "cs_nav_inspect",
    NAV_MODEL_INTEL: "cs_nav_intel",
}


def sync_section_from_query_params() -> str:
    """Resolve active page cleanly from URL query param (?page=overview|inspect|model) or session state."""
    raw_page = st.query_params.get("page")
    if isinstance(raw_page, list):
        raw_page = raw_page[0] if raw_page else None
    if isinstance(raw_page, str):
        mapped = PAGE_SLUGS.get(raw_page.strip().lower())
        if mapped is not None:
            st.session_state["cs_active_section"] = mapped
            return mapped

    cur = st.session_state.get("cs_active_section", NAV_OVERVIEW)
    return cur if cur in NAV_SECTIONS else NAV_OVERVIEW


def get_active_section() -> str:
    """Return active page synchronized with st.query_params and st.session_state."""
    return sync_section_from_query_params()


def set_active_section(section: str) -> None:
    """Switch active page in both session_state and URL query parameters."""
    if section in NAV_SECTIONS:
        st.session_state["cs_active_section"] = section
        slug = SECTION_TO_SLUG.get(section, "overview")
        st.query_params["page"] = slug
