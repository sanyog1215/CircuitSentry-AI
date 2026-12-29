"""CircuitSentry AI — Local Streamlit PCB Visual Inspection Application."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import streamlit as st  # noqa: E402

from app.components.brand import render_app_footer, render_shell_header  # noqa: E402
from app.components.config import (  # noqa: E402
    CATEGORY_DISPLAY_MAP,
    INDUSTRIAL_CSS,
    MAX_UPLOAD_MB,
    SUPPORTED_UPLOAD_EXTENSIONS,
    resolve_bundle_dir,
)
from app.components.model_intelligence import render_model_intelligence_section  # noqa: E402
from app.components.model_loader import (  # noqa: E402
    load_engine_safely,
    load_input_validator_safely,
)
from app.components.navigation import (  # noqa: E402
    NAV_INSPECT,
    NAV_MODEL_INTEL,
    NAV_OVERVIEW,
    get_active_section,
)
from app.components.overview import render_overview_section  # noqa: E402
from app.components.rendering import (  # noqa: E402
    render_scanning_indicator,
    render_sidebar,
    render_uploaded_preview,
)
from app.components.results import render_inspection_results  # noqa: E402
from app.components.validation import (  # noqa: E402
    format_file_size,
    validate_pcb_suitability,
    validate_uploaded_bytes,
)
from circuitsentry.inference import (  # noqa: E402
    BundleIntegrityError,
    InvalidInputError,
    PCBValidationResult,
    UnsupportedCategoryError,
    ValidationStatus,
)


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "cs_active_section": NAV_OVERVIEW,
        "cs_selected_category": "pcb1",
        "cs_result": None,
        "cs_result_category": None,
        "cs_result_token": None,
        "cs_result_rgb": None,
        "cs_result_name": None,
        "cs_loaded_upload_token": None,
        "cs_uploader_nonce": 0,
        "cs_last_error": None,
        "cs_validation_result": None,
        "cs_validation_key": None,
        "cs_inspection_performed": False,
        "cs_ack_nonce": 0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_inspection_state(reset_uploader: bool = False, clear_validation: bool = False) -> None:
    st.session_state["cs_result"] = None
    st.session_state["cs_result_category"] = None
    st.session_state["cs_result_token"] = None
    st.session_state["cs_result_rgb"] = None
    st.session_state["cs_result_name"] = None
    st.session_state["cs_last_error"] = None
    st.session_state["cs_inspection_performed"] = False
    st.session_state["cs_ack_nonce"] = int(st.session_state.get("cs_ack_nonce", 0)) + 1
    if clear_validation:
        st.session_state["cs_validation_result"] = None
        st.session_state["cs_validation_key"] = None
    if reset_uploader:
        st.session_state["cs_loaded_upload_token"] = None
        st.session_state["cs_validation_result"] = None
        st.session_state["cs_validation_key"] = None
        st.session_state["cs_uploader_nonce"] = int(st.session_state.get("cs_uploader_nonce", 0)) + 1


def _render_inspect_header(selected_cat: str) -> None:
    """Render Inspect PCB Workspace header with right-aligned animated PCB scanner reticle."""
    cat_display = CATEGORY_DISPLAY_MAP.get(selected_cat, selected_cat.upper())
    formats_text = ", ".join(ext.upper() for ext in SUPPORTED_UPLOAD_EXTENSIONS)
    st.markdown(
        '<div class="inspect-header">'
        '<svg class="inspect-header-svg" viewBox="0 0 360 150" preserveAspectRatio="xMaxYMid slice" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        "<defs>"
        '<linearGradient id="inspectReticleGlow" x1="0%" y1="0%" x2="100%" y2="0%">'
        '<stop offset="0%" stop-color="#5BAFF9" stop-opacity="0"/>'
        '<stop offset="50%" stop-color="#1579E6" stop-opacity="0.95"/>'
        '<stop offset="100%" stop-color="#5BAFF9" stop-opacity="0"/>'
        "</linearGradient>"
        "</defs>"
        '<path class="circuit-base" d="M 10 38 H 125 L 155 68 H 255 L 285 38 H 360"/>'
        '<path class="circuit-base" d="M 0 112 H 140 L 175 82 H 275 L 305 112 H 360"/>'
        '<path class="circuit-pulse" d="M 10 38 H 125 L 155 68 H 255 L 285 38 H 360"/>'
        '<circle cx="240" cy="75" r="42" fill="none" stroke="#B9DEFF" stroke-width="1.3" stroke-dasharray="6 4"/>'
        '<circle cx="240" cy="75" r="24" fill="none" stroke="#5BAFF9" stroke-width="1.4"/>'
        '<path d="M214 55 V47 H222 M258 47 H266 V55 M214 95 V103 H222 M258 103 H266 V95" '
        'fill="none" stroke="#1579E6" stroke-width="1.8" stroke-linecap="round"/>'
        '<line x1="202" y1="75" x2="278" y2="75" stroke="url(#inspectReticleGlow)" stroke-width="1.8"/>'
        '<circle class="circuit-node-glow" cx="240" cy="75" r="4"/>'
        '<circle class="circuit-node" cx="240" cy="75" r="3.5"/>'
        "</svg>"
        '<div class="inspect-header-content">'
        '<h1 class="cs-page-header-title">Inspect PCB Workspace</h1>'
        '<p class="cs-page-header-sub">'
        f"<strong>Active Category:</strong> {html.escape(cat_display)} &nbsp;|&nbsp; "
        f"<strong>Supported Formats:</strong> {html.escape(formats_text)} &nbsp;|&nbsp; "
        f"<strong>Max Upload:</strong> {MAX_UPLOAD_MB} MB"
        "</p>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_workflow_stepper(
    selected_cat: str,
    validated_upload: Any | None,
    validation_result: PCBValidationResult | None,
    can_run_inference: bool,
    has_active_result: bool,
    model_label: str,
    device_label: str,
) -> str:
    """Build dynamic 3-step visual workflow stepper HTML."""
    cat_display = CATEGORY_DISPLAY_MAP.get(selected_cat, selected_cat.upper())
    formats_text = ", ".join(ext.upper() for ext in SUPPORTED_UPLOAD_EXTENSIONS[:5])

    if validated_upload is None:
        step2_cls = "step-item active"
        step2_badge = "2"
        step2_sub = formats_text
        step3_cls = "step-item"
        step3_badge = "3"
    elif validation_result is not None and validation_result.is_blocked:
        step2_cls = "step-item blocked"
        step2_badge = "!"
        step2_sub = f"Blocked ({validation_result.status.value})"
        step3_cls = "step-item"
        step3_badge = "3"
    elif validation_result is not None and validation_result.requires_acknowledgement and not can_run_inference:
        step2_cls = "step-item active"
        step2_badge = "!"
        step2_sub = "Quality warning — confirm to proceed"
        step3_cls = "step-item"
        step3_badge = "3"
    else:
        step2_cls = "step-item completed"
        step2_badge = "&#10003;"
        step2_sub = html.escape(validated_upload.display_name)
        step3_cls = "step-item completed" if has_active_result else "step-item active"
        step3_badge = "&#10003;" if has_active_result else "3"

    return (
        '<div class="stepper-bar">'
        '<div class="step-item done">'
        '<div class="step-badge">&#10003;</div>'
        "<div>"
        '<div class="step-title">1. Category Locked</div>'
        f'<div class="step-sub">{html.escape(cat_display)}</div>'
        "</div>"
        "</div>"
        f'<div class="{step2_cls}">'
        f'<div class="step-badge">{step2_badge}</div>'
        "<div>"
        '<div class="step-title">2. Upload &amp; Validate Board</div>'
        f'<div class="step-sub">{step2_sub}</div>'
        "</div>"
        "</div>"
        f'<div class="{step3_cls}">'
        f'<div class="step-badge">{step3_badge}</div>'
        "<div>"
        '<div class="step-title">3. Run Defect Scan</div>'
        f'<div class="step-sub">{html.escape(model_label)} · {html.escape(device_label)}</div>'
        "</div>"
        "</div>"
        "</div>"
    )


def _render_empty_scanner_card(selected_cat: str) -> None:
    """Render light Glacier Blue animated empty-state PCB scanner card when no image is loaded."""
    cat_code = selected_cat.upper()
    st.markdown(
        '<div class="scanner-empty-card">'
        '<svg width="168" height="110" viewBox="0 0 168 110" fill="none" xmlns="http://www.w3.org/2000/svg" '
        'style="min-width:168px;" aria-hidden="true">'
        "<defs>"
        '<linearGradient id="scanGlow" x1="0" y1="0" x2="0" y2="1">'
        '<stop offset="0%" stop-color="#1579E6" stop-opacity="0"/>'
        '<stop offset="100%" stop-color="#1579E6" stop-opacity="0.28"/>'
        "</linearGradient>"
        "</defs>"
        '<rect x="4" y="4" width="160" height="102" rx="10" fill="#F5FAFF" stroke="#B9DEFF" stroke-width="1.5"/>'
        '<path d="M12 22V14C12 12.9 12.9 12 14 12H22" stroke="#0A1F44" stroke-width="2" stroke-linecap="round"/>'
        '<path d="M146 12H154C155.1 12 156 12.9 156 14V22" stroke="#0A1F44" stroke-width="2" stroke-linecap="round"/>'
        '<path d="M12 88V96C12 97.1 12.9 98 14 98H22" stroke="#0A1F44" stroke-width="2" stroke-linecap="round"/>'
        '<path d="M146 98H154C155.1 98 156 97.1 156 96V88" stroke="#0A1F44" stroke-width="2" stroke-linecap="round"/>'
        '<rect x="34" y="28" width="100" height="54" rx="6" fill="#EAF6FF" stroke="#5BAFF9" stroke-width="1.5"/>'
        '<rect x="64" y="42" width="26" height="26" rx="4" fill="#DCEEFF" stroke="#1579E6" stroke-width="1.5"/>'
        '<path d="M34 48H64M34 62H64M90 50H134M90 60H134M77 28V42M77 68V82" stroke="#5BAFF9" stroke-width="1.3"/>'
        '<circle cx="114" cy="40" r="3" fill="#1579E6" opacity="0.65"/>'
        '<circle cx="114" cy="70" r="3" fill="#1579E6" opacity="0.65"/>'
        '<g class="scanner-laser">'
        '<rect x="14" y="0" width="140" height="14" fill="url(#scanGlow)"/>'
        '<line x1="14" y1="14" x2="154" y2="14" stroke="#1579E6" stroke-width="2" stroke-linecap="round"/>'
        "</g>"
        "</svg>"
        "<div>"
        '<div class="awaiting-pill"><span class="pulse-dot-blue"></span> Awaiting Board Image</div>'
        '<div style="font-size:1.1rem; font-weight:700; color:#0A1F44; margin-bottom:0.35rem;">'
        f"Ready for {html.escape(cat_code)} Visual Inspection"
        "</div>"
        '<div style="font-size:0.86rem; color:#0D3E7C; line-height:1.5; max-width:540px;">'
        "Drop a high-resolution board photograph into the upload zone above. Input suitability validation runs "
        "automatically on CPU before <b>Inspect PCB</b> is enabled for PatchCore 1% defect localization."
        "</div>"
        "</div>"
        "</div>",
        unsafe_allow_html=True,
    )


def _render_validation_status_banner(v_res: PCBValidationResult) -> None:
    """Render distinct semantic validation card (never reusing REVIEW amber for invalid uploads)."""
    status_style_map = {
        ValidationStatus.ACCEPTED: ("cs-val-accepted", "[INPUT VERIFIED] Supported PCB Photograph"),
        ValidationStatus.UNSUPPORTED_CONTENT: ("cs-val-unsupported", "[UNSUPPORTED IMAGE] Input Validation Rejected"),
        ValidationStatus.CATEGORY_MISMATCH: ("cs-val-mismatch", "[CATEGORY MISMATCH] Inspection Blocked"),
        ValidationStatus.UNCERTAIN: ("cs-val-uncertain", "[UNCERTAIN INPUT] Inspection Blocked"),
        ValidationStatus.QUALITY_WARNING: ("cs-val-quality", "[QUALITY WARNING] Operator Acknowledgement Required"),
    }
    css_cls, title_text = status_style_map[v_res.status]
    safe_msg = html.escape(v_res.user_message)
    st.markdown(
        f'<div class="{css_cls}" role="status" aria-live="polite">'
        f'<p class="cs-decision-title">{html.escape(title_text)}</p>'
        f'<p class="cs-decision-sub">{safe_msg}</p>'
        "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Input Suitability Validation Evidence", expanded=False):
        ev = v_res.evidence
        scores_str = (
            ", ".join(f"{k.upper()}: {v:.3f}" for k, v in v_res.category_scores.items())
            if v_res.category_scores
            else "Semantic backbone cue inactive (structural fallback)"
        )
        st.markdown(
            f"- **Validation Status:** `{v_res.status.value}`\n"
            f"- **Inspection Performed (`PatchCore`):** `{v_res.inspection_performed}`\n"
            f"- **Selected Category:** `{v_res.selected_category}`"
            + (f" | **Closest Match:** `{v_res.predicted_category}`" if v_res.predicted_category else "")
            + "\n"
            f"- **Validation Latency / Device:** `{v_res.validation_latency_ms:.2f} ms` (`CPU-only`, `gpu_used={v_res.gpu_used}`)\n"
            f"- **Explanation:** {html.escape(v_res.explanation)}\n"
            f"- **UI/Document Score:** `{ev.get('ui_document_score', 0.0):.3f}` "
            f"(axis={ev.get('axis_aligned_edge_ratio', 0.0):.3f}, flat={ev.get('near_flat_gradient_ratio', 0.0):.3f}, "
            f"exact_flat={ev.get('exact_flat_ratio', 0.0):.3f}, long_line={ev.get('long_line_score', 0.0):.3f})\n"
            f"- **Board Occupancy & Texture:** center_edges=`{ev.get('center_edge_density', 0.0):.3f}`, "
            f"active_blocks=`{ev.get('center_active_blocks', 0)}/16`, "
            f"laplacian_var=`{ev.get('laplacian_var', 0.0):.1f}`, mean_luma=`{ev.get('mean_luma', 0.0):.1f}`\n"
            f"- **Category Prototypes:** `{scores_str}`"
        )


def _render_inspect_workspace(
    engine: Any,
    validator: Any,
    manifest: dict[str, Any],
    selected_cat: str,
    device_label: str,
) -> None:
    """Render primary Inspect PCB workflow with PCB suitability gate before PatchCore."""
    if (
        st.session_state["cs_result"] is not None
        and st.session_state["cs_result_category"] != selected_cat
    ):
        _clear_inspection_state(reset_uploader=False, clear_validation=True)

    _render_inspect_header(selected_cat)
    stepper_slot = st.empty()

    uploader_key = f"cs_file_uploader_{st.session_state['cs_uploader_nonce']}"
    uploaded = st.file_uploader(
        "Upload a PCB image for inspection",
        type=list(SUPPORTED_UPLOAD_EXTENSIONS),
        accept_multiple_files=False,
        key=uploader_key,
        help="Uploading runs technical and PCB suitability validation only. Click 'Inspect PCB' to run PatchCore.",
    )

    local_path_key = f"cs_local_path_{st.session_state['cs_uploader_nonce']}"
    with st.expander("Or load directly from a local file path", expanded=False):
        local_path = st.text_input(
            "Image file path",
            placeholder=r"e.g. D:\PCB_Samples\pcb1_test.png",
            label_visibility="collapsed",
            key=local_path_key,
        )

    validated_upload = None
    validation_result: PCBValidationResult | None = None
    upload_error: str | None = None

    raw_bytes: bytes | None = None
    raw_name: str = ""
    if uploaded is not None:
        raw_bytes = uploaded.getvalue()
        raw_name = uploaded.name
    elif local_path and local_path.strip():
        candidate = Path(local_path.strip().strip('"').strip("'"))
        norm_str = str(candidate).lower().replace("\\", "/")
        if "final_test" in norm_str or "excluded_near_duplicate" in norm_str:
            upload_error = "Access to reserved final_test or excluded split paths is blocked."
        elif candidate.is_file():
            raw_bytes = candidate.read_bytes()
            raw_name = candidate.name
            st.success(f"Loaded from path: `{candidate}`")
        else:
            upload_error = "File not found. Check the path and try again."

    if raw_bytes is None:
        if (
            st.session_state["cs_result"] is not None
            or st.session_state["cs_loaded_upload_token"] is not None
            or st.session_state["cs_validation_result"] is not None
        ):
            _clear_inspection_state(reset_uploader=False, clear_validation=True)
            st.session_state["cs_loaded_upload_token"] = None
    else:
        try:
            validated_upload = validate_uploaded_bytes(raw_bytes, raw_name)
            val_key = (validated_upload.content_hash, selected_cat)
            if st.session_state.get("cs_loaded_upload_token") != validated_upload.content_hash:
                _clear_inspection_state(reset_uploader=False, clear_validation=True)
                st.session_state["cs_loaded_upload_token"] = validated_upload.content_hash

            if (
                st.session_state.get("cs_validation_key") == val_key
                and st.session_state.get("cs_validation_result") is not None
            ):
                validation_result = st.session_state["cs_validation_result"]
            else:
                _clear_inspection_state(reset_uploader=False, clear_validation=False)
                validation_result = validate_pcb_suitability(
                    validator=validator,
                    validated_upload=validated_upload,
                    category=selected_cat,
                )
                st.session_state["cs_validation_result"] = validation_result
                st.session_state["cs_validation_key"] = val_key
        except InvalidInputError as exc:
            upload_error = f"Upload validation failed: {exc}"
            _clear_inspection_state(reset_uploader=False, clear_validation=True)
            st.session_state["cs_loaded_upload_token"] = None

    ack_widget_key = f"cs_ack_quality_warning_{st.session_state.get('cs_ack_nonce', 0)}"
    ack = bool(st.session_state.get(ack_widget_key, False))
    can_run = validation_result.can_run_inference(warning_acknowledged=ack) if validation_result is not None else False

    has_active_result = (
        validated_upload is not None
        and can_run
        and bool(st.session_state.get("cs_inspection_performed", False))
        and st.session_state.get("cs_result") is not None
        and st.session_state.get("cs_result_category") == selected_cat
        and st.session_state.get("cs_result_token") == validated_upload.content_hash
    )

    device_short = device_label.split("(")[0].strip() if device_label else "Device"
    stepper_slot.markdown(
        _render_workflow_stepper(
            selected_cat=selected_cat,
            validated_upload=validated_upload,
            validation_result=validation_result,
            can_run_inference=can_run,
            has_active_result=has_active_result,
            model_label="PatchCore 1%",
            device_label=f"{device_short} Ready",
        ),
        unsafe_allow_html=True,
    )

    if upload_error is not None:
        st.error(upload_error)
        return

    if validated_upload is None or validation_result is None:
        _render_empty_scanner_card(selected_cat)
        return

    prev_col, info_col = st.columns([1.4, 1.0], gap="medium", vertical_alignment="top")
    with prev_col:
        preview_slot = st.empty()
        with preview_slot.container():
            render_uploaded_preview(
                rgb_preview=validated_upload.rgb_preview,
                display_name=validated_upload.display_name,
                width=validated_upload.width,
                height=validated_upload.height,
            )
    with info_col:
        with st.container(border=True, key="cs_upload_summary_box"):
            st.markdown("#### Uploaded Image Summary")
            st.markdown(
                f"- **Display Name:** `{validated_upload.display_name}`\n"
                f"- **Selected Category:** `{selected_cat}`\n"
                f"- **File Size:** `{format_file_size(validated_upload.size_bytes)}`\n"
                f"- **Dimensions:** `{validated_upload.width} x {validated_upload.height}` px\n"
                f"- **Detected Format / Mode:** `{validated_upload.format_name}` / `{validated_upload.color_mode}`\n"
                f"- **Input Suitability Gate:** `{validation_result.status.value}`"
            )

        _render_validation_status_banner(validation_result)

        if validation_result.requires_acknowledgement:
            ack = st.checkbox(
                "I acknowledge the image quality warning and wish to inspect the unmodified image.",
                key=ack_widget_key,
            )
            can_run = validation_result.can_run_inference(warning_acknowledged=ack)

        btn_col1, btn_col2 = st.columns(2, gap="small")
        with btn_col1:
            run_clicked = st.button(
                "Inspect PCB",
                key="cs_btn_inspect",
                type="primary",
                width="stretch",
                disabled=not can_run,
            )
        with btn_col2:
            clear_clicked = st.button("Clear Inspection", key="cs_btn_clear", type="secondary", width="stretch")

        if clear_clicked:
            _clear_inspection_state(reset_uploader=True, clear_validation=True)
            st.rerun()

        if run_clicked and can_run:
            st.session_state["cs_last_error"] = None
            with preview_slot.container():
                render_scanning_indicator(validated_upload.rgb_preview, selected_cat)
            with st.spinner("Running PatchCore inference..."):
                try:
                    # ROI remains strictly disabled (roi_config=None) to preserve Phase 3 benchmark pipeline
                    result = engine.inspect(validated_upload.raw_bytes, category=selected_cat, roi_config=None)
                    st.session_state["cs_result"] = result
                    st.session_state["cs_result_category"] = selected_cat
                    st.session_state["cs_result_token"] = validated_upload.content_hash
                    st.session_state["cs_result_rgb"] = validated_upload.rgb_preview
                    st.session_state["cs_result_name"] = validated_upload.display_name
                    st.session_state["cs_inspection_performed"] = True
                except (InvalidInputError, UnsupportedCategoryError, BundleIntegrityError, RuntimeError) as exc:
                    st.session_state["cs_last_error"] = f"Inspection failed: {exc}"
                    st.session_state["cs_result"] = None
                    st.session_state["cs_inspection_performed"] = False
            st.rerun()

    if st.session_state.get("cs_last_error"):
        st.error(st.session_state["cs_last_error"])

    active_result = st.session_state.get("cs_result")
    if (
        has_active_result
        and active_result is not None
    ):
        st.divider()
        render_inspection_results(
            result=active_result,
            original_rgb=st.session_state["cs_result_rgb"],
            display_name=st.session_state["cs_result_name"],
            device_label=device_label,
            manifest=manifest,
        )


def main() -> None:
    st.set_page_config(
        page_title="CircuitSentry AI — Industrial Intelligence",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="auto",
    )
    st.markdown(INDUSTRIAL_CSS, unsafe_allow_html=True)
    _init_session_state()

    bundle_dir = resolve_bundle_dir()
    load_status = load_engine_safely(bundle_dir)
    validator = load_input_validator_safely(bundle_dir)
    engine_ready = (
        load_status.error_message is None
        and load_status.engine is not None
        and load_status.manifest is not None
    )

    active_section = get_active_section()
    loaded_cats = load_status.engine.loaded_categories if load_status.engine is not None else ()
    selected_cat = render_sidebar(
        load_status.manifest,
        load_status.device_label,
        loaded_cats,
        active_section=active_section,
    )

    active_section = render_shell_header(
        manifest=load_status.manifest,
        device_label=load_status.device_label,
        engine_ready=engine_ready,
        active_section=active_section,
    )

    if not engine_ready:
        st.error(
            f"{load_status.error_message or 'Unable to initialize inference engine.'}\n\n"
            "Verify that the offline `circuitsentry_v1` release bundle and SHA-256 checksums are intact "
            "using `python scripts/package_circuitsentry_v1.py --verify-only`."
        )
        if active_section == NAV_OVERVIEW:
            render_overview_section(None, load_status.device_label, False, ())
        elif active_section == NAV_MODEL_INTEL:
            render_model_intelligence_section(None)
        render_app_footer(load_status.manifest, active_section)
        return

    assert load_status.engine is not None and load_status.manifest is not None

    if active_section == NAV_OVERVIEW:
        render_overview_section(
            manifest=load_status.manifest,
            device_label=load_status.device_label,
            engine_ready=True,
            loaded_categories=loaded_cats,
        )
    elif active_section == NAV_INSPECT:
        _render_inspect_workspace(
            engine=load_status.engine,
            validator=validator,
            manifest=load_status.manifest,
            selected_cat=selected_cat,
            device_label=load_status.device_label,
        )
    elif active_section == NAV_MODEL_INTEL:
        render_model_intelligence_section(load_status.manifest)

    render_app_footer(load_status.manifest, active_section)


if __name__ == "__main__":
    os.environ.setdefault("STREAMLIT_SERVER_ADDRESS", "localhost")
    main()
