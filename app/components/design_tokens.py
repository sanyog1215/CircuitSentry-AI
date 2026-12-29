"""Centralized Glacier Blue light-canvas / dark-sidebar design tokens and Phase 3 benchmark constants."""

from __future__ import annotations

PALETTE: dict[str, str] = {
    "midnight_blue": "#0A1F44",
    "deep_ocean": "#0D3E7C",
    "electric_blue": "#1579E6",
    "glacier_blue": "#5BAFF9",
    "ice_blue": "#B9DEFF",
    "arctic_white": "#EAF6FF",
    # Semantic aliases for existing components
    "navy": "#0A1F44",
    "dark_blue": "#0D3E7C",
    "cobalt": "#1579E6",
    "sky": "#5BAFF9",
    "border_blue": "#B9DEFF",
    "bg_ice": "#EAF6FF",
    "sidebar_bg": "#0A1F44",
    "sidebar_card": "#0D3E7C",
    "white": "#FFFFFF",
    "text_muted": "#4A6583",
    "neutral_btn": "#E4EFFA",
    "green": "#22C55E",
}

COLORS: dict[str, str] = {
    "bg_primary": PALETTE["arctic_white"],
    "bg_canvas": PALETTE["arctic_white"],
    "bg_secondary": PALETTE["sidebar_bg"],
    "surface_card": "#FFFFFF",
    "surface_elevated": "#F8FCFF",
    "surface_tint": "#F5FAFF",
    "accent_primary": PALETTE["electric_blue"],
    "accent_secondary": PALETTE["glacier_blue"],
    "accent_cobalt": PALETTE["electric_blue"],
    "accent_sky": PALETTE["glacier_blue"],
    "text_primary": PALETTE["midnight_blue"],
    "text_secondary": PALETTE["deep_ocean"],
    "text_muted": PALETTE["text_muted"],
    "border_blue": PALETTE["ice_blue"],
    "border_subtle": "#DCEEFF",
    "success": "#16A34A",
    "warning": "#D97706",
    "error": "#DC2626",
    "uncertain": "#0284C7",
    "mismatch": "#E11D48",
}

GRADIENTS: dict[str, str] = {
    "canvas_light": "linear-gradient(180deg, #EAF6FF 0%, #EAF6FF 100%)",
    "hero_light": "linear-gradient(135deg, #F5FAFF 0%, #EAF6FF 100%)",
    "primary_action": "linear-gradient(135deg, #1579E6 0%, #5BAFF9 100%)",
    "primary_hover": "linear-gradient(135deg, #0F6AD0 0%, #3E9EF7 100%)",
}

SPACING: dict[str, str] = {
    "xs": "8px",
    "sm": "12px",
    "md": "16px",
    "lg": "24px",
    "xl": "32px",
    "xxl": "48px",
    "max_width": "100%",
}

TYPOGRAPHY: dict[str, str] = {
    "sans": "'Inter', -apple-system, BlinkMacSystemFont, sans-serif",
    "mono": "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, 'Liberation Mono', monospace",
}

BENCHMARK_HIGHLIGHTS: dict[str, str] = {
    "section_title": "Historical VisA PCB Benchmark — Phase 3",
    "model_label": "PatchCore 1% (Frozen ResNet18, 384 px)",
    "image_macro_auroc": "0.96706",
    "pixel_macro_auroc": "0.98997",
    "aupro_030": "0.91875",
    "final_eval_population": "641 images",
    "protocol_note": (
        "Historical measurements on the Phase 3 reserved VisA PCB1–PCB4 custom clean holdout "
        "(641 images: 321 normal, 320 anomalous). Reference benchmark only — not live runtime metrics or QC certification."
    ),
}
