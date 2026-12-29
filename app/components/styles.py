"""Glacier Blue light-canvas / dark-sidebar CSS design system across all CircuitSentry AI views."""

from __future__ import annotations

from app.components.design_tokens import COLORS, GRADIENTS, PALETTE, TYPOGRAPHY


def build_design_system_css() -> str:
    """Return Glacier Blue CSS with #0A1F44 dark sidebar, #EAF6FF light canvas, white cards, and gradient primary actions."""
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {{
    --midnight: {PALETTE['midnight_blue']};
    --deep-ocean: {PALETTE['deep_ocean']};
    --electric-blue: {PALETTE['electric_blue']};
    --glacier-blue: {PALETTE['glacier_blue']};
    --ice-blue: {PALETTE['ice_blue']};
    --arctic-white: {PALETTE['arctic_white']};
    --white: #FFFFFF;
    --sidebar-bg: {PALETTE['sidebar_bg']};
    --text-primary: {COLORS['text_primary']};
    --text-secondary: {COLORS['text_secondary']};
    --text-muted: {COLORS['text_muted']};
    --neutral-btn: {PALETTE['neutral_btn']};
    --green: {COLORS['success']};
    --cs-font-sans: {TYPOGRAPHY['sans']};
    --cs-font-mono: {TYPOGRAPHY['mono']};
}}

html, body, [class*="css"] {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--midnight);
}}

/* Hide default Streamlit chrome while keeping sidebar expand button accessible when collapsed */
#MainMenu,
footer,
[data-testid="stAppDeployButton"],
[data-testid="stToolbarActions"],
[data-testid="stMainMenu"],
[data-testid="stStatusWidget"] {{
    display: none !important;
}}

header[data-testid="stHeader"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    pointer-events: none !important;
}}

[data-testid="stExpandSidebarButton"] {{
    position: fixed !important;
    top: 1.05rem !important;
    left: 0.65rem !important;
    z-index: 1000 !important;
    pointer-events: auto !important;
    visibility: visible !important;
    width: 34px !important;
    height: 34px !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    background: #0A1F44 !important;
    color: #FFFFFF !important;
    border: 1px solid #5BAFF9 !important;
    border-radius: 8px !important;
    box-shadow: 0 4px 12px rgba(10, 31, 68, 0.22) !important;
}}

[data-testid="stExpandSidebarButton"]:hover {{
    background: #0D3E7C !important;
    border-color: #B9DEFF !important;
}}

[data-testid="stExpandSidebarButton"] *,
[data-testid="stExpandSidebarButton"] span,
[data-testid="stExpandSidebarButton"] svg {{
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}}

/* ── GLACIER BLUE LIGHT MAIN CANVAS ───────────────────────────────────────── */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main {{
    background: #EAF6FF !important;
    background-color: #EAF6FF !important;
    color: #0A1F44 !important;
}}

.block-container {{
    padding: 0 2.5rem 2.5rem 3.25rem !important;
    max-width: 100% !important;
}}

.stMarkdown, .stMarkdown p, .stMarkdown li, .stCaption, [data-testid="stCaptionContainer"] {{
    color: #0D3E7C;
}}

.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown strong {{
    color: #0A1F44;
}}

.stMarkdown code {{
    background: #EAF6FF !important;
    color: #0D3E7C !important;
    border: 1px solid #B9DEFF;
    border-radius: 5px;
    padding: 1px 6px;
    font-family: var(--cs-font-mono);
}}

.stMarkdown table {{
    width: 100%;
    border-collapse: collapse;
    background: #FFFFFF !important;
    border: 1px solid #B9DEFF;
    border-radius: 10px;
    overflow: hidden;
}}

.stMarkdown th {{
    background: #EAF6FF !important;
    color: #0A1F44 !important;
    border-bottom: 1px solid #B9DEFF !important;
    padding: 0.65rem 0.85rem !important;
}}

.stMarkdown td {{
    color: #0D3E7C !important;
    border-top: 1px solid #DCEEFF !important;
    padding: 0.55rem 0.85rem !important;
}}

hr {{
    border-color: #B9DEFF !important;
}}

/* ── REFINED DARK SIDEBAR (#0A1F44) WITH SUBTLE CIRCUIT WATERMARK ────────── */
section[data-testid="stSidebar"] {{
    background-color: #0A1F44 !important;
    background-image: url("data:image/svg+xml,%3Csvg width='280' height='260' viewBox='0 0 280 260' fill='none' xmlns='http://www.w3.org/2000/svg'%3E%3Cpath d='M0 190H70L100 160H180L210 190H280' stroke='%235BAFF9' stroke-opacity='0.09' stroke-width='1.5'/%3E%3Cpath d='M20 260V220L55 185H135L170 220V260' stroke='%235BAFF9' stroke-opacity='0.07' stroke-width='1.5'/%3E%3Ccircle cx='100' cy='160' r='3.5' fill='%235BAFF9' fill-opacity='0.14'/%3E%3Ccircle cx='180' cy='160' r='3.5' fill='%235BAFF9' fill-opacity='0.14'/%3E%3Ccircle cx='135' cy='185' r='3' fill='%235BAFF9' fill-opacity='0.12'/%3E%3C/svg%3E") !important;
    background-repeat: no-repeat !important;
    background-position: bottom center !important;
    border-right: 1px solid rgba(91, 175, 249, 0.22) !important;
    width: 280px !important;
    min-width: 280px !important;
}}

section[data-testid="stSidebar"] > div {{
    background-color: transparent !important;
    padding: 1.25rem 1rem 1.25rem 1rem;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
}}

.sidebar-section-label {{
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: rgba(185, 222, 255, 0.65) !important;
    margin: 0.9rem 0 0.45rem 6px;
}}

/* ── BUTTON-STYLE SIDEBAR NAVIGATION ──────────────────────────────────────── */
.sidebar-nav {{
    display: flex;
    flex-direction: column;
    gap: 6px;
    margin-bottom: 1.1rem;
}}

.sidebar-nav-btn {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 9px 14px;
    border-radius: 10px;
    font-size: 0.86rem;
    font-weight: 600;
    color: #B9DEFF !important;
    text-decoration: none !important;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
    transition: all 0.2s ease;
}}

.sidebar-nav-btn:hover {{
    background: rgba(13, 62, 124, 0.6);
    color: #FFFFFF !important;
    border-color: rgba(91, 175, 249, 0.2);
}}

.sidebar-nav-btn.active {{
    background: #0D3E7C;
    color: #FFFFFF !important;
    border-color: rgba(91, 175, 249, 0.28);
    border-left: 3px solid #5BAFF9;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.18);
}}

.sidebar-nav-btn:focus-visible {{
    outline: 2px solid #5BAFF9;
    outline-offset: 2px;
}}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {{
    color: #EAF6FF;
}}

section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
    background-color: #0D3E7C !important;
    border: 1px solid rgba(91, 175, 249, 0.35) !important;
    border-radius: 10px !important;
    color: #FFFFFF !important;
}}

section[data-testid="stSidebar"] [data-baseweb="select"] > div:hover {{
    border-color: #5BAFF9 !important;
}}

section[data-testid="stSidebar"] [data-baseweb="select"] span,
section[data-testid="stSidebar"] [data-baseweb="select"] svg {{
    color: #FFFFFF !important;
    fill: #B9DEFF !important;
}}

div[data-baseweb="popover"],
ul[role="listbox"] {{
    background-color: #0A1F44 !important;
    border: 1px solid rgba(91, 175, 249, 0.35) !important;
    color: #EAF6FF !important;
}}
li[role="option"] {{
    background-color: #0A1F44 !important;
    color: #EAF6FF !important;
}}
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {{
    background-color: #0D3E7C !important;
    color: #5BAFF9 !important;
}}

.sidebar-title {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 1.15rem;
    font-weight: 700;
    color: #FFFFFF !important;
    margin-bottom: 1.25rem;
    padding-left: 4px;
}}

.sidebar-title svg {{
    stroke: #5BAFF9 !important;
}}

.telemetry-card {{
    background: #0D3E7C !important;
    border: 1px solid rgba(91, 175, 249, 0.22) !important;
    border-radius: 12px;
    padding: 11px 13px;
    margin-bottom: 10px;
    display: flex;
    align-items: flex-start;
    gap: 11px;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.16) !important;
    transition: all 0.2s ease;
    cursor: default;
}}

.telemetry-card:hover {{
    border-color: rgba(91, 175, 249, 0.6) !important;
    transform: translateX(3px);
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.24) !important;
}}

.telemetry-body {{
    flex: 1;
    min-width: 0;
}}

.telemetry-head {{
    display: flex;
    align-items: center;
    gap: 6px;
    margin-bottom: 3px;
}}

/* Live pulsing green dot */
.status-dot-live {{
    width: 10px;
    height: 10px;
    min-width: 10px;
    border-radius: 50%;
    background: #22C55E;
    display: inline-block;
    animation: ledPulse 2s ease-in-out infinite;
}}

.status-dot-inline {{
    width: 7px;
    height: 7px;
    min-width: 7px;
    border-radius: 50%;
    background: #22C55E;
    display: inline-block;
    margin-right: 6px;
    vertical-align: middle;
    animation: ledPulse 2s ease-in-out infinite;
}}

@keyframes ledPulse {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.65); }}
    50% {{ box-shadow: 0 0 0 6px rgba(34, 197, 94, 0); }}
}}

/* Subtle 3-bar GPU activity indicator */
.gpu-bars {{
    display: inline-flex;
    align-items: flex-end;
    gap: 2px;
    height: 11px;
    margin-left: auto;
    padding-top: 2px;
}}

.gpu-bars span {{
    width: 3px;
    border-radius: 2px;
    background: #5BAFF9;
    transform-origin: bottom;
    animation: barBounce 1.2s ease-in-out infinite;
}}

.gpu-bars span:nth-child(1) {{ height: 5px; animation-delay: 0s; }}
.gpu-bars span:nth-child(2) {{ height: 10px; animation-delay: 0.2s; }}
.gpu-bars span:nth-child(3) {{ height: 7px; animation-delay: 0.4s; }}

@keyframes barBounce {{
    0%, 100% {{ transform: scaleY(0.5); opacity: 0.6; }}
    50% {{ transform: scaleY(1); opacity: 1; }}
}}

.telemetry-icon-box {{
    width: 34px;
    height: 34px;
    min-width: 34px;
    border-radius: 8px;
    background: rgba(10, 31, 68, 0.65) !important;
    border: 1px solid rgba(91, 175, 249, 0.22);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #5BAFF9 !important;
}}

.telemetry-icon-box.online {{
    background: rgba(34, 197, 94, 0.18) !important;
    border-color: rgba(34, 197, 94, 0.35);
}}

.telemetry-icon-box.offline {{
    background: rgba(239, 68, 68, 0.18) !important;
    border-color: rgba(239, 68, 68, 0.38);
}}

.status-dot-lg {{
    width: 12px;
    height: 12px;
    border-radius: 50%;
    background: #22C55E;
    box-shadow: 0 0 0 4px rgba(34, 197, 94, 0.2);
}}

.status-dot-lg.offline {{
    background: #EF4444;
    box-shadow: 0 0 0 4px rgba(239, 68, 68, 0.2);
}}

.telemetry-label {{
    font-size: 0.78rem;
    font-weight: 700;
    color: #FFFFFF !important;
    line-height: 1.2;
}}

.telemetry-value {{
    font-size: 0.76rem;
    color: #B9DEFF !important;
    line-height: 1.35;
    overflow-wrap: anywhere;
}}

.sidebar-tip {{
    margin-top: auto;
    background: rgba(13, 62, 124, 0.6) !important;
    border: 1px solid rgba(91, 175, 249, 0.28) !important;
    border-radius: 10px;
    padding: 12px;
    font-size: 0.75rem;
    color: #EAF6FF !important;
    line-height: 1.45;
    display: flex;
    gap: 8px;
    align-items: flex-start;
}}

.sidebar-tip b {{
    color: #5BAFF9 !important;
}}

/* ── TOP NAVBAR ───────────────────────────────────────────────────────────── */
.top-nav {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1rem 0;
    margin-bottom: 1.75rem;
    border-bottom: 1px solid #B9DEFF;
    gap: 1rem;
    flex-wrap: wrap;
}}

.brand-group {{
    display: flex;
    align-items: center;
    gap: 12px;
}}

.brand-name {{
    font-size: 1.05rem;
    font-weight: 800;
    letter-spacing: 0.02em;
    color: #0A1F44;
    line-height: 1.1;
}}

.brand-sub {{
    font-size: 0.78rem;
    color: #4A6583;
}}

.nav-tabs {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}}

.nav-tab {{
    padding: 8px 18px;
    border-radius: 8px;
    font-size: 0.88rem;
    font-weight: 600;
    color: #0A1F44 !important;
    text-decoration: none !important;
    transition: all 0.2s ease;
    cursor: pointer;
    display: inline-block;
}}

.nav-tab.active {{
    background: #0A1F44;
    color: #FFFFFF !important;
}}

.nav-tab:not(.active):hover {{
    background: rgba(185, 222, 255, 0.5);
}}

.nav-tab:focus-visible,
.btn-primary:focus-visible,
.btn-secondary:focus-visible {{
    outline: 2px solid #1579E6;
    outline-offset: 2px;
}}

.nav-right {{
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
}}

.status-pill-nav {{
    background: #E0F2FE;
    border: 1px solid #B9DEFF;
    color: #0A1F44;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 6px 14px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    gap: 8px;
}}

.status-dot-sm {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #22C55E;
    flex-shrink: 0;
}}

.status-dot-sm.offline {{
    background: #EF4444;
}}

.model-chip {{
    background: #FFFFFF;
    border: 1px solid #B9DEFF;
    color: #0A1F44;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 6px 12px;
    border-radius: 999px;
}}

/* ── LIVE ANIMATED CIRCUIT HERO CARD (WHITE SURFACE) ──────────────────────── */
.hero-card {{
    position: relative;
    background: {GRADIENTS['hero_light']};
    border: 1px solid #B9DEFF;
    border-radius: 16px;
    padding: 2.5rem 2.75rem;
    margin-bottom: 2rem;
    box-shadow: 0 10px 28px rgba(10, 31, 68, 0.06);
    overflow: hidden;
}}

.hero-content {{
    position: relative;
    z-index: 2;
    max-width: 640px;
}}

.hero-circuit-svg {{
    position: absolute;
    top: 0;
    right: 0;
    width: 52%;
    height: 100%;
    pointer-events: none;
    z-index: 1;
    -webkit-mask-image: linear-gradient(to right, transparent 0%, rgba(0,0,0,0.45) 22%, black 55%);
    mask-image: linear-gradient(to right, transparent 0%, rgba(0,0,0,0.45) 22%, black 55%);
}}

.circuit-base {{
    fill: none;
    stroke: #B9DEFF;
    stroke-width: 1.6;
    opacity: 0.85;
}}

.circuit-pulse {{
    fill: none;
    stroke: url(#pulseGrad);
    stroke-width: 2.6;
    stroke-linecap: round;
    stroke-dasharray: 95 750;
    stroke-dashoffset: 845;
    filter: drop-shadow(0 0 6px #1579E6) drop-shadow(0 0 10px #5BAFF9);
    animation: circuitFlow 4.2s linear infinite;
}}

.circuit-pulse.delay-1 {{
    animation-duration: 5s;
    animation-delay: 1.2s;
}}

.circuit-pulse.delay-2 {{
    animation-duration: 5.8s;
    animation-delay: 2.4s;
}}

.circuit-node {{
    fill: #FFFFFF;
    stroke: #1579E6;
    stroke-width: 1.7;
}}

.circuit-node-glow {{
    fill: #5BAFF9;
    opacity: 0.35;
    animation: nodePulse 2.6s ease-in-out infinite;
    transform-origin: center;
}}

.circuit-node-glow.delay-1 {{ animation-delay: 0.8s; }}
.circuit-node-glow.delay-2 {{ animation-delay: 1.6s; }}

@keyframes circuitFlow {{
    from {{ stroke-dashoffset: 845; }}
    to {{ stroke-dashoffset: -95; }}
}}

@keyframes nodePulse {{
    0%, 100% {{ opacity: 0.18; r: 4; }}
    50% {{ opacity: 0.85; r: 8; }}
}}

.hero-eyebrow {{
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #1579E6;
    text-transform: uppercase;
    margin: 0.75rem 0 0.6rem 0;
}}

.hero-title {{
    font-size: 2.35rem;
    font-weight: 800;
    color: #0A1F44;
    letter-spacing: -0.02em;
    margin: 0 0 0.75rem 0;
    line-height: 1.15;
}}

.hero-subtitle {{
    font-size: 0.98rem;
    color: #0D3E7C;
    max-width: 720px;
    line-height: 1.55;
    margin-bottom: 1.25rem;
}}

.hero-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 1.75rem;
}}

.hero-pill {{
    background: #FFFFFF;
    border: 1px solid #B9DEFF;
    border-radius: 999px;
    padding: 5px 14px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #0A1F44;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    box-shadow: 0 2px 6px rgba(10, 31, 68, 0.04);
}}

.hero-actions {{
    display: flex;
    gap: 14px;
    flex-wrap: wrap;
}}

/* ── BUTTON SYSTEM: PRIMARY GRADIENT + SWEEP, SECONDARY WHITE, NEUTRAL ──── */
.btn-primary {{
    position: relative;
    overflow: hidden;
    background: {GRADIENTS['primary_action']};
    color: #FFFFFF !important;
    border: 1.5px solid #1579E6;
    padding: 11px 24px;
    border-radius: 8px;
    font-size: 0.9rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
    text-decoration: none !important;
    box-shadow: 0 6px 18px rgba(21, 121, 230, 0.28);
    transition: transform 0.18s ease, box-shadow 0.2s ease, background 0.2s ease;
}}

.btn-primary::after {{
    content: "";
    position: absolute;
    top: 0;
    left: -120%;
    width: 65%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.35), transparent);
    transform: skewX(-20deg);
    transition: left 0.55s ease;
}}

.btn-primary:hover {{
    background: {GRADIENTS['primary_hover']};
    color: #FFFFFF !important;
    transform: translateY(-1px);
    box-shadow: 0 8px 22px rgba(21, 121, 230, 0.36);
}}

.btn-primary:hover::after {{
    left: 140%;
}}

.btn-secondary {{
    background: #FFFFFF;
    color: #0A1F44 !important;
    border: 1.5px solid #1579E6;
    padding: 11px 24px;
    border-radius: 8px;
    font-size: 0.9rem;
    font-weight: 600;
    display: inline-flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
    text-decoration: none !important;
    transition: background-color 0.2s ease, border-color 0.2s ease, transform 0.15s ease;
}}

.btn-secondary:hover {{
    background: #EAF6FF;
    color: #0A1F44 !important;
    border-color: #0D3E7C;
    transform: translateY(-1px);
}}

/* ── SYSTEM OVERVIEW & BENCHMARK GRIDS (WHITE CARDS) ──────────────────────── */
.section-heading {{
    font-size: 1.35rem;
    font-weight: 700;
    color: #0A1F44;
    margin: 0 0 1.1rem 0;
}}

.section-heading--spaced {{
    margin-top: 2rem;
    margin-bottom: 0.35rem;
}}

.section-caption {{
    font-size: 0.84rem;
    color: #0D3E7C;
    margin: 0 0 1rem 0;
    line-height: 1.45;
}}

.overview-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1.25rem;
}}

.metric-card {{
    background: #FFFFFF;
    border: 1px solid #B9DEFF;
    border-radius: 14px;
    padding: 1.4rem 1.4rem 1.3rem 1.4rem;
    box-shadow: 0 4px 14px rgba(10, 31, 68, 0.05);
    transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}}

.metric-card:hover {{
    transform: translateY(-2px);
    border-color: #5BAFF9;
    box-shadow: 0 8px 22px rgba(21, 121, 230, 0.12);
}}

.metric-icon {{
    color: #1579E6;
    margin-bottom: 1rem;
}}

.metric-label {{
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #0D3E7C;
    text-transform: uppercase;
    margin-bottom: 0.35rem;
}}

.metric-value {{
    font-size: 1.3rem;
    font-weight: 800;
    color: #0A1F44;
    font-variant-numeric: tabular-nums;
    margin-bottom: 0.45rem;
}}

.metric-desc {{
    font-size: 0.8rem;
    color: #0D3E7C;
    line-height: 1.4;
    overflow-wrap: anywhere;
}}

/* ── INSPECT HEADER WITH RIGHT-ALIGNED SCANNER VECTOR ─────────────────────── */
.inspect-header {{
    position: relative;
    background: {GRADIENTS['hero_light']};
    border: 1px solid #B9DEFF;
    border-radius: 16px;
    padding: 1.9rem 2.2rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 6px 20px rgba(10, 31, 68, 0.05);
    overflow: hidden;
}}

.inspect-header-content {{
    position: relative;
    z-index: 2;
    max-width: 68%;
}}

.inspect-header-svg {{
    position: absolute;
    top: 0;
    right: 0;
    width: 38%;
    height: 100%;
    pointer-events: none;
    z-index: 1;
    -webkit-mask-image: linear-gradient(to right, transparent 0%, black 40%);
    mask-image: linear-gradient(to right, transparent 0%, black 40%);
}}

/* ── 3-STEP WORKFLOW STEPPER ──────────────────────────────────────────────── */
.stepper-bar {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-bottom: 1.5rem;
}}

.step-item {{
    background: #FFFFFF;
    border: 1px solid #B9DEFF;
    border-radius: 12px;
    padding: 12px 16px;
    display: flex;
    align-items: center;
    gap: 12px;
    box-shadow: 0 2px 8px rgba(10, 31, 68, 0.04);
}}

.step-item.active {{
    border-color: #1579E6;
    background: linear-gradient(135deg, #FFFFFF 0%, #F0F8FF 100%);
    box-shadow: 0 4px 14px rgba(21, 121, 230, 0.12);
}}

.step-item.completed {{
    border-color: #86EFAC;
    background: linear-gradient(135deg, #FFFFFF 0%, #F0FDF4 100%);
}}

.step-item.blocked {{
    border-color: #FCA5A5;
    background: linear-gradient(135deg, #FFFFFF 0%, #FEF2F2 100%);
}}

.step-badge {{
    width: 28px;
    height: 28px;
    min-width: 28px;
    border-radius: 50%;
    background: #EAF6FF;
    border: 1.5px solid #B9DEFF;
    color: #0D3E7C;
    font-size: 0.78rem;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
}}

.step-item.done .step-badge {{
    background: #0A1F44;
    border-color: #0A1F44;
    color: #FFFFFF;
}}

.step-item.completed .step-badge {{
    background: #16A34A;
    border-color: #16A34A;
    color: #FFFFFF;
}}

.step-item.blocked .step-badge {{
    background: #DC2626;
    border-color: #DC2626;
    color: #FFFFFF;
}}

.step-item.active .step-badge {{
    background: #1579E6;
    border-color: #1579E6;
    color: #FFFFFF;
    animation: stepPulse 2s ease-in-out infinite;
}}

@keyframes stepPulse {{
    0%, 100% {{ box-shadow: 0 0 0 0 rgba(21, 121, 230, 0.38); }}
    50% {{ box-shadow: 0 0 0 6px rgba(21, 121, 230, 0); }}
}}

.step-title {{
    font-size: 0.84rem;
    font-weight: 700;
    color: #0A1F44;
    line-height: 1.2;
}}

.step-sub {{
    font-size: 0.74rem;
    color: #0D3E7C;
    overflow-wrap: anywhere;
}}

.cs-page-header-card {{
    background: {GRADIENTS['hero_light']};
    border: 1px solid #B9DEFF;
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 4px 14px rgba(10, 31, 68, 0.05);
}}

.cs-page-header-title {{
    font-size: 1.35rem;
    font-weight: 800;
    color: #0A1F44;
    margin: 0 0 0.25rem 0;
}}

.cs-page-header-sub {{
    font-size: 0.86rem;
    color: #0D3E7C;
    margin: 0;
    line-height: 1.45;
}}

.cs-intel-card {{
    background: #FFFFFF;
    border: 1px solid #B9DEFF;
    border-radius: 14px;
    padding: 1.25rem 1.4rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 14px rgba(10, 31, 68, 0.05);
}}

.cs-intel-title {{
    font-size: 1.02rem;
    font-weight: 700;
    color: #0A1F44;
    margin-bottom: 0.2rem;
}}

.cs-intel-sub {{
    font-size: 0.8rem;
    font-weight: 600;
    color: #1579E6;
    margin-bottom: 0.7rem;
}}

.cs-intel-list {{
    margin: 0;
    padding-left: 1.15rem;
    color: #0D3E7C;
    font-size: 0.85rem;
    line-height: 1.55;
}}

.cs-intel-list li {{
    margin-bottom: 0.35rem;
}}

.cs-intel-list strong {{
    color: #0A1F44;
}}

.cs-intel-list code {{
    background: #EAF6FF;
    color: #0D3E7C;
    border: 1px solid #B9DEFF;
    border-radius: 4px;
    padding: 1px 5px;
    font-family: var(--cs-font-mono);
    font-size: 0.8rem;
}}

.cs-pipeline-box {{
    background: #FFFFFF;
    border: 1px solid #B9DEFF;
    border-radius: 14px;
    padding: 1rem;
    margin: 0.5rem 0 1.25rem 0;
    box-shadow: 0 4px 14px rgba(10, 31, 68, 0.05);
    overflow-x: auto;
}}

/* ── STREAMLIT BUTTONS (PRIMARY GRADIENT + SWEEP, SECONDARY, NEUTRAL) ─────── */
.st-key-cs_btn_inspect button,
.st-key-cs_btn_start_inspection button {{
    position: relative !important;
    overflow: hidden !important;
    background: {GRADIENTS['primary_action']} !important;
    color: #FFFFFF !important;
    border: 1.5px solid #1579E6 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 16px rgba(21, 121, 230, 0.28) !important;
    transition: transform 0.18s ease, box-shadow 0.2s ease, background 0.2s ease !important;
}}
.st-key-cs_btn_inspect button::after,
.st-key-cs_btn_start_inspection button::after {{
    content: "" !important;
    position: absolute !important;
    top: 0;
    left: -120%;
    width: 65%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.35), transparent);
    transform: skewX(-20deg);
    transition: left 0.55s ease;
}}
.st-key-cs_btn_inspect button:hover:not(:disabled),
.st-key-cs_btn_start_inspection button:hover:not(:disabled) {{
    background: {GRADIENTS['primary_hover']} !important;
    border-color: #1579E6 !important;
    color: #FFFFFF !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 20px rgba(21, 121, 230, 0.36) !important;
}}
.st-key-cs_btn_inspect button:hover:not(:disabled)::after,
.st-key-cs_btn_start_inspection button:hover:not(:disabled)::after {{
    left: 140%;
}}
.st-key-cs_btn_inspect button:disabled {{
    background: #DCEBFA !important;
    color: #5C7A9E !important;
    border: 1px solid #B9DEFF !important;
    box-shadow: none !important;
    opacity: 0.78 !important;
    cursor: not-allowed !important;
}}

/* Neutral button: light blue-gray background + Deep Ocean text */
.st-key-cs_btn_clear button {{
    background: #E4EFFA !important;
    color: #0D3E7C !important;
    border: 1px solid #B9DEFF !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: background-color 0.2s ease, border-color 0.2s ease !important;
}}
.st-key-cs_btn_clear button:hover {{
    background: #D5E7F8 !important;
    border-color: #5BAFF9 !important;
    color: #0A1F44 !important;
}}

/* Secondary buttons: white background + Electric Blue border + Midnight Blue text */
.st-key-cs_btn_model_intel button,
.st-key-cs_btn_back_overview button {{
    background: #FFFFFF !important;
    color: #0A1F44 !important;
    border: 1.5px solid #1579E6 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    transition: background-color 0.2s ease !important;
}}
.st-key-cs_btn_model_intel button:hover,
.st-key-cs_btn_back_overview button:hover {{
    background: #EAF6FF !important;
    color: #0A1F44 !important;
}}

/* ── MODERN DRAG & DROP UPLOAD ZONE ───────────────────────────────────────── */
div[data-testid="stFileUploader"] {{
    width: 100%;
}}

div[data-testid="stFileUploader"] > label,
div[data-testid="stFileUploader"] > label p {{
    font-size: 0.85rem !important;
    font-weight: 700 !important;
    color: #0A1F44 !important;
    margin-bottom: 0.4rem !important;
}}

section[data-testid="stFileUploaderDropzone"],
div[data-testid="stFileUploaderDropzone"] {{
    background: #FFFFFF !important;
    border: 2px dashed #5BAFF9 !important;
    border-radius: 16px !important;
    min-height: 155px !important;
    padding: 1.75rem 2rem !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 0.75rem !important;
    text-align: center !important;
    color: #0A1F44 !important;
    box-shadow: 0 6px 20px rgba(10, 31, 68, 0.04) !important;
    transition: all 0.22s ease !important;
    position: relative !important;
    cursor: pointer !important;
}}

section[data-testid="stFileUploaderDropzone"]:hover,
div[data-testid="stFileUploaderDropzone"]:hover {{
    border-color: #1579E6 !important;
    background: #F0F8FF !important;
    box-shadow: 0 10px 26px rgba(21, 121, 230, 0.14) !important;
    transform: translateY(-2px);
}}

section[data-testid="stFileUploaderDropzone"]::before,
div[data-testid="stFileUploaderDropzone"]::before {{
    content: "Drop PCB board image here to inspect";
    display: block;
    order: 0;
    font-size: 1.05rem;
    font-weight: 700;
    color: #0A1F44;
    letter-spacing: -0.01em;
    margin-bottom: -2px;
}}

[data-testid="stFileUploaderDropzoneInstructions"] {{
    order: 1 !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    gap: 4px !important;
    color: #4A6583 !important;
    font-size: 0.82rem !important;
}}

[data-testid="stFileUploaderDropzoneInstructions"]::before {{
    content: "Drag & drop your PCB image here, or browse from your computer";
    display: block;
    font-size: 0.86rem;
    font-weight: 500;
    color: #0D3E7C;
}}

[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {{
    color: #4A6583 !important;
}}

section[data-testid="stFileUploaderDropzone"] button,
div[data-testid="stFileUploaderDropzone"] button {{
    order: 2 !important;
    background: #0A1F44 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.5rem !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 12px rgba(10, 31, 68, 0.18) !important;
    transition: all 0.2s ease !important;
}}

section[data-testid="stFileUploaderDropzone"] button:hover,
div[data-testid="stFileUploaderDropzone"] button:hover {{
    background: #0D3E7C !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(13, 62, 124, 0.28) !important;
}}

[data-testid="stFileUploaderFile"] {{
    background: #FFFFFF !important;
    border: 1px solid #B9DEFF !important;
    border-radius: 12px !important;
    padding: 0.65rem 1rem !important;
    margin-top: 0.75rem !important;
    color: #0A1F44 !important;
    box-shadow: 0 3px 10px rgba(10, 31, 68, 0.05) !important;
}}
[data-testid="stFileUploaderFile"] * {{
    color: #0A1F44 !important;
}}

/* Local path input inside expander */
[data-testid="stTextInput"] input {{
    background: #FFFFFF !important;
    color: #0A1F44 !important;
    border: 1.5px solid #B9DEFF !important;
    border-radius: 8px !important;
}}
[data-testid="stTextInput"] input:focus {{
    border-color: #1579E6 !important;
    box-shadow: 0 0 0 2px rgba(21, 121, 230, 0.15) !important;
}}

/* Expander & Checkbox light contrast */
[data-testid="stExpander"] {{
    background: #FFFFFF !important;
    border: 1px solid #B9DEFF !important;
    border-radius: 12px !important;
    color: #0A1F44 !important;
}}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p {{
    color: #0A1F44 !important;
    font-weight: 600 !important;
}}
[data-testid="stCheckbox"] label,
[data-testid="stCheckbox"] p {{
    color: #0A1F44 !important;
    font-weight: 500 !important;
}}

/* ── ANIMATED EMPTY-STATE SCANNER CARD (WHITE SURFACE) ────────────────────── */
.scanner-empty-card {{
    background: #FFFFFF;
    border: 1px solid #B9DEFF;
    border-radius: 16px;
    padding: 2rem 2.2rem;
    margin: 1.25rem 0 1.5rem 0;
    display: flex;
    align-items: center;
    gap: 2rem;
    box-shadow: 0 6px 20px rgba(10, 31, 68, 0.05);
}}

.scanner-laser {{
    animation: laserSweep 2.8s ease-in-out infinite;
}}

@keyframes laserSweep {{
    0%, 100% {{ transform: translateY(0px); opacity: 0.85; }}
    50% {{ transform: translateY(82px); opacity: 1; }}
}}

.awaiting-pill {{
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: #EAF6FF;
    border: 1px solid #B9DEFF;
    color: #0D3E7C;
    font-size: 0.74rem;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 999px;
    margin-bottom: 0.6rem;
}}

.pulse-dot-blue {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #1579E6;
    animation: stepPulse 1.8s ease-in-out infinite;
}}

/* Inspect Preview Box (Phase 4C Native Aspect Ratio Preservation — DO NOT ALTER) */
.st-key-cs_upload_preview_box,
.st-key-cs_upload_summary_box,
.st-key-cs_validation_evidence_box {{
    background-color: #FFFFFF !important;
    border: 1px solid #B9DEFF !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 14px rgba(10, 31, 68, 0.05) !important;
    color: #0A1F44 !important;
}}
.st-key-cs_upload_preview_box [data-testid="stImage"] {{
    width: 100% !important;
    justify-content: center;
}}
.st-key-cs_upload_preview_box [data-testid="stImageContainer"] {{
    align-items: center !important;
    width: 100% !important;
}}
.st-key-cs_upload_preview_box [data-testid="stImageContainer"] img {{
    width: auto !important;
    max-width: 100% !important;
    height: auto !important;
    object-fit: contain !important;
}}
.cs-preview-badge {{
    font-family: var(--cs-font-mono);
    font-size: 0.76rem;
    color: #0D3E7C;
    margin-top: 0.28rem;
    overflow-wrap: anywhere;
}}

/* Scanning Overlay */
@keyframes csScanSweep {{
    0% {{ top: 3%; opacity: 0.3; }}
    20% {{ opacity: 0.95; }}
    80% {{ opacity: 0.95; }}
    100% {{ top: 95%; opacity: 0.3; }}
}}
.cs-scan-stage {{
    position: relative;
    overflow: hidden;
    background-color: #FFFFFF;
    border: 1.5px solid #1579E6;
    border-radius: 14px;
    padding: 0.75rem;
}}
.cs-scan-img-wrap {{
    position: relative;
    overflow: hidden;
    border-radius: 8px;
}}
.cs-scan-img-wrap img {{
    display: block;
    width: auto;
    max-width: 100%;
    height: auto;
    margin: 0 auto;
    opacity: 0.9;
}}
.cs-scan-beam {{
    position: absolute;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, transparent 0%, #1579E6 50%, transparent 100%);
    box-shadow: 0 0 12px rgba(21, 121, 230, 0.85);
    animation: csScanSweep 1.6s ease-in-out infinite;
    pointer-events: none;
}}
.cs-scan-label {{
    margin-top: 0.5rem;
    font-family: var(--cs-font-mono);
    font-size: 0.8rem;
    color: #0D3E7C;
    font-weight: 600;
}}

/* ── INPUT VALIDATION & DECISION SEMANTIC BANNERS (LIGHT SURFACE) ────────── */
.cs-val-accepted {{
    background: #F0FDF4;
    border: 1px solid #86EFAC;
    border-left: 5px solid #16A34A;
    border-radius: 12px;
    padding: 0.95rem 1.2rem;
    margin: 0.75rem 0 1rem 0;
}}
.cs-val-unsupported {{
    background: #FEF2F2;
    border: 1px solid #FCA5A5;
    border-left: 5px solid #DC2626;
    border-radius: 12px;
    padding: 1.05rem 1.25rem;
    margin: 0.75rem 0 1rem 0;
}}
.cs-val-mismatch {{
    background: #FFF1F2;
    border: 1px solid #FDA4AF;
    border-left: 5px solid #E11D48;
    border-radius: 12px;
    padding: 1.05rem 1.25rem;
    margin: 0.75rem 0 1rem 0;
}}
.cs-val-uncertain {{
    background: #F0F9FF;
    border: 1px solid #7DD3FC;
    border-left: 5px solid #0284C7;
    border-radius: 12px;
    padding: 1.05rem 1.25rem;
    margin: 0.75rem 0 1rem 0;
}}
.cs-val-quality {{
    background: #FEFCE8;
    border: 1px solid #FDE047;
    border-left: 5px solid #CA8A04;
    border-radius: 12px;
    padding: 1.05rem 1.25rem;
    margin: 0.75rem 0 1rem 0;
}}

/* PatchCore Decision & Result Cards on White/Light Surface */
.cs-decision-review {{
    background: #FFFBEB;
    border: 1px solid #FCD34D;
    border-left: 5px solid #D97706;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 1.1rem;
}}
.cs-decision-ok {{
    background: #F0FDF4;
    border: 1px solid #86EFAC;
    border-left: 5px solid #16A34A;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 1.1rem;
}}
.cs-decision-title {{
    font-family: var(--cs-font-mono);
    font-size: 1rem;
    font-weight: 700;
    margin: 0 0 0.35rem 0;
    color: #0A1F44;
    overflow-wrap: anywhere;
}}
.cs-decision-sub {{
    margin: 0;
    font-size: 0.86rem;
    color: #0D3E7C;
    line-height: 1.5;
    white-space: pre-line;
    overflow-wrap: anywhere;
}}
.cs-caption-note {{
    font-size: 0.82rem;
    color: #0D3E7C;
    background: #FFFFFF;
    border: 1px solid #B9DEFF;
    border-left: 4px solid #1579E6;
    border-radius: 8px;
    padding: 0.65rem 0.9rem;
    margin-top: 0.85rem;
}}
.cs-caption-note strong {{
    color: #0A1F44;
}}

.st-key-cs_result_panel_orig,
.st-key-cs_result_panel_heat,
.st-key-cs_result_panel_overlay {{
    background-color: #FFFFFF !important;
    border: 1px solid #B9DEFF !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 14px rgba(10, 31, 68, 0.05) !important;
    color: #0A1F44 !important;
}}

/* Grounded Light Footer */
.cs-app-footer {{
    margin-top: 2.25rem;
    background: #FFFFFF;
    border: 1px solid #B9DEFF;
    border-top: 2px solid #1579E6;
    border-radius: 14px;
    padding: 1.1rem 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.25rem;
    flex-wrap: wrap;
    box-shadow: 0 4px 14px rgba(10, 31, 68, 0.05);
}}
.cs-footer-brand {{
    font-size: 0.9rem;
    font-weight: 700;
    color: #0A1F44;
}}
.cs-footer-sub {{
    font-size: 0.78rem;
    color: #0D3E7C;
}}
.cs-footer-disclaimer {{
    font-size: 0.78rem;
    color: #0D3E7C;
    max-width: 720px;
    line-height: 1.45;
}}
.cs-footer-disclaimer strong {{
    color: #0A1F44;
}}

@media (prefers-reduced-motion: reduce) {{
    *, *::before, *::after {{
        animation: none !important;
        transition: none !important;
    }}
}}

@media (max-width: 1100px) {{
    .overview-grid {{
        grid-template-columns: repeat(2, 1fr);
    }}
}}

@media (max-width: 768px) {{
    .block-container {{
        padding: 0 1rem 1.5rem 1rem !important;
    }}
    .hero-card {{
        padding: 1.5rem 1.25rem;
    }}
    .hero-title {{
        font-size: 1.75rem;
    }}
    .inspect-header {{
        padding: 1.35rem 1.25rem;
    }}
    .inspect-header-content {{
        max-width: 100%;
    }}
    .stepper-bar {{
        grid-template-columns: 1fr;
    }}
    .scanner-empty-card {{
        flex-direction: column;
        align-items: flex-start;
        padding: 1.35rem 1.25rem;
        gap: 1.25rem;
    }}
    .overview-grid {{
        grid-template-columns: 1fr;
    }}
}}
</style>
"""
