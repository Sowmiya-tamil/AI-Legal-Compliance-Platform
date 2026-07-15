"""
frontend/components/ui_components.py
======================================
Reusable Streamlit UI components and CSS injection for the
Automated Legal Compliance Platform.

All visual styling lives here to ensure a consistent design system
across all pages. Dark/light mode is handled via Streamlit's native theme
plus our custom CSS overrides.

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import streamlit as st


# ── Design System ─────────────────────────────────────────────────────────────

BRAND_PRIMARY = "#6C63FF"
BRAND_SECONDARY = "#3ECFCF"
BRAND_ACCENT = "#FF6B6B"
BRAND_SUCCESS = "#2ECC71"
BRAND_WARNING = "#F39C12"
BRAND_DANGER = "#E74C3C"


def inject_global_css() -> None:
    """
    Inject global custom CSS into the Streamlit app.
    Called once in app.py on every page render.
    """
    st.markdown(
        """
        <style>
        /* ── Google Fonts ─────────────────────────────────────────────── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

        /* ── Root Variables ───────────────────────────────────────────── */
        :root {
            --brand-primary: #6C63FF;
            --brand-secondary: #3ECFCF;
            --brand-accent: #FF6B6B;
            --brand-success: #2ECC71;
            --brand-warning: #F39C12;
            --brand-danger: #E74C3C;
            --radius: 12px;
            --shadow: 0 4px 20px rgba(108, 99, 255, 0.15);
            --shadow-hover: 0 8px 32px rgba(108, 99, 255, 0.25);
            --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }

        /* ── Base Typography ──────────────────────────────────────────── */
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }

        /* ── Hide Streamlit Defaults ──────────────────────────────────── */
        #MainMenu, footer, header { visibility: hidden; }
        .block-container { padding-top: 1rem !important; }

        /* ── Sidebar Styling ──────────────────────────────────────────── */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%) !important;
            border-right: 1px solid rgba(108, 99, 255, 0.2);
        }
        [data-testid="stSidebar"] * {
            color: #e0e0ff !important;
        }
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            background: rgba(108, 99, 255, 0.15);
            color: #e0e0ff !important;
            border: 1px solid rgba(108, 99, 255, 0.3);
            border-radius: 8px;
            text-align: left;
            padding: 0.6rem 1rem;
            transition: var(--transition);
            font-weight: 500;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            background: rgba(108, 99, 255, 0.4) !important;
            border-color: var(--brand-primary);
            transform: translateX(4px);
        }

        /* ── Metric Cards ─────────────────────────────────────────────── */
        [data-testid="metric-container"] {
            background: linear-gradient(135deg, rgba(108,99,255,0.08), rgba(62,207,207,0.05));
            border: 1px solid rgba(108, 99, 255, 0.2);
            border-radius: var(--radius);
            padding: 1rem;
            transition: var(--transition);
        }
        [data-testid="metric-container"]:hover {
            transform: translateY(-2px);
            box-shadow: var(--shadow-hover);
        }

        /* ── Buttons ──────────────────────────────────────────────────── */
        .stButton > button {
            background: linear-gradient(135deg, var(--brand-primary), #8B5CF6);
            color: white !important;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.6rem 1.5rem;
            transition: var(--transition);
            box-shadow: 0 4px 14px rgba(108, 99, 255, 0.3);
        }
        .stButton > button:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 24px rgba(108, 99, 255, 0.4) !important;
        }
        .stButton > button:active { transform: translateY(0); }

        /* ── Input Fields ─────────────────────────────────────────────── */
        .stTextInput > div > div > input,
        .stTextArea > div > div > textarea {
            border-radius: 8px !important;
            border: 1px solid rgba(108, 99, 255, 0.3) !important;
            transition: var(--transition);
        }
        .stTextInput > div > div > input:focus,
        .stTextArea > div > div > textarea:focus {
            border-color: var(--brand-primary) !important;
            box-shadow: 0 0 0 2px rgba(108, 99, 255, 0.15) !important;
        }

        /* ── DataFrames ───────────────────────────────────────────────── */
        .stDataFrame {
            border-radius: var(--radius) !important;
            overflow: hidden;
        }

        /* ── Expander ─────────────────────────────────────────────────── */
        .streamlit-expanderHeader {
            border-radius: 8px;
            font-weight: 600;
        }

        /* ── Tabs ─────────────────────────────────────────────────────── */
        .stTabs [data-baseweb="tab"] {
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            color: var(--brand-primary) !important;
            border-bottom-color: var(--brand-primary) !important;
        }

        /* ── Progress Bar ─────────────────────────────────────────────── */
        .stProgress > div > div > div {
            background: linear-gradient(90deg, var(--brand-primary), var(--brand-secondary)) !important;
        }

        /* ── Alerts ───────────────────────────────────────────────────── */
        .stAlert {
            border-radius: var(--radius) !important;
        }

        /* ── Animations ───────────────────────────────────────────────── */
        @keyframes fadeInUp {
            from { opacity: 0; transform: translateY(20px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.6; }
        }
        .fade-in { animation: fadeInUp 0.5s ease forwards; }
        .pulse   { animation: pulse 2s infinite; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ── Header Components ─────────────────────────────────────────────────────────

def render_page_header(title: str, subtitle: str = "", icon: str = "") -> None:
    """
    Render a gradient page header with title and optional subtitle.

    Args:
        title:    Page title text.
        subtitle: Optional descriptive subtitle.
        icon:     Emoji icon to display before the title.
    """
    icon_html = f"{icon} " if icon else ""
    subtitle_html = (
        f'<p style="margin:0; font-size:1rem; opacity:0.85; font-weight:400;">{subtitle}</p>'
        if subtitle else ""
    )
    st.markdown(
        f"""
        <div class="fade-in" style="
            background: linear-gradient(135deg, #6C63FF 0%, #3ECFCF 100%);
            border-radius: 16px;
            padding: 2rem 2.5rem;
            margin-bottom: 2rem;
            box-shadow: 0 8px 32px rgba(108, 99, 255, 0.3);
        ">
            <h1 style="
                color: white;
                margin: 0;
                font-size: 2rem;
                font-weight: 800;
                letter-spacing: -0.5px;
            ">{icon_html}{title}</h1>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, icon: str = "") -> None:
    """Render a styled section divider with title."""
    icon_html = f"{icon} " if icon else ""
    st.markdown(
        f"""
        <div style="
            display: flex; align-items: center;
            margin: 1.5rem 0 1rem 0;
        ">
            <h3 style="
                margin: 0;
                font-weight: 700;
                font-size: 1.1rem;
                color: #6C63FF;
            ">{icon_html}{title}</h3>
            <div style="
                flex: 1; height: 1px;
                background: linear-gradient(90deg, rgba(108,99,255,0.4), transparent);
                margin-left: 1rem;
            "></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Card Components ───────────────────────────────────────────────────────────

def render_metric_card(
    title: str,
    value: str,
    icon: str = "📊",
    color: str = BRAND_PRIMARY,
    delta: str = "",
) -> None:
    """
    Render a styled metric card with icon, value, and optional delta.

    Args:
        title: Metric label.
        value: Display value string.
        icon:  Emoji icon.
        color: Accent color hex string.
        delta: Optional change indicator (e.g. '+5%').
    """
    delta_html = (
        f'<p style="margin:0; font-size:0.8rem; color: {"#2ECC71" if delta.startswith("+") else "#E74C3C"};">'
        f"{delta}</p>"
        if delta else ""
    )
    st.markdown(
        f"""
        <div class="fade-in" style="
            background: linear-gradient(135deg,
                rgba({_hex_to_rgb(color)}, 0.1),
                rgba({_hex_to_rgb(color)}, 0.03));
            border: 1px solid rgba({_hex_to_rgb(color)}, 0.25);
            border-left: 4px solid {color};
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            transition: all 0.3s ease;
        ">
            <div style="display:flex; align-items:center; gap:0.5rem; margin-bottom:0.5rem;">
                <span style="font-size:1.4rem;">{icon}</span>
                <span style="font-size:0.85rem; font-weight:600; opacity:0.7;">{title}</span>
            </div>
            <p style="margin:0; font-size:1.9rem; font-weight:800; color:{color};">{value}</p>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge(risk_level: str) -> None:
    """
    Render a colored risk level badge.

    Args:
        risk_level: 'LOW' | 'MEDIUM' | 'HIGH' | 'CRITICAL'
    """
    colors = {
        "LOW": ("#2ECC71", "#0d4023"),
        "MEDIUM": ("#F39C12", "#4a2e00"),
        "HIGH": ("#E67E22", "#4a1f00"),
        "CRITICAL": ("#E74C3C", "#4a0f0f"),
    }
    icons = {"LOW": "✅", "MEDIUM": "⚠️", "HIGH": "🔴", "CRITICAL": "🚨"}

    fg, bg = colors.get(risk_level.upper(), ("#6C63FF", "#1a1040"))
    icon = icons.get(risk_level.upper(), "📊")

    st.markdown(
        f"""
        <div style="
            display: inline-flex; align-items: center; gap: 0.4rem;
            background: {bg}22;
            border: 2px solid {fg};
            border-radius: 24px;
            padding: 0.4rem 1rem;
            font-weight: 700;
            font-size: 0.9rem;
            color: {fg};
        ">
            {icon} Risk Level: {risk_level.upper()}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pii_entity_chip(entity_type: str, confidence: float) -> None:
    """
    Render a styled chip for a detected PII entity type.

    Args:
        entity_type: Category name (e.g., 'EMAIL').
        confidence:  Confidence score [0, 1].
    """
    type_colors = {
        "EMAIL": "#3ECFCF", "PHONE": "#6C63FF", "AADHAAR": "#E74C3C",
        "PAN": "#E67E22", "PASSPORT": "#9B59B6", "CREDIT_CARD": "#E74C3C",
        "ADDRESS": "#2ECC71", "PERSON_NAME": "#3498DB", "ORGANIZATION": "#1ABC9C",
        "DOB": "#F39C12", "NON_SENSITIVE": "#95A5A6",
    }
    color = type_colors.get(entity_type.upper(), "#6C63FF")
    st.markdown(
        f"""
        <span style="
            display: inline-block;
            background: {color}22;
            border: 1px solid {color};
            border-radius: 20px;
            padding: 0.2rem 0.7rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: {color};
            margin: 2px;
        ">
            {entity_type} {confidence:.0%}
        </span>
        """,
        unsafe_allow_html=True,
    )


# ── Status & Notification Components ─────────────────────────────────────────

def render_info_banner(message: str, icon: str = "ℹ️") -> None:
    """Render an information banner."""
    st.markdown(
        f"""
        <div style="
            background: rgba(108, 99, 255, 0.08);
            border: 1px solid rgba(108, 99, 255, 0.3);
            border-left: 4px solid #6C63FF;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin: 0.5rem 0;
            font-size: 0.9rem;
        ">{icon} {message}</div>
        """,
        unsafe_allow_html=True,
    )


def render_success_banner(message: str) -> None:
    """Render a success notification banner."""
    st.markdown(
        f"""
        <div style="
            background: rgba(46, 204, 113, 0.1);
            border: 1px solid rgba(46, 204, 113, 0.4);
            border-left: 4px solid #2ECC71;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin: 0.5rem 0;
            font-size: 0.9rem;
        ">✅ {message}</div>
        """,
        unsafe_allow_html=True,
    )


def render_warning_banner(message: str) -> None:
    """Render a warning notification banner."""
    st.markdown(
        f"""
        <div style="
            background: rgba(243, 156, 18, 0.1);
            border: 1px solid rgba(243, 156, 18, 0.4);
            border-left: 4px solid #F39C12;
            border-radius: 8px;
            padding: 1rem 1.25rem;
            margin: 0.5rem 0;
            font-size: 0.9rem;
        ">⚠️ {message}</div>
        """,
        unsafe_allow_html=True,
    )


def render_loading_spinner(message: str = "Processing...") -> None:
    """Render an animated loading indicator."""
    st.markdown(
        f"""
        <div style="text-align:center; padding: 2rem;">
            <div class="pulse" style="font-size:2.5rem;">⚙️</div>
            <p style="color: #6C63FF; font-weight: 600; margin-top: 0.5rem;">{message}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, description: str, icon: str = "📂") -> None:
    """Render a styled empty state placeholder."""
    st.markdown(
        f"""
        <div style="
            text-align: center;
            padding: 3rem 2rem;
            border: 2px dashed rgba(108, 99, 255, 0.3);
            border-radius: 16px;
            margin: 1rem 0;
        ">
            <div style="font-size: 3rem; margin-bottom: 1rem;">{icon}</div>
            <h3 style="color: #6C63FF; margin-bottom: 0.5rem;">{title}</h3>
            <p style="opacity: 0.6; font-size: 0.9rem;">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_divider() -> None:
    """Render a styled horizontal divider."""
    st.markdown(
        """
        <hr style="
            border: none;
            height: 1px;
            background: linear-gradient(90deg, transparent, rgba(108,99,255,0.4), transparent);
            margin: 1.5rem 0;
        ">
        """,
        unsafe_allow_html=True,
    )


# ── Sidebar Components ────────────────────────────────────────────────────────

def render_sidebar_logo() -> None:
    """Render the application logo/brand in the sidebar."""
    st.sidebar.markdown(
        """
        <div style="
            text-align: center;
            padding: 1.5rem 1rem;
            border-bottom: 1px solid rgba(108, 99, 255, 0.3);
            margin-bottom: 1rem;
        ">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🛡️</div>
            <p style="
                margin: 0;
                font-size: 0.85rem;
                font-weight: 700;
                color: #6C63FF !important;
                letter-spacing: 0.5px;
                text-transform: uppercase;
            ">Legal Compliance</p>
            <p style="
                margin: 0;
                font-size: 0.7rem;
                opacity: 0.6;
                color: #e0e0ff !important;
            ">GDPR & CCPA Platform</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_user_info(username: str, role: str) -> None:
    """Render the logged-in user info in the sidebar."""
    role_colors = {"ADMIN": "#E74C3C", "ANALYST": "#F39C12", "VIEWER": "#3ECFCF"}
    role_color = role_colors.get(role.upper(), "#6C63FF")
    st.sidebar.markdown(
        f"""
        <div style="
            padding: 0.75rem 1rem;
            border-radius: 8px;
            background: rgba(108, 99, 255, 0.1);
            border: 1px solid rgba(108, 99, 255, 0.2);
            margin: 0.5rem 0 1rem 0;
        ">
            <div style="display:flex; align-items:center; gap:0.5rem;">
                <span style="font-size:1.2rem;">👤</span>
                <div>
                    <p style="margin:0; font-size:0.85rem; font-weight:600; color:#e0e0ff !important;">{username}</p>
                    <span style="
                        font-size:0.7rem; font-weight:700;
                        color:{role_color} !important;
                        text-transform:uppercase; letter-spacing:0.5px;
                    ">{role}</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Utility ───────────────────────────────────────────────────────────────────

def _hex_to_rgb(hex_color: str) -> str:
    """Convert a hex color string to 'R, G, B' format for CSS rgba()."""
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"{r}, {g}, {b}"


def spacer(height: int = 1) -> None:
    """Add vertical spacing between components."""
    for _ in range(height):
        st.markdown("<div style='margin: 0.5rem 0;'></div>", unsafe_allow_html=True)
