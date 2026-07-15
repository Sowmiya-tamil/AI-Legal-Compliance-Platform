"""
frontend/app.py
================
Main Streamlit application entry point for the Legal Compliance Platform.

Handles:
  - Application initialization
  - CSS injection and theming
  - Sidebar navigation with role-aware menu
  - Page routing via session state
  - Session management (login/logout state)

Run with:
    streamlit run frontend/app.py

Author: Automated Legal Compliance Platform
Day: 1 — Machine Learning Foundation
"""

import os
import sys

# ── Path Setup ────────────────────────────────────────────────────────────────
# Ensure project root is on Python path regardless of CWD
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st

# ── Page Config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Legal Compliance Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": (
            "**Automated Legal Compliance Platform**\n\n"
            "GDPR & CCPA Data Privacy Compliance powered by AI.\n\n"
            "Days 1–3 — ML Foundation + Ensemble + Deep Learning"
        ),
    },
)

from frontend.components.ui_components import (
    inject_global_css,
    render_divider,
    render_sidebar_logo,
    render_sidebar_user_info,
    spacer,
)

# ── Navigation Pages ──────────────────────────────────────────────────────────

_PAGES = {
    "🏠 Home": "home",
    "📂 Dataset": "dataset",
    "🤖 Train Models": "train_page",
    "📊 Model Comparison": "comparison",
    "📈 Performance Metrics": "metrics",
    "🧠 Deep Learning": "deep_learning",
    "🔍 Prediction": "predict_page",
    "📑 Reports": "reports_page",
    "⚙ Settings": "settings",
}

_ADMIN_PAGES = {
    **_PAGES,
}


# ── Session State Initialization ──────────────────────────────────────────────

def _init_session_state() -> None:
    """Initialize all session state variables with defaults."""
    defaults = {
        "current_page": "home",
        "authenticated": False,
        "username": None,
        "user_role": None,
        "user_id": None,
        "theme": "dark",
        "scan_history": [],
        "training_results": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ── Authentication UI ─────────────────────────────────────────────────────────

def _render_login_page() -> None:
    """Render the login form with professional styling."""
    inject_global_css()

    st.markdown(
        """
        <div style="
            display: flex;
            justify-content: center;
            margin-top: 3rem;
        ">
            <div style="
                background: linear-gradient(135deg, rgba(108,99,255,0.12), rgba(62,207,207,0.06));
                border: 1px solid rgba(108,99,255,0.25);
                border-radius: 20px;
                padding: 3rem;
                max-width: 480px;
                width: 100%;
                box-shadow: 0 20px 60px rgba(108,99,255,0.2);
                text-align: center;
            ">
                <div style="font-size: 4rem; margin-bottom: 0.5rem;">🛡️</div>
                <h1 style="
                    font-size: 1.7rem;
                    font-weight: 800;
                    color: #6C63FF;
                    margin-bottom: 0.2rem;
                ">Legal Compliance Platform</h1>
                <p style="
                    font-size: 0.85rem;
                    opacity: 0.65;
                    margin-bottom: 2rem;
                ">GDPR & CCPA Data Privacy Compliance</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Center the form
    _, form_col, _ = st.columns([1, 2, 1])
    with form_col:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.form("login_form", clear_on_submit=False):
            st.markdown(
                """<h3 style="text-align:center; color:#6C63FF; margin-bottom:1rem;">
                Sign In</h3>""",
                unsafe_allow_html=True,
            )
            username = st.text_input(
                "Username", placeholder="admin", key="login_username"
            )
            password = st.text_input(
                "Password", type="password", placeholder="••••••••", key="login_password"
            )
            submitted = st.form_submit_button(
                "🔐 Sign In", use_container_width=True
            )

        if submitted:
            _attempt_login(username, password)

        spacer(1)
        st.markdown(
            """
            <div style="
                text-align: center;
                font-size: 0.8rem;
                opacity: 0.6;
                padding: 0.5rem;
                border: 1px dashed rgba(108,99,255,0.3);
                border-radius: 8px;
            ">
                🔑 Default credentials: <b>admin</b> / <b>Admin@1234</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Guest mode notice
        spacer(1)
        if st.button("Continue as Guest (Viewer)", use_container_width=True, key="guest_btn"):
            st.session_state.authenticated = True
            st.session_state.username = "guest"
            st.session_state.user_role = "VIEWER"
            st.session_state.user_id = 0
            st.rerun()


def _attempt_login(username: str, password: str) -> None:
    """
    Attempt authentication against the database.
    Falls back to in-memory check if DB is unavailable.
    """
    if not username or not password:
        st.error("Please enter both username and password.")
        return

    try:
        from database.database import get_db_context
        from database.crud.crud import get_user_by_username
        from backend.authentication.jwt_handler import verify_password

        with get_db_context() as db:
            user = get_user_by_username(db, username)
            if user and verify_password(password, user.hashed_password):
                if not user.is_active:
                    st.error("Account is deactivated. Contact an administrator.")
                    return
                st.session_state.authenticated = True
                st.session_state.username = user.username
                st.session_state.user_role = user.role
                st.session_state.user_id = user.id
                st.rerun()
            else:
                st.error("❌ Invalid username or password.")

    except Exception as exc:
        # Fallback: admin/Admin@1234 for demo mode
        if username == "admin" and password == "Admin@1234":
            st.session_state.authenticated = True
            st.session_state.username = "admin"
            st.session_state.user_role = "ADMIN"
            st.session_state.user_id = 1
            st.rerun()
        else:
            st.error(f"Authentication error: {exc}")


# ── Sidebar Navigation ────────────────────────────────────────────────────────

def _render_sidebar() -> None:
    """Render the sidebar with logo, user info, and navigation."""

    render_sidebar_logo()
    render_sidebar_user_info(
        st.session_state.username or "User",
        st.session_state.user_role or "VIEWER",
    )

    # Navigation menu
    st.sidebar.markdown(
        """<p style="
            font-size: 0.7rem; font-weight: 700;
            text-transform: uppercase; letter-spacing: 1px;
            opacity: 0.5; padding: 0 0.5rem; margin-bottom: 0.25rem;
        ">Navigation</p>""",
        unsafe_allow_html=True,
    )

    pages = _ADMIN_PAGES if st.session_state.user_role == "ADMIN" else _PAGES

    for page_label, page_key in pages.items():
        is_active = st.session_state.current_page == page_key
        button_style = "primary" if is_active else "secondary"

        if st.sidebar.button(
            page_label,
            key=f"nav_{page_key}",
            use_container_width=True,
            type=button_style,
        ):
            st.session_state.current_page = page_key
            st.rerun()

    # Separator
    st.sidebar.markdown("<br>", unsafe_allow_html=True)
    render_divider()

    # System info
    st.sidebar.markdown(
        """
        <div style="padding: 0 0.5rem; margin-top: 1rem;">
            <p style="font-size:0.7rem; opacity:0.4; margin-bottom:0.2rem;">SYSTEM</p>
            <p style="font-size:0.75rem; margin:0.2rem 0;">📦 Days 1–3 — Level 1 Complete</p>
            <p style="font-size:0.75rem; margin:0.2rem 0;">🐍 Python 3.11+</p>
            <p style="font-size:0.75rem; margin:0.2rem 0;">🚀 FastAPI + Streamlit</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Logout
    st.sidebar.markdown("<br>", unsafe_allow_html=True)
    if st.sidebar.button("🚪 Sign Out", use_container_width=True):
        for key in ["authenticated", "username", "user_role", "user_id"]:
            st.session_state[key] = None
        st.session_state.authenticated = False
        st.session_state.current_page = "home"
        st.rerun()


# ── Page Router ───────────────────────────────────────────────────────────────

def _render_current_page() -> None:
    """Route to the appropriate page based on session state."""
    page = st.session_state.current_page

    if page == "home":
        from frontend.pages.home import render_home_page
        render_home_page()

    elif page == "dataset":
        from frontend.pages.dataset import render_dataset_page
        render_dataset_page()

    elif page == "train_page":
        from frontend.pages.train_page import render_train_page
        render_train_page()

    elif page == "comparison":
        from frontend.pages.comparison import render_comparison_page
        render_comparison_page()

    elif page == "metrics":
        from frontend.pages.metrics import render_metrics_page
        render_metrics_page()

    elif page == "deep_learning":
        from frontend.pages.deep_learning_page import render_deep_learning_page
        render_deep_learning_page()

    elif page == "predict_page":
        from frontend.pages.predict_page import render_predict_page
        render_predict_page()

    elif page == "reports_page":
        from frontend.pages.reports_page import render_reports_page
        render_reports_page()

    elif page == "settings":
        from frontend.pages.settings import render_settings_page
        render_settings_page()

    else:
        from frontend.pages.home import render_home_page
        render_home_page()


# ── Application Entry Point ───────────────────────────────────────────────────

def main() -> None:
    """
    Main application entry point.

    Initializes session state, injects CSS, handles authentication,
    renders the sidebar, and routes to the appropriate page.
    """
    _init_session_state()
    inject_global_css()

    # ── Initialize database on first run ─────────────────────────────────────
    if "db_initialized" not in st.session_state:
        try:
            from database.database import init_db
            init_db()
            st.session_state.db_initialized = True
        except Exception:
            st.session_state.db_initialized = False

    # ── Authentication Gate ───────────────────────────────────────────────────
    if not st.session_state.authenticated:
        _render_login_page()
        return

    # ── Authenticated App Layout ──────────────────────────────────────────────
    _render_sidebar()
    _render_current_page()


if __name__ == "__main__":
    main()
