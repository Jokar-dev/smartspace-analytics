"""
SmartSpace Analytics Platform — Frontend Dashboard v2
Professional enterprise-grade Streamlit application.
Design language: Notion/Linear/Stripe — clean, minimal, human-centered.
"""

from __future__ import annotations

import io
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
import streamlit as st

# ── Page config — must be first Streamlit call ──────────────────────────────

st.set_page_config(
    page_title="SmartSpace Analytics",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "SmartSpace Analytics Platform v2.0"},
)

# ── Environment ──────────────────────────────────────────────────────────────

API_BASE   = os.environ.get("BACKEND_URL", "http://localhost:8000")
TIMEOUT    = int(os.environ.get("REQUEST_TIMEOUT", "5"))
POLL_SECS  = float(os.environ.get("POLL_INTERVAL_S", "1.2"))

# ── Design system CSS ────────────────────────────────────────────────────────

DESIGN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {
  --forest:   #355E3B;
  --sage:     #A3B18A;
  --beige:    #E9E3D5;
  --brown:    #6F4E37;
  --charcoal: #2D2D2D;
  --white:    #FFFFFF;
  --surface:  #F7F5F1;
  --border:   #DDD8CE;
  --text-primary:   #1A1A1A;
  --text-secondary: #6B6B6B;
  --text-muted:     #9B9B9B;
  --success: #2D7A3E;
  --warning: #B45309;
  --danger:  #B91C1C;
  --info:    #1D4ED8;
  --shadow-sm: 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04);
  --shadow-md: 0 4px 8px rgba(0,0,0,0.08), 0 2px 4px rgba(0,0,0,0.05);
  --radius:  10px;
  --radius-sm: 6px;
  --font: 'Inter', -apple-system, sans-serif;
  --font-mono: 'IBM Plex Mono', monospace;
}

html, body, [class*="css"] {
  font-family: var(--font) !important;
  background-color: var(--surface) !important;
  color: var(--text-primary) !important;
}

#MainMenu, footer, header, .stDeployButton { visibility: hidden; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
  background-color: var(--white) !important;
  border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] > div:first-child {
  padding-top: 0 !important;
}

/* ── Main ── */
.main .block-container {
  padding: 1.5rem 2rem 3rem !important;
  max-width: 100% !important;
}

/* ── KPI card ── */
.kpi-card {
  background: var(--white);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 1.25rem 1.5rem;
  box-shadow: var(--shadow-sm);
}
.kpi-label {
  font-size: 0.72rem;
  font-weight: 500;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--text-secondary);
  margin-bottom: 0.5rem;
}
.kpi-value {
  font-size: 2rem;
  font-weight: 700;
  color: var(--text-primary);
  line-height: 1.1;
}
.kpi-delta {
  font-size: 0.75rem;
  color: var(--text-muted);
  margin-top: 0.3rem;
  font-family: var(--font-mono);
}
.kpi-card.accent-green { border-left: 3px solid var(--forest); }
.kpi-card.accent-amber { border-left: 3px solid var(--brown); }
.kpi-card.accent-red   { border-left: 3px solid var(--danger); }
.kpi-card.accent-blue  { border-left: 3px solid var(--info); }

/* ── Status badge ── */
.badge {
  display: inline-flex; align-items: center; gap: 4px;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.04em;
}
.badge-good    { background: #DCFCE7; color: #166534; }
.badge-slouch  { background: #FEF3C7; color: #92400E; }
.badge-absent  { background: #FEE2E2; color: #991B1B; }
.badge-info    { background: #DBEAFE; color: #1E40AF; }

/* ── Section header ── */
.section-label {
  font-size: 0.7rem;
  font-weight: 600;
  letter-spacing: 0.1em;
  text-transform: uppercase;
  color: var(--text-muted);
  padding-bottom: 0.5rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 0.75rem;
}

/* ── Alert item ── */
.alert-item {
  background: var(--white);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 0.75rem 1rem;
  margin-bottom: 0.5rem;
  display: flex;
  align-items: flex-start;
  gap: 0.75rem;
  box-shadow: var(--shadow-sm);
}
.alert-item.critical { border-left: 3px solid var(--danger); }
.alert-item.warning  { border-left: 3px solid var(--warning); }
.alert-item.info     { border-left: 3px solid var(--info); }

/* ── Sidebar nav button ── */
.nav-link {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  padding: 0.55rem 0.9rem;
  border-radius: var(--radius-sm);
  font-size: 0.85rem;
  font-weight: 500;
  color: var(--text-secondary);
  text-decoration: none;
  margin-bottom: 2px;
  cursor: pointer;
  transition: background 0.15s;
}
.nav-link:hover, .nav-link.active {
  background: var(--surface);
  color: var(--text-primary);
}

/* ── Data table ── */
[data-testid="stDataFrame"] {
  border: 1px solid var(--border) !important;
  border-radius: var(--radius-sm) !important;
  font-family: var(--font-mono) !important;
  font-size: 0.78rem !important;
}

/* ── Streamlit elements ── */
.stButton > button {
  background: var(--forest) !important;
  color: white !important;
  border: none !important;
  border-radius: var(--radius-sm) !important;
  font-weight: 500 !important;
  font-size: 0.82rem !important;
  padding: 0.4rem 1rem !important;
  transition: opacity 0.15s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }
.stButton > button[kind="secondary"] {
  background: var(--white) !important;
  color: var(--text-primary) !important;
  border: 1px solid var(--border) !important;
}

.stDownloadButton > button {
  background: var(--white) !important;
  color: var(--forest) !important;
  border: 1px solid var(--sage) !important;
  border-radius: var(--radius-sm) !important;
  font-size: 0.82rem !important;
  font-weight: 500 !important;
}

.stSelectbox > div > div, .stRadio > div {
  border-radius: var(--radius-sm) !important;
}

.stTextInput > div > div > input {
  border-radius: var(--radius-sm) !important;
  border-color: var(--border) !important;
  font-size: 0.85rem !important;
}

.stSlider > div > div > div > div { background: var(--forest) !important; }

[data-testid="stMetric"] {
  background: var(--white) !important;
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  padding: 0.9rem 1.1rem !important;
  box-shadow: var(--shadow-sm) !important;
}
[data-testid="stMetricLabel"] {
  font-size: 0.72rem !important;
  font-weight: 500 !important;
  color: var(--text-secondary) !important;
}
[data-testid="stMetricValue"] {
  font-size: 1.5rem !important;
  font-weight: 700 !important;
  color: var(--text-primary) !important;
}

div[data-testid="stExpander"] {
  border: 1px solid var(--border) !important;
  border-radius: var(--radius) !important;
  box-shadow: var(--shadow-sm) !important;
  background: var(--white) !important;
}

/* ── Chart containers ── */
[data-testid="stVegaLiteChart"],
[data-testid="element-container"] {
  border-radius: var(--radius-sm);
}

/* ── Login form ── */
.login-container {
  max-width: 380px;
  margin: 6rem auto;
  background: var(--white);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 2.5rem;
  box-shadow: var(--shadow-md);
}
.login-logo {
  text-align: center;
  margin-bottom: 2rem;
}
.login-title {
  font-size: 1.25rem;
  font-weight: 700;
  color: var(--text-primary);
  text-align: center;
  margin-bottom: 0.25rem;
}
.login-subtitle {
  font-size: 0.82rem;
  color: var(--text-secondary);
  text-align: center;
  margin-bottom: 1.5rem;
}

/* ── Status dot ── */
.status-dot {
  display: inline-block;
  width: 7px; height: 7px;
  border-radius: 50%;
  margin-right: 5px;
  vertical-align: middle;
}
.dot-green  { background: #22C55E; }
.dot-amber  { background: #F59E0B; }
.dot-red    { background: #EF4444; }
.dot-gray   { background: #9CA3AF; }

/* ── Page title ── */
.page-title {
  font-size: 1.35rem;
  font-weight: 700;
  color: var(--text-primary);
  margin-bottom: 0.25rem;
}
.page-subtitle {
  font-size: 0.82rem;
  color: var(--text-secondary);
  margin-bottom: 1.5rem;
}

/* ── Sidebar branding ── */
.sidebar-brand {
  padding: 1.25rem 1rem 1rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 0.75rem;
}
.brand-name {
  font-size: 1rem;
  font-weight: 700;
  color: var(--charcoal);
}
.brand-tag {
  font-size: 0.68rem;
  color: var(--text-muted);
  letter-spacing: 0.06em;
}

/* ── Stat pill ── */
.stat-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 3px 12px;
  font-size: 0.75rem;
  color: var(--text-secondary);
  font-family: var(--font-mono);
}

/* ── Posture indicator bar ── */
.posture-bar-wrap {
  background: var(--surface);
  border-radius: 999px;
  height: 8px;
  width: 100%;
  overflow: hidden;
}
.posture-bar-fill {
  height: 8px;
  border-radius: 999px;
  background: var(--forest);
  transition: width 0.4s ease;
}
</style>
"""

st.markdown(DESIGN_CSS, unsafe_allow_html=True)

# ── Session state defaults ────────────────────────────────────────────────────

_DEFAULTS = {
    "authenticated":    False,
    "token":            None,
    "user":             {},
    "active_session":   None,
    "page":             "Dashboard",
    "running":          False,
    "frame_history":    [],
    "last_frame":       None,
    "api_ok":           False,
    "error_msg":        "",
    "max_capacity":     10,
    "mode":             "simulation",
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── API helpers ───────────────────────────────────────────────────────────────

def _headers() -> dict:
    return {"Authorization": f"Bearer {st.session_state['token']}"}


def _api(method: str, path: str, **kwargs) -> Optional[Any]:
    try:
        resp = requests.request(
            method,
            f"{API_BASE}{path}",
            headers=_headers(),
            timeout=TIMEOUT,
            **kwargs,
        )
        resp.raise_for_status()
        st.session_state["api_ok"]    = True
        st.session_state["error_msg"] = ""
        return resp.json()
    except requests.exceptions.HTTPError as e:
        st.session_state["error_msg"] = f"HTTP {e.response.status_code}: {e.response.text[:100]}"
        return None
    except Exception as exc:
        st.session_state["api_ok"]    = False
        st.session_state["error_msg"] = str(exc)[:100]
        return None


# ── Login page ────────────────────────────────────────────────────────────────

def _render_login() -> None:
    st.markdown(
        """
        <div class="login-container">
          <div class="login-logo">🏢</div>
          <div class="login-title">SmartSpace Analytics</div>
          <div class="login-subtitle">Sign in to your workspace</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Centre the form
    _, col, _ = st.columns([1, 1.4, 1])
    with col:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="admin")
            password = st.text_input("Password", type="password", placeholder="••••••••")
            submitted = st.form_submit_button("Sign in", use_container_width=True)

        if submitted:
            try:
                resp = requests.post(
                    f"{API_BASE}/api/auth/login",
                    json={"username": username, "password": password},
                    timeout=TIMEOUT,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state["token"]         = data["access_token"]
                    st.session_state["user"]          = data
                    st.session_state["authenticated"] = True
                    st.rerun()
                else:
                    st.error("Invalid credentials. Please try again.")
            except Exception:
                st.error(f"Cannot reach API at {API_BASE}. Is the backend running?")

    st.markdown(
        """
        <div style="text-align:center; margin-top:1.5rem; font-size:0.75rem; color:var(--text-muted);">
          Default: admin / smartspace2024
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── Sidebar ───────────────────────────────────────────────────────────────────

def _render_sidebar() -> None:
    with st.sidebar:
        # Brand header
        user = st.session_state["user"]
        role = user.get("role", "viewer")
        st.markdown(
            f"""
            <div class="sidebar-brand">
              <div class="brand-name">🏢 SmartSpace</div>
              <div class="brand-tag">ANALYTICS PLATFORM</div>
              <div style="margin-top:0.6rem; font-size:0.78rem; color:var(--text-secondary);">
                {user.get('username','—')} &middot;
                <span style="text-transform:capitalize">{role}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Navigation
        pages = [
            ("📊", "Dashboard"),
            ("📈", "Analytics"),
            ("🔔", "Alerts"),
            ("📋", "Reports"),
            ("🤖", "ML Pipeline"),
        ]
        if role == "admin":
            pages.append(("👥", "Users"))
        pages.append(("⚙", "Settings"))

        st.markdown("<div style='padding: 0 0.25rem;'>", unsafe_allow_html=True)
        for icon, page in pages:
            active_cls = "active" if st.session_state["page"] == page else ""
            if st.button(
                f"{icon}  {page}",
                key=f"nav_{page}",
                use_container_width=True,
                type="secondary" if st.session_state["page"] != page else "primary",
            ):
                st.session_state["page"] = page
                st.session_state["running"] = False
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

        st.divider()

        # API status
        api_ok = st.session_state["api_ok"]
        dot_cls = "dot-green" if api_ok else "dot-red"
        status_txt = "Connected" if api_ok else "Disconnected"
        st.markdown(
            f"""
            <div style="padding: 0 0.5rem; font-size:0.75rem; color:var(--text-secondary);">
              <span class="status-dot {dot_cls}"></span>{status_txt} · {API_BASE}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.session_state["error_msg"]:
            st.markdown(
                f'<div style="padding:0 0.5rem; font-size:0.68rem; color:var(--danger); '
                f'margin-top:4px; word-break:break-word;">'
                f'{st.session_state["error_msg"][:80]}</div>',
                unsafe_allow_html=True,
            )

        st.divider()

        if st.button("Sign out", use_container_width=True, type="secondary"):
            for k in _DEFAULTS:
                st.session_state[k] = _DEFAULTS[k]
            st.rerun()


# ── Shared utilities ──────────────────────────────────────────────────────────

def _posture_badge(state: str) -> str:
    cls = {"Good": "badge-good", "Slouched": "badge-slouch", "Absent": "badge-absent"}.get(
        state, "badge-info"
    )
    dots = {"Good": "●", "Slouched": "●", "Absent": "●"}.get(state, "●")
    return f'<span class="badge {cls}">{dots} {state}</span>'


def _kpi_card(label: str, value: str, delta: str = "", accent: str = "blue") -> str:
    return f"""
    <div class="kpi-card accent-{accent}">
      <div class="kpi-label">{label}</div>
      <div class="kpi-value">{value}</div>
      {'<div class="kpi-delta">' + delta + '</div>' if delta else ''}
    </div>
    """


def _section_label(text: str) -> None:
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


# ── Dashboard page ────────────────────────────────────────────────────────────

def _page_dashboard() -> None:
    st.markdown('<div class="page-title">Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Real-time space occupancy and wellbeing monitoring</div>', unsafe_allow_html=True)

    # Controls row
    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, _ = st.columns([1.4, 1, 1, 1, 3])
    with ctrl_col1:
        mode = st.selectbox(
            "Mode",
            ["simulation", "camera"],
            index=0 if st.session_state["mode"] == "simulation" else 1,
            label_visibility="collapsed",
            key="dash_mode",
        )
        st.session_state["mode"] = mode

    with ctrl_col2:
        cap = st.number_input(
            "Max capacity",
            min_value=1, max_value=100,
            value=st.session_state["max_capacity"],
            label_visibility="collapsed",
        )
        st.session_state["max_capacity"] = cap

    with ctrl_col3:
        if not st.session_state["running"]:
            if st.button("▶ Start", type="primary", use_container_width=True):
                _ensure_session()
                st.session_state["running"] = True
                st.rerun()
        else:
            if st.button("⏸ Pause", use_container_width=True):
                st.session_state["running"] = False

    with ctrl_col4:
        if st.button("↺ Reset", use_container_width=True):
            st.session_state["frame_history"] = []
            st.session_state["last_frame"]    = None
            st.session_state["running"]       = False

    st.markdown("<div style='height:0.75rem'/>", unsafe_allow_html=True)

    # ── KPI row ──
    kpi_cols = st.columns(4, gap="small")
    frame    = st.session_state["last_frame"]

    occ      = frame["occupancy"]        if frame else 0
    cap_val  = frame["max_capacity"]     if frame else st.session_state["max_capacity"]
    posture  = frame["posture_state"]    if frame else "—"
    p_score  = frame["posture_score"]    if frame else 0
    engage   = frame["engagement_score"] if frame else 0.0
    fps      = frame["telemetry"]["fps"] if frame else 0.0
    overcap  = frame.get("overcapacity", False) if frame else False

    occ_accent = "red" if overcap else ("amber" if occ / max(cap_val, 1) > 0.8 else "green")

    with kpi_cols[0]:
        st.markdown(_kpi_card(
            "Live Occupancy",
            f"{occ} <span style='font-size:1rem;font-weight:400;color:var(--text-secondary)'>/ {cap_val}</span>",
            f"{'⚠ Overcapacity' if overcap else f'{round(occ/max(cap_val,1)*100)}% utilized'}",
            occ_accent,
        ), unsafe_allow_html=True)

    with kpi_cols[1]:
        badge = _posture_badge(posture) if frame else "—"
        st.markdown(_kpi_card(
            "Posture",
            badge if frame else "—",
            f"Score: {p_score}/100",
            "green" if posture == "Good" else ("amber" if posture == "Slouched" else "red"),
        ), unsafe_allow_html=True)

    with kpi_cols[2]:
        st.markdown(_kpi_card(
            "Focus Index",
            f"{engage:.0f}%",
            "Engagement score (EMA)",
            "green" if engage >= 65 else ("amber" if engage >= 40 else "red"),
        ), unsafe_allow_html=True)

    with kpi_cols[3]:
        st.markdown(_kpi_card(
            "Inference FPS",
            f"{fps:.1f}",
            f"Mode: {'Camera' if st.session_state['mode']=='camera' else 'Simulation'}",
            "blue",
        ), unsafe_allow_html=True)

    st.markdown("<div style='height:0.5rem'/>", unsafe_allow_html=True)

    # ── Main content row ──
    left, right = st.columns([1.05, 0.95], gap="medium")

    with left:
        _section_label("Occupancy & Engagement Trend")
        chart_ph = st.empty()

        history = st.session_state["frame_history"]
        if history:
            df = pd.DataFrame(history[-200:])
            df["Time"] = pd.to_datetime(df["timestamp"])
            chart_df = df.set_index("Time")[["occupancy", "engagement_score"]].rename(
                columns={"occupancy": "Occupancy", "engagement_score": "Engagement %"}
            )
            chart_ph.line_chart(
                chart_df, use_container_width=True, height=220,
                color=["#355E3B", "#A3B18A"],
            )
        else:
            chart_ph.markdown(
                '<div style="height:220px;display:flex;align-items:center;justify-content:center;'
                'background:var(--white);border:1px solid var(--border);border-radius:var(--radius);'
                'color:var(--text-muted);font-size:0.82rem;">Start monitoring to see data</div>',
                unsafe_allow_html=True,
            )

    with right:
        _section_label("Posture Distribution")
        if history:
            df_p  = pd.DataFrame(history[-200:])
            dist  = df_p["posture_state"].value_counts()
            total = max(dist.sum(), 1)

            for state, color, bg in [
                ("Good",     "#355E3B", "#DCFCE7"),
                ("Slouched", "#92400E", "#FEF3C7"),
                ("Absent",   "#991B1B", "#FEE2E2"),
            ]:
                count = dist.get(state, 0)
                pct   = round(count / total * 100, 1)
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;
                                margin-bottom:0.5rem;padding:0.6rem 0.9rem;
                                background:var(--white);border:1px solid var(--border);
                                border-radius:var(--radius-sm);">
                      <span style="font-size:0.82rem;font-weight:500;">{state}</span>
                      <div style="display:flex;align-items:center;gap:0.6rem;">
                        <div style="width:80px;height:6px;background:var(--surface);
                                    border-radius:999px;overflow:hidden;">
                          <div style="width:{pct}%;height:6px;background:{color};
                                      border-radius:999px;"></div>
                        </div>
                        <span style="font-size:0.78rem;color:var(--text-secondary);
                                     font-family:var(--font-mono);width:40px;text-align:right;">
                          {pct}%
                        </span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                '<div style="color:var(--text-muted);font-size:0.82rem;padding:1rem 0;">No data yet.</div>',
                unsafe_allow_html=True,
            )

        _section_label("System Telemetry")
        if frame:
            telem = frame.get("telemetry", {})
            cols2 = st.columns(2)
            with cols2[0]:
                st.metric("Latency", f"{telem.get('inference_latency_ms',0):.1f} ms")
            with cols2[1]:
                st.metric("CPU", f"{telem.get('cpu_pct',0):.0f}%")
            cols3 = st.columns(2)
            with cols3[0]:
                st.metric("Memory", f"{telem.get('memory_pct',0):.0f}%")
            with cols3[1]:
                st.metric("Uptime", f"{int(telem.get('uptime_seconds',0))} s")

    # ── Polling loop ──
    if st.session_state["running"]:
        session = st.session_state.get("active_session")
        if not session:
            st.warning("No active session. Start a session first.")
            st.session_state["running"] = False
            return

        result = _api("POST", "/api/frames/process", json={
            "session_id": session["id"],
            "mode":        st.session_state["mode"],
            "max_capacity": st.session_state["max_capacity"],
        })

        if result:
            flat = {
                "timestamp":        result["captured_at"],
                "frame_seq":        result["frame_seq"],
                "occupancy":        result["occupancy"],
                "max_capacity":     result["max_capacity"],
                "overcapacity":     result["overcapacity"],
                "posture_state":    result["posture_state"],
                "posture_score":    result["posture_score"],
                "engagement_score": result["engagement_score"],
                "telemetry":        result["telemetry"],
            }
            st.session_state["last_frame"] = result
            st.session_state["frame_history"].append(flat)
            if len(st.session_state["frame_history"]) > 3000:
                st.session_state["frame_history"] = st.session_state["frame_history"][-3000:]

        time.sleep(POLL_SECS)
        st.rerun()


# ── Analytics page ────────────────────────────────────────────────────────────

def _page_analytics() -> None:
    st.markdown('<div class="page-title">Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Occupancy trends, posture analysis, and peak-hour insights</div>', unsafe_allow_html=True)

    hours = st.select_slider(
        "Time window",
        options=[1, 4, 8, 24, 48, 72, 168],
        value=24,
        format_func=lambda x: f"Last {x}h" if x < 168 else "Last 7 days",
    )

    summary = _api("GET", f"/api/analytics/summary?hours={hours}")
    occ_data = _api("GET", f"/api/analytics/occupancy?hours={hours}&limit=500")
    eng_data = _api("GET", f"/api/analytics/engagement?hours={hours}&limit=500")
    posture_data = _api("GET", f"/api/analytics/posture-distribution?hours={hours}")

    if summary:
        _section_label("Summary Metrics")
        m_cols = st.columns(4, gap="small")
        with m_cols[0]: st.metric("Avg Occupancy", f"{summary.get('avg_occupancy',0):.1f}")
        with m_cols[1]: st.metric("Peak Occupancy", summary.get("max_occupancy", 0))
        with m_cols[2]: st.metric("Avg Engagement", f"{summary.get('avg_engagement',0):.1f}%")
        with m_cols[3]: st.metric("Overcapacity Events", summary.get("overcapacity_events", 0))

    st.markdown("<div style='height:0.5rem'/>", unsafe_allow_html=True)
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        _section_label("Occupancy Over Time")
        if occ_data:
            df = pd.DataFrame(occ_data)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.set_index("timestamp")[["occupancy", "utilization_pct"]]
            st.line_chart(df, height=240, color=["#355E3B", "#A3B18A"])
        else:
            st.info("No occupancy data for this period.")

    with c2:
        _section_label("Engagement Score Over Time")
        if eng_data:
            df = pd.DataFrame(eng_data)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = df.set_index("timestamp")[["engagement_score"]]
            st.line_chart(df, height=240, color=["#6F4E37"])
        else:
            st.info("No engagement data for this period.")

    st.markdown("<div style='height:0.5rem'/>", unsafe_allow_html=True)
    _section_label("Posture Distribution")
    if posture_data:
        dist = posture_data.get("distribution", {})
        pcts = posture_data.get("percentages", {})
        if dist:
            df_p = pd.DataFrame([
                {"Posture": k, "Count": v, "Percentage": pcts.get(k, 0)}
                for k, v in dist.items()
            ])
            st.bar_chart(
                df_p.set_index("Posture")["Count"],
                color="#355E3B", height=200,
            )

    _section_label("Daily Summary")
    daily = _api("GET", "/api/analytics/daily-summary")
    if daily and daily.get("total_frames"):
        d_cols = st.columns(4, gap="small")
        with d_cols[0]: st.metric("Avg Occupancy", f"{daily['avg_occupancy']:.1f}")
        with d_cols[1]: st.metric("Good Posture", f"{daily['good_posture_pct']:.0f}%")
        with d_cols[2]: st.metric("Avg Engagement", f"{daily['avg_engagement']:.1f}%")
        with d_cols[3]: st.metric("Overcapacity Events", daily["overcapacity_events"])
    else:
        st.info("No data for today yet.")


# ── Alerts page ───────────────────────────────────────────────────────────────

def _page_alerts() -> None:
    st.markdown('<div class="page-title">Alerts</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Rule-engine generated alerts and incident log</div>', unsafe_allow_html=True)

    counts  = _api("GET", "/api/alerts/counts")
    alerts  = _api("GET", "/api/alerts/?limit=100")

    if counts:
        a_cols = st.columns(3, gap="small")
        with a_cols[0]: st.metric("Total Alerts", counts.get("total", 0))
        with a_cols[1]: st.metric("Open", counts.get("open", 0))
        with a_cols[2]: st.metric("Critical", counts.get("critical", 0))

    st.markdown("<div style='height:0.5rem'/>", unsafe_allow_html=True)

    col_filter, col_toggle, _ = st.columns([1, 1, 4])
    with col_filter:
        severity_filter = st.selectbox("Severity", ["All", "critical", "warning", "info"], label_visibility="collapsed")
    with col_toggle:
        unresolved_only = st.checkbox("Unresolved only", value=False)

    if unresolved_only:
        alerts = _api("GET", "/api/alerts/?unresolved_only=true&limit=100")

    _section_label("Alert Log")

    severity_icon = {"critical": "🔴", "warning": "🟡", "info": "🔵"}

    if alerts:
        filtered = [
            a for a in alerts
            if severity_filter == "All" or a["severity"] == severity_filter
        ]
        if not filtered:
            st.info("No alerts match the current filter.")
        for alert in filtered:
            icon = severity_icon.get(alert["severity"], "⚪")
            ts   = datetime.fromisoformat(alert["triggered_at"].replace("Z", "+00:00")).strftime("%b %d, %H:%M")
            ack  = "✓ Ack" if alert["acknowledged"] else ""
            resolved_mark = "✓ Resolved" if alert["resolved"] else ""

            with st.expander(f"{icon}  {alert['alert_type'].replace('_',' ').title()}  —  {ts}  {ack}  {resolved_mark}"):
                st.write(alert["message"])
                if alert.get("context"):
                    st.json(alert["context"])
                act_col1, act_col2, _ = st.columns([1, 1, 5])
                with act_col1:
                    if not alert["acknowledged"] and st.button("Acknowledge", key=f"ack_{alert['id']}"):
                        _api("PATCH", f"/api/alerts/{alert['id']}/acknowledge",
                             json={"acknowledged": True})
                        st.rerun()
                with act_col2:
                    if not alert["resolved"] and st.button("Resolve", key=f"res_{alert['id']}"):
                        _api("PATCH", f"/api/alerts/{alert['id']}/resolve")
                        st.rerun()
    else:
        st.info("No alerts generated yet.")


# ── Reports page ──────────────────────────────────────────────────────────────

def _page_reports() -> None:
    st.markdown('<div class="page-title">Reports</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Export occupancy and analytics data in multiple formats</div>', unsafe_allow_html=True)

    r_col1, r_col2, _ = st.columns([1.2, 1.2, 3])
    with r_col1:
        fmt   = st.selectbox("Format", ["csv", "excel", "pdf"])
    with r_col2:
        hours = st.selectbox("Period", [1, 4, 8, 24, 72, 168], format_func=lambda x: f"Last {x}h")

    _section_label("Download Report")

    try:
        report_resp = requests.get(
            f"{API_BASE}/api/reports/export/{fmt}",
            headers=_headers(),
            params={"hours": hours},
            timeout=15,
        )
        if report_resp.status_code == 200:
            mime_map = {
                "csv":   "text/csv",
                "excel": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "pdf":   "application/pdf",
            }
            ext_map = {"csv": "csv", "excel": "xlsx", "pdf": "pdf"}
            fname   = f"smartspace_{datetime.now().strftime('%Y%m%d_%H%M')}.{ext_map[fmt]}"
            st.download_button(
                label=f"⬇  Download {fmt.upper()} Report",
                data=report_resp.content,
                file_name=fname,
                mime=mime_map[fmt],
                use_container_width=False,
            )
            st.success(f"Report ready — {len(report_resp.content):,} bytes")
        else:
            st.error(f"Report generation failed: {report_resp.status_code}")
    except Exception as exc:
        st.error(f"Could not generate report: {exc}")

    # History table from local frame_history
    _section_label("Current Session Data")
    history = st.session_state["frame_history"]
    if history:
        df = pd.DataFrame(history)
        display_cols = [c for c in [
            "frame_seq", "timestamp", "occupancy", "posture_state",
            "posture_score", "engagement_score", "overcapacity",
        ] if c in df.columns]
        st.dataframe(df[display_cols].tail(100).sort_values(
            "frame_seq" if "frame_seq" in df.columns else df.columns[0],
            ascending=False,
        ), use_container_width=True, hide_index=True)
    else:
        st.info("No session data collected yet.")


# ── ML Pipeline page ──────────────────────────────────────────────────────────

def _page_ml() -> None:
    st.markdown('<div class="page-title">ML Pipeline</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Experiment tracking, model training, and performance metrics</div>', unsafe_allow_html=True)

    model_status = _api("GET", "/api/ml/models/status")

    _section_label("Model Registry")
    if model_status:
        for model_name, status in model_status.items():
            s_col1, s_col2, s_col3 = st.columns([2, 1, 2])
            with s_col1:
                st.write(f"**{model_name.replace('_', ' ').title()}**")
            with s_col2:
                if status.get("loaded"):
                    st.success("Loaded", icon="✓")
                elif status.get("version_count", 0) > 0:
                    st.warning("Saved", icon="💾")
                else:
                    st.info("Not trained", icon="○")
            with s_col3:
                st.caption(f"Versions: {status.get('version_count', 0)}")

    st.markdown("<div style='height:0.5rem'/>", unsafe_allow_html=True)
    _section_label("Train a Model")

    with st.form("train_form"):
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            exp_name = st.text_input("Experiment name", placeholder="Posture Classifier v1")
            model_type = st.selectbox("Model type", [
                "posture_classifier",
                "engagement_predictor",
                "occupancy_forecaster",
                "anomaly_detector",
            ])
        with t_col2:
            n_estimators  = st.number_input("n_estimators", 50, 500, 100)
            learning_rate = st.number_input("learning_rate", 0.01, 0.5, 0.05, step=0.01)
            notes         = st.text_area("Notes", height=80)

        submitted = st.form_submit_button("🚀 Start Training", type="primary")

    if submitted and exp_name:
        result = _api("POST", "/api/ml/experiments", json={
            "name":       exp_name,
            "model_type": model_type,
            "version":    "1.0.0",
            "hyperparams": {
                "n_estimators":  int(n_estimators),
                "learning_rate": float(learning_rate),
            },
            "notes": notes,
        })
        if result:
            st.success(f"Training started — Experiment ID: {result['id']}")
        else:
            st.error("Failed to start training.")

    _section_label("Experiment History")
    experiments = _api("GET", "/api/ml/experiments?limit=20")
    if experiments:
        df_exp = pd.DataFrame([{
            "Name":       e["name"],
            "Model":      e["model_type"],
            "Version":    e["version"],
            "Status":     e["status"],
            "Created":    e["created_at"][:16],
            "Metrics":    str(e.get("metrics") or {}),
        } for e in experiments])
        st.dataframe(df_exp, use_container_width=True, hide_index=True)
    else:
        st.info("No experiments yet.")


# ── Users page ────────────────────────────────────────────────────────────────

def _page_users() -> None:
    st.markdown('<div class="page-title">User Management</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Manage user accounts and role-based access</div>', unsafe_allow_html=True)

    users = _api("GET", "/api/users/?limit=50")

    _section_label("Active Users")
    if users:
        df_u = pd.DataFrame([{
            "Username":   u["username"],
            "Email":      u["email"],
            "Full Name":  u.get("full_name") or "—",
            "Role":       u["role"].capitalize(),
            "Active":     "✓" if u["is_active"] else "✗",
            "Last Login": u["last_login"][:16] if u.get("last_login") else "Never",
            "Created":    u["created_at"][:10],
        } for u in users])
        st.dataframe(df_u, use_container_width=True, hide_index=True)
    else:
        st.info("No users found.")

    _section_label("Create User")
    with st.form("create_user_form"):
        u_col1, u_col2 = st.columns(2)
        with u_col1:
            new_username  = st.text_input("Username")
            new_email     = st.text_input("Email")
            new_full_name = st.text_input("Full name (optional)")
        with u_col2:
            new_password  = st.text_input("Password", type="password")
            new_role      = st.selectbox("Role", ["viewer", "analyst", "admin"])

        if st.form_submit_button("Create user", type="primary"):
            if new_username and new_email and new_password:
                result = _api("POST", "/api/users/", json={
                    "username":  new_username,
                    "email":     new_email,
                    "password":  new_password,
                    "full_name": new_full_name or None,
                    "role":      new_role,
                })
                if result:
                    st.success(f"User '{new_username}' created.")
                    st.rerun()
            else:
                st.error("Username, email, and password are required.")


# ── Settings page ─────────────────────────────────────────────────────────────

def _page_settings() -> None:
    st.markdown('<div class="page-title">Settings</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-subtitle">Platform configuration and session management</div>', unsafe_allow_html=True)

    _section_label("Current Session")
    session = st.session_state.get("active_session")
    if session:
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1: st.metric("Session ID", session["id"][:8] + "…")
        with s_col2: st.metric("Mode", session["mode"].capitalize())
        with s_col3: st.metric("Max Capacity", session["max_capacity"])

        if st.button("End current session"):
            _api("PATCH", f"/api/sessions/{session['id']}/end")
            st.session_state["active_session"] = None
            st.session_state["running"]        = False
            st.success("Session ended.")
            st.rerun()
    else:
        st.info("No active session.")

    _section_label("Create New Session")
    with st.form("new_session"):
        ns_col1, ns_col2 = st.columns(2)
        with ns_col1:
            ns_mode = st.selectbox("Mode", ["simulation", "camera"])
            ns_cap  = st.number_input("Max capacity", 1, 100, 10)
        with ns_col2:
            ns_notes = st.text_area("Notes", height=80)
        if st.form_submit_button("Create session", type="primary"):
            result = _api("POST", "/api/sessions/", json={
                "mode":         ns_mode,
                "max_capacity": ns_cap,
                "notes":        ns_notes or None,
            })
            if result:
                st.session_state["active_session"] = result
                st.success(f"Session created: {result['id'][:8]}…")
                st.rerun()

    _section_label("Recent Sessions")
    sessions_list = _api("GET", "/api/sessions/?limit=10")
    if sessions_list:
        df_s = pd.DataFrame([{
            "ID":       s["id"][:8] + "…",
            "Mode":     s["mode"],
            "Max Cap":  s["max_capacity"],
            "Frames":   s["total_frames"],
            "Started":  s["started_at"][:16],
            "Ended":    s["ended_at"][:16] if s.get("ended_at") else "Active",
        } for s in sessions_list])
        st.dataframe(df_s, use_container_width=True, hide_index=True)

    _section_label("API Information")
    health = None
    try:
        r = requests.get(f"{API_BASE}/api/health", timeout=3)
        health = r.json()
    except Exception:
        pass
    if health:
        st.json(health)
    else:
        st.warning(f"API unreachable at {API_BASE}")


# ── Session auto-create ───────────────────────────────────────────────────────

def _ensure_session() -> None:
    if st.session_state.get("active_session"):
        return
    result = _api("POST", "/api/sessions/", json={
        "mode":         st.session_state["mode"],
        "max_capacity": st.session_state["max_capacity"],
        "notes":        "Auto-created from dashboard",
    })
    if result:
        st.session_state["active_session"] = result


# ── Main router ───────────────────────────────────────────────────────────────

def main() -> None:
    if not st.session_state["authenticated"]:
        _render_login()
        return

    _render_sidebar()

    page = st.session_state["page"]
    if page == "Dashboard":
        _page_dashboard()
    elif page == "Analytics":
        _page_analytics()
    elif page == "Alerts":
        _page_alerts()
    elif page == "Reports":
        _page_reports()
    elif page == "ML Pipeline":
        _page_ml()
    elif page == "Users":
        _page_users()
    elif page == "Settings":
        _page_settings()


if __name__ == "__main__":
    main()
