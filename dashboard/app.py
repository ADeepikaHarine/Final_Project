#!/usr/bin/env python3
"""
Dashboard — Unified City Health Monitor
Part of Small City Edge Security Analytics (macOS Native)

Streamlit app running on localhost:8080.
Reads shared/alerts.json, shared/anomalies.json, and shield_status.json.
Shows real-time city health, alert feed, anomaly timeline, and firewall blocks.
"""

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ─── Config ───────────────────────────────────────────────────────────────────
SHARED_DIR = Path(__file__).parent.parent / "shared"
ALERTS_FILE = SHARED_DIR / "alerts.json"
ANOMALIES_FILE = SHARED_DIR / "anomalies.json"
SHIELD_STATUS_FILE = SHARED_DIR / "shield_status.json"
SENTRY_STATUS_FILE = SHARED_DIR / "sentry_status.json"
ANALYST_STATUS_FILE = SHARED_DIR / "analyst_status.json"

st.set_page_config(
    page_title="City Security Hub",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.main { background: #0a0e1a; color: #e2e8f0; }

.metric-card {
    background: linear-gradient(135deg, #1a2035 0%, #0f1729 100%);
    border: 1px solid #2d3748;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}

.status-healthy {
    color: #48bb78;
    font-size: 2.4rem;
    font-weight: 700;
    text-shadow: 0 0 20px rgba(72,187,120,0.5);
}
.status-warning {
    color: #f6ad55;
    font-size: 2.4rem;
    font-weight: 700;
    text-shadow: 0 0 20px rgba(246,173,85,0.5);
}
.status-critical {
    color: #fc5c7d;
    font-size: 2.4rem;
    font-weight: 700;
    text-shadow: 0 0 20px rgba(252,92,125,0.5);
    animation: pulse 1s infinite;
}

@keyframes pulse {
    0% { opacity: 1; } 50% { opacity: 0.6; } 100% { opacity: 1; }
}

.service-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    margin: 2px;
}
.badge-online { background: #1a4731; color: #48bb78; border: 1px solid #48bb78; }
.badge-offline { background: #4a1728; color: #fc5c7d; border: 1px solid #fc5c7d; }

.alert-row-critical { background: rgba(252,92,125,0.08); border-left: 3px solid #fc5c7d; }
.alert-row-high     { background: rgba(246,173,85,0.08);  border-left: 3px solid #f6ad55; }
.alert-row-medium   { background: rgba(66,153,225,0.08);  border-left: 3px solid #4299e1; }

.block-item {
    background: linear-gradient(90deg, rgba(252,92,125,0.1) 0%, rgba(26,32,53,0) 100%);
    border-left: 3px solid #fc5c7d;
    padding: 8px 16px;
    border-radius: 4px;
    margin: 4px 0;
    font-family: monospace;
    font-size: 0.9rem;
}

stMetric { background: #1a2035 !important; }
</style>
""", unsafe_allow_html=True)


# ─── Data Loaders ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=5)
def load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, IOError):
        return None


def pfctl_blocked_ips() -> list[str]:
    # Always prefer shield_status.json first (no root required for dashboard)
    status = load_json(SHIELD_STATUS_FILE)
    if status and status.get("active_blocks"):
        return status.get("active_blocks", [])
    # Secondary: try pfctl directly (only works if dashboard runs as root)
    try:
        result = subprocess.run(
            ["pfctl", "-t", "edgesecurity_blacklist", "-T", "show"],
            capture_output=True, text=True, timeout=3
        )
        if result.returncode == 0 and result.stdout.strip():
            return [ln.strip() for ln in result.stdout.splitlines() if ln.strip()]
    except Exception:
        pass
    return []


def city_health_status(anomalies: list, blocked_ips: list) -> tuple[str, str, str]:
    """Returns (label, css_class, emoji)."""
    if not anomalies:
        return "CITY HEALTHY", "status-healthy", "🟢"
    latest = anomalies[-1] if anomalies else {}
    score = latest.get("anomaly_score", 0.0)
    is_anomaly = latest.get("is_anomaly", False)

    if len(blocked_ips) > 0 or (is_anomaly and score > 0.85):
        return "THREAT ACTIVE", "status-critical", "🔴"
    elif is_anomaly or score > 0.5:
        return "ANOMALY DETECTED", "status-warning", "🟡"
    return "CITY HEALTHY", "status-healthy", "🟢"


# ─── Service Status Badges ────────────────────────────────────────────────────
def service_badge(name: str, status_file: Path) -> str:
    s = load_json(status_file)
    if s and s.get("status") == "running":
        try:
            ts = datetime.fromisoformat(s["timestamp"].replace("Z", "+00:00"))
            age = (datetime.now(timezone.utc) - ts).total_seconds()
            online = age < 60
        except Exception:
            online = False
    else:
        online = False
    cls = "badge-online" if online else "badge-offline"
    icon = "●" if online else "○"
    return f'<span class="service-badge {cls}">{icon} {name}</span>'


# ─── Main Render ──────────────────────────────────────────────────────────────
def render():
    alerts = load_json(ALERTS_FILE) or []
    anomalies = load_json(ANOMALIES_FILE) or []
    blocked_ips = pfctl_blocked_ips()

    health_label, health_cls, health_emoji = city_health_status(anomalies, blocked_ips)

    # ── Header ────────────────────────────────────────────────────────────────
    col_title, col_time = st.columns([3, 1])
    with col_title:
        st.markdown("# 🏙️ Small City Edge Security Hub")
        sentry_badge = service_badge("Sentry", SENTRY_STATUS_FILE)
        analyst_badge = service_badge("Analyst", ANALYST_STATUS_FILE)
        shield_badge = service_badge("Shield", SHIELD_STATUS_FILE)
        st.markdown(
            f'**Services:** {sentry_badge} {analyst_badge} {shield_badge}',
            unsafe_allow_html=True
        )
    with col_time:
        st.markdown(
            f"<div style='text-align:right;color:#718096;padding-top:16px;'>"
            f"🕐 {datetime.now().strftime('%H:%M:%S')}<br>"
            f"<small>Auto-refresh: 5s</small></div>",
            unsafe_allow_html=True
        )

    st.markdown("---")

    # ── City Health Status ─────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        latest_score = anomalies[-1]["anomaly_score"] if anomalies else 0.0
        st.markdown(
            f'<div class="metric-card">'
            f'<div style="color:#a0aec0;font-size:0.8rem;margin-bottom:8px;">CITY STATUS</div>'
            f'<div class="{health_cls}">{health_emoji} {health_label}</div>'
            f'</div>',
            unsafe_allow_html=True
        )
    with c2:
        st.metric("🔴 Active Blocks", len(blocked_ips), help="IPs currently blocked by pfctl")
    with c3:
        st.metric("⚠️ Total Alerts", len(alerts), help="Cumulative alerts from Sentry")
    with c4:
        st.metric("🧠 Anomaly Score", f"{latest_score:.2%}", help="Latest AI score (0=normal, 1=critical)")

    st.markdown("---")

    # ── Anomaly Timeline + Firewall Blocks ────────────────────────────────────
    col_chart, col_blocks = st.columns([2, 1])

    with col_chart:
        st.subheader("🧠 AI Anomaly Score Timeline")
        if anomalies:
            df_a = pd.DataFrame([
                {
                    "Time": datetime.fromisoformat(a["timestamp"].replace("Z", "+00:00")).strftime("%H:%M:%S"),
                    "Score": a["anomaly_score"],
                    "Anomaly": "⚠️ Anomaly" if a["is_anomaly"] else "✅ Normal",
                }
                for a in anomalies[-60:]
            ])
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_a["Time"],
                y=df_a["Score"],
                fill="tozeroy",
                fillcolor="rgba(66,153,225,0.15)",
                line=dict(color="#4299e1", width=2),
                name="Anomaly Score",
                hovertemplate="<b>%{x}</b><br>Score: %{y:.2%}<extra></extra>",
            ))
            # Threshold line
            fig.add_hline(
                y=0.72, line_dash="dash", line_color="#f6ad55",
                annotation_text="Threshold (72%)", annotation_position="top right"
            )
            # Mark anomaly points
            anomaly_pts = df_a[df_a["Anomaly"] == "⚠️ Anomaly"]
            if not anomaly_pts.empty:
                fig.add_trace(go.Scatter(
                    x=anomaly_pts["Time"], y=anomaly_pts["Score"],
                    mode="markers",
                    marker=dict(color="#fc5c7d", size=10, symbol="diamond"),
                    name="Anomaly",
                ))
            fig.update_layout(
                paper_bgcolor="#0f1729",
                plot_bgcolor="#0f1729",
                font=dict(color="#e2e8f0"),
                xaxis=dict(showgrid=False, color="#4a5568"),
                yaxis=dict(showgrid=True, gridcolor="#2d3748", range=[0, 1], tickformat=".0%"),
                legend=dict(bgcolor="rgba(0,0,0,0)"),
                margin=dict(l=0, r=0, t=20, b=0),
                height=260,
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No anomaly data yet. Waiting for Analyst…")

    with col_blocks:
        st.subheader("🔥 Active Firewall Blocks")
        if blocked_ips:
            for ip in blocked_ips:
                st.markdown(f'<div class="block-item">🚫 {ip}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div style="color:#48bb78;padding:20px;text-align:center;">✅ No IPs currently blocked</div>',
                unsafe_allow_html=True
            )

    st.markdown("---")

    # ── Live Alert Feed ────────────────────────────────────────────────────────
    st.subheader("🚨 Live Alert Feed")
    if alerts:
        recent_alerts = sorted(alerts, key=lambda a: a.get("timestamp", ""), reverse=True)[:50]
        df_alerts = pd.DataFrame([
            {
                "Time": a.get("timestamp", "")[-12:-5] if len(a.get("timestamp", "")) > 12 else a.get("timestamp", ""),
                "Type": a.get("type", "UNKNOWN"),
                "Severity": a.get("severity", "LOW"),
                "Source IP": a.get("src_ip", "—"),
                "Detail": a.get("detail", ""),
            }
            for a in recent_alerts
        ])
        # Color by severity
        def style_severity(val):
            colors = {
                "CRITICAL": "color: #fc5c7d; font-weight: bold",
                "HIGH":     "color: #f6ad55; font-weight: bold",
                "MEDIUM":   "color: #4299e1",
                "LOW":      "color: #a0aec0",
            }
            return colors.get(val, "")

        styled = df_alerts.style.applymap(style_severity, subset=["Severity"])
        st.dataframe(styled, use_container_width=True, height=280)
    else:
        st.info("No alerts yet. Sentry is monitoring…")

    # ── Alert Type Breakdown ───────────────────────────────────────────────────
    if len(alerts) > 5:
        st.markdown("---")
        st.subheader("📊 Alert Type Distribution")
        c_pie, c_sev = st.columns(2)
        from collections import Counter

        with c_pie:
            type_counts = Counter(a.get("type", "UNKNOWN") for a in alerts)
            fig_pie = px.pie(
                names=list(type_counts.keys()),
                values=list(type_counts.values()),
                color_discrete_sequence=["#4299e1", "#f6ad55", "#fc5c7d", "#48bb78"],
                title="By Type",
            )
            fig_pie.update_layout(
                paper_bgcolor="#0f1729", plot_bgcolor="#0f1729",
                font=dict(color="#e2e8f0"), margin=dict(l=0, r=0, t=40, b=0), height=220
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with c_sev:
            sev_counts = Counter(a.get("severity", "LOW") for a in alerts)
            fig_bar = px.bar(
                x=list(sev_counts.keys()),
                y=list(sev_counts.values()),
                color=list(sev_counts.keys()),
                color_discrete_map={
                    "CRITICAL": "#fc5c7d", "HIGH": "#f6ad55",
                    "MEDIUM": "#4299e1", "LOW": "#a0aec0",
                },
                title="By Severity",
            )
            fig_bar.update_layout(
                paper_bgcolor="#0f1729", plot_bgcolor="#0f1729",
                font=dict(color="#e2e8f0"), showlegend=False,
                xaxis=dict(showgrid=False), yaxis=dict(showgrid=True, gridcolor="#2d3748"),
                margin=dict(l=0, r=0, t=40, b=0), height=220,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # ── Auto-refresh ──────────────────────────────────────────────────────────
    time.sleep(5)
    st.rerun()


render()
