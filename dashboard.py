"""
Firewall — SecureWatch Dashboard
Main Streamlit Application

Run with:
    streamlit run dashboard.py

This is the unified visual layer presenting both the network intrusion
detection results and document access security monitoring, including
the correlated incident timeline.

"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sys
import os
import joblib

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from document_simulator import generate_document_logs
from detector import (
    NetworkDetector, DocumentDetector,
    classify_network_severity, correlate_events
)


# ──────────────────────────────────────────────────────────────
# PAGE CONFIG
# ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="SecureWatch | Apex Cybernetics",
    page_icon="🛡️",
    layout="wide",
)

st.markdown("""
<style>
    .main-header {font-size: 2.2rem; font-weight: 700; color: #1F3864;}
    .sub-header {color: #666; font-size: 1.05rem;}
    div[data-testid="stMetricValue"] {font-size: 1.8rem;}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# DATA LOADING (cached so the dashboard stays fast)
# ──────────────────────────────────────────────────────────────

@st.cache_data
def load_document_data():
    """Generates (or loads cached) document access logs."""
    df = generate_document_logs(n_normal=500, n_suspicious=40)
    detector = DocumentDetector(z_threshold=2.5)
    df = detector.detect(df)
    return df


@st.cache_data
def load_network_data():
    """
    Loads pre-processed network data and pre-trained model.
    Falls back to a clear on-screen message if files aren't present yet
    (e.g. before train_model.py has been run).
    """
    try:
        df_clean = pd.read_csv("data/processed/network_clean.csv")
        scaler = joblib.load("models/scaler.pkl")
        features = joblib.load("models/feature_list.pkl")

        detector = NetworkDetector()
        detector.load("models/network_detector.pkl")

        X_scaled = scaler.transform(df_clean[features])
        predictions, scores = detector.predict(X_scaled)

        df_clean['predicted_attack'] = predictions
        df_clean['anomaly_score'] = scores
        df_clean['severity'] = df_clean['anomaly_score'].apply(classify_network_severity)

        # Synthetic timestamps spread across the same window as document logs
        # so the two layers can be correlated for the demo timeline.
        base_time = pd.Timestamp.now() - pd.Timedelta(days=4)
        df_clean['timestamp'] = pd.date_range(
            start=base_time, periods=len(df_clean), freq='30s'
        )

        return df_clean, True
    except FileNotFoundError:
        return None, False


# ──────────────────────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────────────────────

st.markdown('<p class="main-header">🛡️ SecureWatch</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Unified Network Intrusion & Document Security Dashboard '
    '— Apex Cybernetics</p>',
    unsafe_allow_html=True
)
st.divider()


# ──────────────────────────────────────────────────────────────
# LOAD DATA
# ──────────────────────────────────────────────────────────────

doc_df = load_document_data()
net_df, net_loaded = load_network_data()

if not net_loaded:
    st.warning(
        "⚠️ Network model not found. Run `python models/train_model.py` first "
        "to generate the trained model. Showing document layer only for now."
    )


# ──────────────────────────────────────────────────────────────
# TOP-LEVEL METRICS
# ──────────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)

doc_suspicious = doc_df['predicted_suspicious'].sum()
doc_total = len(doc_df)

with col1:
    st.metric("Document Events Monitored", f"{doc_total:,}")
with col2:
    st.metric("Suspicious Document Activity", f"{doc_suspicious:,}",
               delta=f"{doc_suspicious/doc_total*100:.1f}% of traffic",
               delta_color="inverse")

if net_loaded:
    net_attacks = net_df['predicted_attack'].sum()
    net_total = len(net_df)
    with col3:
        st.metric("Network Connections Analysed", f"{net_total:,}")
    with col4:
        st.metric("Network Attacks Detected", f"{net_attacks:,}",
                   delta=f"{net_attacks/net_total*100:.1f}% of traffic",
                   delta_color="inverse")
else:
    with col3:
        st.metric("Network Connections Analysed", "—")
    with col4:
        st.metric("Network Attacks Detected", "—")

st.divider()


# ──────────────────────────────────────────────────────────────
# TWO-COLUMN LAYOUT — NETWORK | DOCUMENT
# ──────────────────────────────────────────────────────────────

net_col, doc_col = st.columns(2)

# ── NETWORK PANEL ──
with net_col:
    st.subheader("🌐 Network Threat Monitor")

    if net_loaded:
        sev_counts = net_df[net_df['predicted_attack'] == 1]['severity'].value_counts()
        fig_sev = px.bar(
            x=sev_counts.index, y=sev_counts.values,
            color=sev_counts.index,
            color_discrete_map={
                'CRITICAL': '#C00000', 'HIGH': '#ED7D31',
                'MEDIUM': '#FFC000', 'LOW': '#70AD47'
            },
            labels={'x': 'Severity', 'y': 'Count'},
            title="Detected Threats by Severity"
        )
        fig_sev.update_layout(showlegend=False, height=320)
        st.plotly_chart(fig_sev, use_container_width=True)

        fig_hist = px.histogram(
            net_df, x='anomaly_score', color='predicted_attack',
            color_discrete_map={0: '#70AD47', 1: '#C00000'},
            nbins=40, title="Anomaly Score Distribution",
            labels={'predicted_attack': 'Attack'}
        )
        fig_hist.update_layout(height=300)
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info("Network model not loaded yet.")

# ── DOCUMENT PANEL ──
with doc_col:
    st.subheader("📁 Document Security Monitor")

    flag_summary = pd.DataFrame({
        'Flag Type': ['Off-Hours Access', 'Bulk Action', 'Large File',
                       'Short Session', 'Sensitive Document'],
        'Count': [
            doc_df['flag_off_hours'].sum(),
            doc_df['flag_bulk_action'].sum(),
            doc_df['flag_large_file'].sum(),
            doc_df['flag_short_session'].sum(),
            doc_df['flag_sensitive_doc'].sum(),
        ]
    })
    fig_flags = px.bar(
        flag_summary, x='Flag Type', y='Count',
        color='Count', color_continuous_scale='Reds',
        title="Risk Indicator Frequency"
    )
    fig_flags.update_layout(height=320, showlegend=False)
    st.plotly_chart(fig_flags, use_container_width=True)

    risk_dist = doc_df['risk_score'].value_counts().sort_index()
    fig_risk = px.bar(
        x=risk_dist.index, y=risk_dist.values,
        labels={'x': 'Risk Score (0-5)', 'y': 'Count'},
        title="Document Event Risk Score Distribution",
        color=risk_dist.index, color_continuous_scale='OrRd'
    )
    fig_risk.update_layout(height=300, showlegend=False)
    st.plotly_chart(fig_risk, use_container_width=True)

st.divider()


# ──────────────────────────────────────────────────────────────
# CORRELATED INCIDENT TIMELINE
# ──────────────────────────────────────────────────────────────

st.subheader("🔗 Correlated Incident Timeline")
st.caption(
    "Links suspicious document activity to network threats occurring "
    "within a 60-minute window — surfacing unified incidents instead of "
    "isolated alerts."
)

if net_loaded:
    correlated = correlate_events(net_df, doc_df, time_window_minutes=60)

    if len(correlated) > 0:
        for _, incident in correlated.iterrows():
            severity = incident['document_severity']
            colour = {
                'CRITICAL': 'red', 'HIGH': 'orange',
                'MEDIUM': 'orange', 'LOW': 'blue'
            }.get(severity, 'blue')

            with st.container(border=True):
                c1, c2 = st.columns([1, 4])
                with c1:
                    st.markdown(f"**:{colour}[{severity}]**")
                    st.caption(incident['document_timestamp'].strftime('%Y-%m-%d %H:%M'))
                with c2:
                    st.write(incident['incident_summary'])
    else:
        st.success("✅ No correlated incidents detected in the current window.")
else:
    st.info("Correlation requires the network model — run training first.")

st.divider()


# ──────────────────────────────────────────────────────────────
# LIVE ALERT FEED — TOP FLAGGED DOCUMENT EVENTS
# ──────────────────────────────────────────────────────────────

st.subheader("🚨 Top Flagged Document Events")

flagged = doc_df[doc_df['predicted_suspicious'] == 1].sort_values(
    'risk_score', ascending=False
).head(15)

display_cols = [
    'timestamp', 'user', 'document', 'action',
    'file_size_mb', 'risk_score'
]
st.dataframe(
    flagged[display_cols].style.background_gradient(
        subset=['risk_score'], cmap='Reds'
    ),
    use_container_width=True,
    hide_index=True,
)

st.divider()
st.caption(
    "SecureWatch — built by Firewall for the Cyber Defence Innovation "
    "Hackathon, York St John University, 22nd June 2026."
)
