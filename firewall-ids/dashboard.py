"""
Firewall — SecureWatch IDS
============================================================
File    : dashboard.py
Owner   : Member 3
Purpose : Streamlit intrusion detection dashboard.

Run with:
    streamlit run dashboard.py
============================================================
"""

import os
import sys

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from detector import (
    NetworkDetector,
    classify_severity,
    SEVERITY_COLOURS,
    SEVERITY_ORDER,
)


# ══════════════════════════════════════════════════════════════
#  PAGE CONFIG
# ══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title='SecureWatch IDS | Firewall',
    page_icon='🛡️',
    layout='wide',
    initial_sidebar_state='collapsed',
)

st.markdown("""
<style>
    .sw-title { font-size:2.5rem; font-weight:800; color:#1F3864; }
    .sw-sub   { font-size:1.05rem; color:#555; margin-top:0; }
    div[data-testid="stMetricValue"] > div { font-size:2rem !important; }
    .block-container { padding-top:1.5rem; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
#  DATA LOADER
# ══════════════════════════════════════════════════════════════

@st.cache_data(show_spinner='Loading model and analysing traffic …')
def load_network_data():
    """
    Loads pre-processed network data and the trained model.
    Returns (dataframe, True) on success, (None, False) if the
    model hasn't been trained yet — dashboard degrades gracefully.
    """
    required = [
        'data/processed/network_clean.csv',
        'models/scaler.pkl',
        'models/network_detector.pkl',
        'models/feature_list.pkl',
    ]
    if not all(os.path.exists(p) for p in required):
        return None, False

    try:
        df       = pd.read_csv('data/processed/network_clean.csv')
        scaler   = joblib.load('models/scaler.pkl')
        features = joblib.load('models/feature_list.pkl')

        detector = NetworkDetector()
        detector.load('models/network_detector.pkl')

        X_scaled             = scaler.transform(df[features])
        preds, scores, sevs  = detector.predict(X_scaled)

        df['predicted_attack'] = preds
        df['anomaly_score']    = scores
        df['severity']         = sevs

        # Synthetic timestamps for the timeline chart
        base = pd.Timestamp.now() - pd.Timedelta(hours=8)
        df['timestamp'] = pd.date_range(
            start=base, periods=len(df), freq='1s'
        )

        return df, True

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, False


# ══════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════

st.markdown('<p class="sw-title">🛡️ SecureWatch IDS</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sw-sub">Network Intrusion Detection Dashboard — '
    '<strong>Team Firewall</strong> &nbsp;|&nbsp; '
    'Cyber Defence Innovation Hackathon 2026 &nbsp;|&nbsp; '
    'York St John University, London</p>',
    unsafe_allow_html=True,
)
st.divider()


# ══════════════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════════════

df, model_loaded = load_network_data()

if not model_loaded:
    st.warning(
        "⚠️  **Model not found.** Run `python models/train_model.py` "
        "to train and save the model, then refresh this page."
    )
    st.stop()


# ══════════════════════════════════════════════════════════════
#  KPI BANNER
# ══════════════════════════════════════════════════════════════

total      = len(df)
attacks    = int(df['predicted_attack'].sum())
benign     = total - attacks
attack_pct = attacks / total * 100
critical_n = int((df['severity'] == 'CRITICAL').sum())
high_n     = int((df['severity'] == 'HIGH').sum())

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric('Flows Analysed',      f"{total:,}")
k2.metric('Attacks Detected',    f"{attacks:,}",
           delta=f"{attack_pct:.1f}% of traffic",
           delta_color='inverse')
k3.metric('Benign Flows',        f"{benign:,}")
k4.metric('Critical Alerts',     f"{critical_n:,}",
           delta_color='inverse')
k5.metric('High Severity Alerts', f"{high_n:,}",
           delta_color='inverse')

st.divider()


# ══════════════════════════════════════════════════════════════
#  ROW 1 — SEVERITY BAR  |  ATTACK TYPE BREAKDOWN
# ══════════════════════════════════════════════════════════════

col1, col2 = st.columns(2, gap='large')

with col1:
    st.subheader('Threats by Severity')

    sev_counts = (
        df[df['predicted_attack'] == 1]['severity']
        .value_counts()
        .reindex(SEVERITY_ORDER)
        .fillna(0)
        .reset_index()
    )
    sev_counts.columns = ['Severity', 'Count']

    fig_sev = px.bar(
        sev_counts, x='Severity', y='Count',
        color='Severity',
        color_discrete_map=SEVERITY_COLOURS,
        text='Count',
        title='Detected Intrusions by Severity Level',
    )
    fig_sev.update_traces(textposition='outside')
    fig_sev.update_layout(
        showlegend=False, height=370,
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(categoryorder='array', categoryarray=SEVERITY_ORDER),
    )
    st.plotly_chart(fig_sev, use_container_width=True)

with col2:
    st.subheader('Attack Type Distribution')

    attack_types = (
        df[df['predicted_attack'] == 1]['Label']
        .value_counts()
        .reset_index()
    )
    attack_types.columns = ['Attack Type', 'Count']

    fig_types = px.pie(
        attack_types, names='Attack Type', values='Count',
        title='Breakdown of Detected Attack Categories',
        hole=0.4,
        color_discrete_sequence=px.colors.sequential.Reds_r,
    )
    fig_types.update_traces(textposition='inside', textinfo='percent+label')
    fig_types.update_layout(height=370, showlegend=True)
    st.plotly_chart(fig_types, use_container_width=True)

st.divider()


# ══════════════════════════════════════════════════════════════
#  ROW 2 — ANOMALY SCORE DISTRIBUTION  |  TRAFFIC TIMELINE
# ══════════════════════════════════════════════════════════════

col3, col4 = st.columns(2, gap='large')

with col3:
    st.subheader('Anomaly Score Distribution')
    st.caption(
        'Lower scores indicate stronger deviation from normal traffic. '
        'The Isolation Forest assigns these scores — anything below 0 '
        'is classified as an attack.'
    )

    fig_hist = px.histogram(
        df, x='anomaly_score',
        color=df['predicted_attack'].map({0: 'Benign', 1: 'Attack'}),
        color_discrete_map={'Benign': '#70AD47', 'Attack': '#C00000'},
        nbins=60,
        barmode='overlay',
        opacity=0.75,
        labels={'color': 'Classification', 'anomaly_score': 'Anomaly Score'},
        title='Distribution of Anomaly Scores Across All Flows',
    )
    fig_hist.add_vline(
        x=0, line_dash='dash', line_color='#333',
        annotation_text='Decision boundary',
        annotation_position='top right',
    )
    fig_hist.update_layout(
        height=370,
        plot_bgcolor='rgba(0,0,0,0)',
        bargap=0.02,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col4:
    st.subheader('Attack Detection Timeline')
    st.caption('Cumulative attack detections over the analysis window.')

    timeline = (
        df[df['predicted_attack'] == 1]
        .set_index('timestamp')
        .resample('5min')['predicted_attack']
        .sum()
        .reset_index()
    )
    timeline.columns = ['Time', 'Attacks']

    fig_time = px.area(
        timeline, x='Time', y='Attacks',
        title='Attacks Detected per 5-Minute Window',
        color_discrete_sequence=['#C00000'],
    )
    fig_time.update_layout(
        height=370,
        plot_bgcolor='rgba(0,0,0,0)',
    )
    st.plotly_chart(fig_time, use_container_width=True)

st.divider()


# ══════════════════════════════════════════════════════════════
#  ROW 3 — FEATURE IMPORTANCE (top features by mean abs value)
# ══════════════════════════════════════════════════════════════

st.subheader('Top Discriminating Features')
st.caption(
    'Features with the largest difference in mean value between '
    'attack and benign flows — these drive the most detections.'
)

features = joblib.load('models/feature_list.pkl')
attack_means = df[df['predicted_attack'] == 1][features].mean()
benign_means = df[df['predicted_attack'] == 0][features].mean()
diff = (attack_means - benign_means).abs().sort_values(ascending=False).head(10)

fig_feat = px.bar(
    x=diff.values,
    y=diff.index,
    orientation='h',
    color=diff.values,
    color_continuous_scale='Reds',
    labels={'x': 'Mean Absolute Difference', 'y': 'Feature'},
    title='Top 10 Features by Attack vs Benign Separation',
)
fig_feat.update_layout(
    height=380,
    yaxis=dict(autorange='reversed'),
    plot_bgcolor='rgba(0,0,0,0)',
    coloraxis_showscale=False,
)
st.plotly_chart(fig_feat, use_container_width=True)

st.divider()


# ══════════════════════════════════════════════════════════════
#  LIVE ALERT FEED — TOP 20 CRITICAL/HIGH FLOWS
# ══════════════════════════════════════════════════════════════

st.subheader('🚨 Live Alert Feed')
st.caption('Top 20 most anomalous flows, sorted by severity score.')

top_alerts = (
    df[df['predicted_attack'] == 1]
    .sort_values('anomaly_score')
    .head(20)
)

display_cols = {
    'timestamp':            'Timestamp',
    'Label':                'Attack Type',
    'severity':             'Severity',
    'anomaly_score':        'Anomaly Score',
    'Flow Duration':        'Flow Duration',
    'Flow Bytes/s':         'Bytes/s',
    'SYN Flag Count':       'SYN Flags',
}

available = {k: v for k, v in display_cols.items() if k in top_alerts.columns}

st.dataframe(
    top_alerts[list(available.keys())]
    .rename(columns=available)
    .style
    .background_gradient(subset=['Anomaly Score'], cmap='Reds_r')
    .format({'Anomaly Score': '{:.4f}', 'Bytes/s': '{:.0f}',
             'Flow Duration': '{:.0f}'}),
    use_container_width=True,
    hide_index=True,
)

st.divider()


# ══════════════════════════════════════════════════════════════
#  SIDEBAR — MODEL INFO & QUICK STATS
# ══════════════════════════════════════════════════════════════

with st.sidebar:
    st.header('ℹ️ Model Information')
    st.markdown(f"""
    **Algorithm:** Isolation Forest

    **Total Flows:** {total:,}

    **Attack Rate:** {attack_pct:.1f}%

    **Severity Breakdown:**
    - 🔴 Critical : {critical_n:,}
    - 🟠 High     : {high_n:,}
    - 🟡 Medium   : {int((df['severity']=='MEDIUM').sum()):,}
    - 🟢 Low      : {int((df['severity']=='LOW').sum()):,}

    **Attack Types Detected:**
    """)

    for label, count in (
        df[df['predicted_attack'] == 1]['Label']
        .value_counts()
        .items()
    ):
        st.markdown(f"- {label}: **{count:,}**")

    st.divider()
    st.caption(
        'SecureWatch IDS | Team Firewall\n\n'
        'Cyber Defence Innovation Hackathon 2026\n\n'
        'York St John University, London'
    )


# ══════════════════════════════════════════════════════════════
#  FOOTER
# ══════════════════════════════════════════════════════════════

st.markdown(
    '<p style="text-align:center;color:#999;font-size:0.85rem;">'
    'SecureWatch IDS &nbsp;|&nbsp; Team Firewall &nbsp;|&nbsp; '
    'Cyber Defence Innovation Hackathon — York St John University, London '
    '&nbsp;|&nbsp; 22nd June 2026'
    '</p>',
    unsafe_allow_html=True,
)
