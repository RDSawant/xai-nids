from pathlib import Path
﻿import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import xgboost as xgb
from scipy.stats import ks_2samp

st.set_page_config(page_title="XAI-NIDS | SOC Analyst Console", layout="wide")

# --- LOAD MODEL & DATA (CACHED FOR SPEED) ---
@st.cache_resource
def load_model():
    return joblib.load("models/xgb_nids.joblib")

@st.cache_data
def load_datasets():
    train_path = Path("data/processed/train.parquet") if Path("data/processed/train.parquet").exists() else Path("data/sample/train_sample.parquet")
    known_path = Path("data/processed/test_known.parquet") if Path("data/processed/test_known.parquet").exists() else Path("data/sample/test_known_sample.parquet")
    zeroday_path = Path("data/processed/test_zeroday.parquet") if Path("data/processed/test_zeroday.parquet").exists() else Path("data/sample/test_zeroday_sample.parquet")

    train_full = pd.read_parquet(train_path)
    train = train_full.sample(min(5000, len(train_full)), random_state=42)
    known = pd.read_parquet(known_path)
    zeroday = pd.read_parquet(zeroday_path)
    return train, known, zeroday

artifact = load_model()
model = artifact["model"]
feature_cols = artifact["features"]
train_ref, test_known, test_zeroday = load_datasets()

FEATURE_TRANSLATIONS = {
    "MIN_TTL": ("Unusual packet Time-To-Live (TTL), suggesting spoofed packets or non-standard OS/tooling", "Defense Evasion (TA0005)"),
    "MAX_TTL": ("Abnormal maximum TTL hop count across flow packets", "Defense Evasion (TA0005)"),
    "L4_DST_PORT": ("Targeted destination port associated with vulnerable or administrative services", "Initial Access (TA0001) / Lateral Movement (TA0008)"),
    "IN_BYTES": ("Suspicious inbound byte volume sent toward the target host", "Exfiltration / Command & Control (TA0011)"),
    "OUT_BYTES": ("Unusual outbound response byte volume from the host", "Exfiltration (TA0010)"),
    "IN_PKTS": ("High or bursty inbound packet count", "Impact / DoS (TA0040)"),
    "OUT_PKTS": ("Abnormal outbound packet frequency", "Command & Control (TA0011)"),
    "FLOW_DURATION_MILLISECONDS": ("Atypical connection duration (automated probe or C2 beacon)", "Command & Control (TA0011)"),
    "TCP_FLAGS": ("Suspicious TCP control flag combination (SYN/FIN/RST scan behavior)", "Discovery / Reconnaissance (TA0043)"),
    "CLIENT_TCP_FLAGS": ("Non-standard client TCP handshake or teardown flags", "Discovery / Reconnaissance (TA0043)"),
    "SERVER_TCP_FLAGS": ("Unusual server TCP response flags", "Discovery / Reconnaissance (TA0043)"),
    "L7_PROTO": ("Application-layer protocol matches high-risk service traffic", "Execution (TA0002)"),
    "LONGEST_FLOW_PKT": ("Oversized individual packet payload (potential exploit payload)", "Execution / Exploitation (TA0002)"),
    "SHORTEST_FLOW_PKT": ("Minimum packet size pattern typical of automated scanning or beacons", "Discovery / C2 (TA0043)"),
    "TCP_WIN_MAX_IN": ("Distinctive initial TCP window size fingerprinting exploit tools", "Reconnaissance (TA0043)"),
}

# --- HEADER & SIDEBAR CONTROLS ---
st.title("🛡️ XAI-NIDS: Explainable AI Network Intrusion Detection")
st.caption("Real-Time Threat Triage • TreeSHAP Attribution • Zero-Day Detection • Feature Drift Monitoring")

st.sidebar.header("Traffic Simulator Controls")
traffic_mode = st.sidebar.selectbox(
    "Select Incoming Traffic Stream:",
    ["Mixed Enterprise Traffic (Known + Benign)", "Zero-Day Attack Wave (Unseen Backdoors)", "Normal Benign Baseline"]
)
batch_size = st.sidebar.slider("Flows per Batch", min_value=10, max_value=100, value=25, step=5)
threshold = st.sidebar.slider("Alert Risk Threshold (%)", min_value=10, max_value=95, value=50, step=5)

if st.sidebar.button("🔄 Ingest New Traffic Batch", type="primary") or "batch" not in st.session_state:
    if traffic_mode == "Zero-Day Attack Wave (Unseen Backdoors)":
        benign_mix = test_known[test_known["Label"] == 0].sample(max(1, batch_size - 5), random_state=np.random.randint(10000))
        zd_mix = test_zeroday.sample(min(5, batch_size), random_state=np.random.randint(10000))
        batch = pd.concat([benign_mix, zd_mix]).sample(frac=1).reset_index(drop=True)
    elif traffic_mode == "Normal Benign Baseline":
        batch = test_known[test_known["Label"] == 0].sample(batch_size, random_state=np.random.randint(10000)).reset_index(drop=True)
    else:
        batch = test_known.sample(batch_size, random_state=np.random.randint(10000)).reset_index(drop=True)
    st.session_state["batch"] = batch

batch = st.session_state["batch"]
X_batch = batch[feature_cols]

# --- RUN INFERENCE & TREESHAP ---
probs = model.predict_proba(X_batch)[:, 1] * 100
dmat = xgb.DMatrix(X_batch)
shap_vals = model.get_booster().predict(dmat, pred_contribs=True)[:, :-1]

results = batch[["Attack", "L4_DST_PORT", "IN_BYTES", "OUT_BYTES", "FLOW_DURATION_MILLISECONDS"]].copy()
results["Risk Score (%)"] = np.round(probs, 2)
results["Status"] = np.where(probs >= threshold, "🚨 ALERT", "✅ BENIGN")

# --- TOP KPI METRICS ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Flows Inspected", len(batch))
col2.metric("Threats Flagged", int((probs >= threshold).sum()))
col3.metric("Max Risk Score", f"{probs.max():.1f}%")
col4.metric("Zero-Day Flows in Batch", int((batch["Attack"] == "Backdoor").sum()))

# --- TABS: LIVE TRIAGE vs DRIFT MONITOR ---
tab1, tab2 = st.tabs(["🚨 Live Alert Triage & SHAP", "📉 Feature Drift Monitor (KS-Test)"])

with tab1:
    st.subheader("Incoming Network Flow Log")
    st.dataframe(results, width='stretch', height=260)

    alert_indices = np.where(probs >= threshold)[0]
    if len(alert_indices) == 0:
        st.success("No threats exceeded the current risk threshold in this batch.")
    else:
        st.subheader("🔍 Deep-Dive Alert Investigation")
        selected_idx = st.selectbox(
            "Select a flagged flow to inspect:",
            options=alert_indices,
            format_func=lambda i: f"Flow #{i} | Risk: {probs[i]:.2f}% | Ground Truth: {batch.iloc[i]['Attack']} | Dst Port: {batch.iloc[i]['L4_DST_PORT']}"
        )

        row_shap = shap_vals[selected_idx]
        row_vals = X_batch.iloc[selected_idx]
        top_idx = np.argsort(np.abs(row_shap))[::-1][:8]

        left, right = st.columns([1.2, 1])
        with left:
            chart_df = pd.DataFrame({
                "Feature": [f"{feature_cols[i]} ({row_vals[feature_cols[i]]:g})" for i in top_idx],
                "SHAP Impact": [row_shap[i] for i in top_idx],
                "Direction": ["Increases Risk" if row_shap[i] > 0 else "Reduces Risk" for i in top_idx]
            }).iloc[::-1]

            fig = px.bar(
                chart_df, x="SHAP Impact", y="Feature", color="Direction", orientation="h",
                color_discrete_map={"Increases Risk": "#ef4444", "Reduces Risk": "#3b82f6"},
                title="Top Feature Contributions (TreeSHAP)"
            )
            st.plotly_chart(fig, width='stretch')

        with right:
            st.markdown("### 📋 SOC Analyst Summary")
            st.info(f"**Verdict:** Malicious Traffic ({probs[selected_idx]:.2f}% confidence)  \n**Actual Category:** `{batch.iloc[selected_idx]['Attack']}`")
            tactics = set()
            for i in np.argsort(row_shap)[::-1][:3]:
                if row_shap[i] > 0:
                    feat = feature_cols[i]
                    desc, tactic = FEATURE_TRANSLATIONS.get(feat, (f"Anomalous pattern in {feat}", "Suspicious Network Activity"))
                    tactics.add(tactic)
                    st.markdown(f"- **{feat} = `{row_vals[feat]:g}`** (`+{row_shap[i]:.2f}`): {desc}")
            st.markdown(f"**Mapped MITRE ATT&CK Tactics:** `{', '.join(sorted(tactics))}`")

with tab2:
    st.subheader("Data Drift Detection (Kolmogorov-Smirnov Test)")
    st.write("Compares incoming live traffic distributions against the original training baseline to warn when the model needs retraining.")
    drift_rows = []
    for feat in ["MIN_TTL", "IN_BYTES", "OUT_BYTES", "FLOW_DURATION_MILLISECONDS", "L4_DST_PORT", "TCP_FLAGS"]:
        stat, p_val = ks_2samp(train_ref[feat], X_batch[feat])
        drift_rows.append({
            "Feature": feat,
            "KS Statistic": round(stat, 4),
            "P-Value": round(p_val, 4),
            "Drift Status": "⚠️ Drift Detected" if p_val < 0.01 else "✅ Stable"
        })
    st.dataframe(pd.DataFrame(drift_rows), width='stretch')

