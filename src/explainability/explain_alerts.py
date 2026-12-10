import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path

# 1. Load the trained model and test datasets
artifact = joblib.load("models/xgb_nids.joblib")
model = artifact["model"]
feature_cols = artifact["features"]

test_known_df = pd.read_parquet("data/processed/test_known.parquet")
test_zeroday_df = pd.read_parquet("data/processed/test_zeroday.parquet")

# 2. Plain-English Dictionary & MITRE ATT&CK Heuristic Mapping
FEATURE_TRANSLATIONS = {
    "MIN_TTL": ("Unusual packet Time-To-Live (TTL), suggesting spoofed packets or non-standard OS/tooling", "Defense Evasion (TA0005)"),
    "MAX_TTL": ("Abnormal maximum TTL hop count across flow packets", "Defense Evasion (TA0005)"),
    "L4_DST_PORT": ("Targeted destination port associated with vulnerable or administrative services", "Initial Access (TA0001) / Lateral Movement (TA0008)"),
    "IN_BYTES": ("Suspicious inbound byte volume sent toward the target host", "Exfiltration / Command & Control (TA0011)"),
    "OUT_BYTES": ("Unusual outbound response byte volume from the host", "Exfiltration (TA0010)"),
    "IN_PKTS": ("High or bursty inbound packet count", "Impact / DoS (TA0040)"),
    "OUT_PKTS": ("Abnormal outbound packet frequency", "Command & Control (TA0011)"),
    "FLOW_DURATION_MILLISECONDS": ("Atypical connection duration (either rapid automated probe or long C2 beacon)", "Command & Control (TA0011)"),
    "TCP_FLAGS": ("Suspicious TCP control flag combination (e.g., SYN/FIN/RST scan behavior)", "Discovery / Reconnaissance (TA0043)"),
    "CLIENT_TCP_FLAGS": ("Non-standard client TCP handshake or teardown flags", "Discovery / Reconnaissance (TA0043)"),
    "SERVER_TCP_FLAGS": ("Unusual server TCP response flags (e.g., rejected/reset probes)", "Discovery / Reconnaissance (TA0043)"),
    "L7_PROTO": ("Application-layer protocol signature matches high-risk service traffic", "Execution (TA0002)"),
    "LONGEST_FLOW_PKT": ("Oversized individual packet payload (potential buffer overflow or exploit payload)", "Execution / Exploitation (TA0002)"),
    "SHORTEST_FLOW_PKT": ("Minimum packet size pattern typical of automated scanning or keep-alive beacons", "Discovery / C2 (TA0043)"),
    "SRC_TO_DST_AVG_THROUGHPUT": ("Abnormal upload throughput rate from source to target", "Exfiltration / DoS (TA0010)"),
    "DST_TO_SRC_AVG_THROUGHPUT": ("Abnormal download throughput rate from target to source", "Exfiltration (TA0010)"),
    "TCP_WIN_MAX_IN": ("Distinctive initial TCP window size fingerprinting automated exploit tools", "Reconnaissance (TA0043)"),
    "TCP_WIN_MAX_OUT": ("Unusual server TCP receive window behavior", "Reconnaissance (TA0043)"),
}

def explain_flows(df_sample: pd.DataFrame) -> list[dict]:
    """Compute exact TreeSHAP values and translate top drivers into SOC analyst alerts."""
    X_sample = df_sample[feature_cols]
    probs = model.predict_proba(X_sample)[:, 1]
    
    # Exact TreeSHAP attributions via XGBoost native C++ booster (last column is base bias)
    dmat = xgb.DMatrix(X_sample)
    shap_matrix = model.get_booster().predict(dmat, pred_contribs=True)
    shap_values = shap_matrix[:, :-1]

    explanations = []
    for i in range(len(X_sample)):
        row_shap = shap_values[i]
        row_vals = X_sample.iloc[i]
        
        # Rank features that pushed the prediction TOWARD 'Attack' (positive SHAP values)
        top_indices = np.argsort(row_shap)[::-1][:3]
        
        reasons = []
        mitre_tactics = set()
        for idx in top_indices:
            feat = feature_cols[idx]
            impact = row_shap[idx]
            val = row_vals[feat]
            if impact <= 0:
                continue
            desc, tactic = FEATURE_TRANSLATIONS.get(
                feat, (f"Anomalous value in network metric {feat}", "Suspicious Network Activity")
            )
            reasons.append(f"{feat} = {val:g} (+{impact:.2f} risk impact) -> {desc}")
            mitre_tactics.add(tactic)

        explanations.append({
            "actual_type": df_sample.iloc[i]["Attack"],
            "score": round(float(probs[i]), 4),
            "mitre_tactics": sorted(mitre_tactics),
            "reasons": reasons,
        })
    return explanations

# 3. Inspect 3 Known Attacks + 2 Zero-Day Backdoor Attacks
known_attacks = test_known_df[test_known_df["Label"] == 1].sample(3, random_state=42)
zeroday_attacks = test_zeroday_df.sample(2, random_state=42)
demo_batch = pd.concat([known_attacks, zeroday_attacks], ignore_index=True)

alerts = explain_flows(demo_batch)

print("=== XAI-NIDS: EXPLAINABLE SOC ALERT FEED ===\n")
for idx, alert in enumerate(alerts, 1):
    tag = "ZERO-DAY" if alert["actual_type"] == "Backdoor" else "KNOWN ATTACK"
    print(f"Alert #{idx} [{tag} | Ground Truth: {alert['actual_type']}]")
    print(f"  Score        : {alert['score']:.4f} (Flagged: MALICIOUS, uncalibrated)")
    print(f"  MITRE Tactics: {', '.join(alert['mitre_tactics'])}")
    print("  Top Drivers  :")
    for r in alert["reasons"]:
        print(f"    - {r}")
    print("-" * 70)


