import math
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(
    title="XAI-NIDS Inference API",
    description="Real-time Network Intrusion Detection with TreeSHAP Explainability",
    version="1.0.0",
)

artifact = joblib.load("models/xgb_nids.joblib")
model = artifact["model"]
feature_cols = artifact["features"]

FEATURE_TRANSLATIONS = {
    "MIN_TTL": ("Unusual packet Time-To-Live (TTL), suggesting spoofed packets or non-standard OS/tooling", "Defense Evasion (TA0005)"),
    "MAX_TTL": ("Abnormal maximum TTL hop count across flow packets", "Defense Evasion (TA0005)"),
    "L4_DST_PORT": ("Targeted destination port associated with high-risk or administrative services", "Initial Access (TA0001) / Lateral Movement (TA0008)"),
    "IN_BYTES": ("Suspicious inbound byte volume sent toward the target host", "Exfiltration / C2 (TA0011)"),
    "OUT_BYTES": ("Unusual outbound response byte volume from the host", "Exfiltration (TA0010)"),
    "IN_PKTS": ("High or bursty inbound packet count", "Impact / DoS (TA0040)"),
    "OUT_PKTS": ("Abnormal outbound packet frequency", "Command & Control (TA0011)"),
    "FLOW_DURATION_MILLISECONDS": ("Atypical connection duration (automated probe or C2 beacon)", "Command & Control (TA0011)"),
    "TCP_FLAGS": ("Suspicious TCP control flag combination (SYN/FIN/RST scan behavior)", "Discovery / Reconnaissance (TA0043)"),
}

class FlowPayload(BaseModel):
    features: dict[str, float]
    threshold: float = 0.5

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_features": len(feature_cols)}

@app.post("/predict")
def predict_flow(payload: FlowPayload):
    missing = [col for col in feature_cols if col not in payload.features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing {len(missing)} required feature(s): {missing}",
        )

    row = {col: float(payload.features[col]) for col in feature_cols}
    non_finite = [col for col, val in row.items() if not math.isfinite(val)]
    if non_finite:
        raise HTTPException(
            status_code=422,
            detail=f"Non-finite value(s) (NaN/Inf) for feature(s): {non_finite}",
        )

    df_row = pd.DataFrame([row])

    prob = float(model.predict_proba(df_row)[0, 1])
    is_attack = prob >= payload.threshold

    dmat = xgb.DMatrix(df_row)
    shap_vals = model.get_booster().predict(dmat, pred_contribs=True)[0, :-1]

    top_drivers = []
    mitre_tactics = set()
    for idx in np.argsort(shap_vals)[::-1][:3]:
        impact = float(shap_vals[idx])
        if impact <= 0:
            continue
        feat = feature_cols[idx]
        desc, tactic = FEATURE_TRANSLATIONS.get(
            feat, (f"Anomalous value in {feat}", "Suspicious Network Activity")
        )
        top_drivers.append({
            "feature": feat,
            "value": row[feat],
            "shap_impact": round(impact, 4),
            "explanation": desc,
        })
        mitre_tactics.add(tactic)

    return {
        "prediction": "MALICIOUS" if is_attack else "BENIGN",
        "risk_score_pct": round(prob * 100, 2),
        "mitre_tactics": sorted(mitre_tactics),
        "top_drivers": top_drivers,
    }
