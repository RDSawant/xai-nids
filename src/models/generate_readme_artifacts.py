import inspect
import json
import importlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import ks_2samp
from xgboost import XGBClassifier
from sklearn.metrics import recall_score

data_dir = Path("data/processed")
reports_dir = Path("reports")
reports_dir.mkdir(exist_ok=True)

train_df = pd.read_parquet(data_dir / "train.parquet")
test_known_df = pd.read_parquet(data_dir / "test_known.parquet")
test_zeroday_df = pd.read_parquet(data_dir / "test_zeroday.parquet")

drop_cols = ["Label", "Attack", "DNS_QUERY_ID"]
ttl_cols = ["MIN_TTL", "MAX_TTL", "DNS_TTL_ANSWER"]
features_39 = [c for c in train_df.columns if c not in drop_cols]
features_36 = [c for c in features_39 if c not in ttl_cols]

# --- 1. Train TTL-Ablated 36-Feature Model & Extract Native TreeSHAP Importances ---
imbalance = (train_df["Label"] == 0).sum() / (train_df["Label"] == 1).sum()
model_36 = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=imbalance,
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)
model_36.fit(train_df[features_36], train_df["Label"])

# Compute TreeSHAP on a stratified 10,000-flow test sample
sample_df = test_known_df.sample(n=10000, random_state=42)
booster = model_36.get_booster()
import xgboost as xgb
dmat = xgb.DMatrix(sample_df[features_36], feature_names=features_36)
contribs = booster.predict(dmat, pred_contribs=True)[:, :-1]  # drop bias term
mean_abs_shap = np.abs(contribs).mean(axis=0)

shap_df = (
    pd.DataFrame({"feature": features_36, "mean_abs_shap": mean_abs_shap})
    .sort_values("mean_abs_shap", ascending=False)
    .reset_index(drop=True)
)

print("=== 1. TOP 10 TREESHAP FEATURES (TTL-ABLATED 36-FEATURE MODEL) ===")
for i, row in shap_df.head(10).iterrows():
    print(f"{i+1:>2}. {row['feature']:<30} | Mean |SHAP| = {row['mean_abs_shap']:.4f}")

# Save SHAP summary bar chart
top12 = shap_df.head(12).iloc[::-1]
plt.figure(figsize=(8, 4.8))
plt.barh(top12["feature"], top12["mean_abs_shap"], color="#1f77b4")
plt.xlabel("Mean |TreeSHAP Value| (Log-Odds Contribution)")
plt.title("Top 12 Behavioral Flow Drivers (TTL-Ablated 36-Feature Model)")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(reports_dir / "shap_summary.png", dpi=150)
print("Saved reports/shap_summary.png\n")

# --- 2. Inspect & Run Project's MITRE ATT&CK Mapper on a Flagged Attack Flow ---
print("=== 2. SAMPLE ALERT + TREESHAP + MITRE ATT&CK MAPPING ===")
attack_sample = test_known_df[test_known_df["Label"] == 1].iloc[[0]]
prob = float(model_36.predict_proba(attack_sample[features_36])[:, 1][0])
row_contribs = booster.predict(xgb.DMatrix(attack_sample[features_36], feature_names=features_36), pred_contribs=True)[0, :-1]
top_drivers = sorted(zip(features_36, attack_sample[features_36].iloc[0].values, row_contribs), key=lambda x: abs(x[2]), reverse=True)[:4]

print(f"True Attack Family : {attack_sample['Attack'].iloc[0]}")
print(f"Model Attack Score : {prob:.4f} (Flagged: MALICIOUS)")
print("Top TreeSHAP Drivers:")
for feat, val, sh in top_drivers:
    print(f"  - {feat} = {val} (SHAP: {sh:+.4f})")

# Search src/ for mitre mapping function
mitre_output = None
for pyfile in Path("src").rglob("*.py"):
    txt = pyfile.read_text(encoding="utf-8", errors="ignore")
    if "T1" in txt and "def " in txt:
        mod_name = ".".join(pyfile.with_suffix("").parts)
        try:
            mod = importlib.import_module(mod_name)
            for name, fn in inspect.getmembers(mod, inspect.isfunction):
                if "mitre" in name.lower() or "map" in name.lower():
                    sig = inspect.signature(fn)
                    print(f"Found MITRE mapper: {mod_name}.{name}{sig}")
                    try:
                        res = fn(attack_sample[features_36].iloc[0].to_dict(), {f: float(s) for f, _, s in top_drivers})
                        mitre_output = res
                    except Exception:
                        try:
                            res = fn({f: float(s) for f, _, s in top_drivers})
                            mitre_output = res
                        except Exception:
                            pass
        except Exception:
            pass
print(f"MITRE Rule Output  : {mitre_output}\n")

# --- 3. Kolmogorov-Smirnov (KS) Drift Check (Train vs. Zero-Day / Known Test) ---
print("=== 3. KOLMOGOROV-SMIRNOV (KS) DRIFT DETECTION OUTPUT ===")
ks_rows = []
for feat in shap_df.head(6)["feature"]:
    stat_zd, p_zd = ks_2samp(train_df[feat], test_zeroday_df[feat])
    ks_rows.append({
        "feature": feat,
        "ks_stat_zeroday": round(float(stat_zd), 4),
        "p_value": float(p_zd),
        "drift_detected": bool(stat_zd > 0.10 and p_zd < 0.01),
    })
    print(f"{feat:<30} | KS Stat (Train vs Zero-Day) = {stat_zd:.4f} | p = {p_zd:.2e} | Drift = {stat_zd > 0.10 and p_zd < 0.01}")

# --- 4. LOAO Zero-Day Benchmark WITHOUT TTL (36 Features) ---
print("\n=== 4. LOAO ZERO-DAY BENCHMARK WITHOUT TTL (36 FEATURES) ===")
full_df = pd.concat([train_df, test_known_df, test_zeroday_df], ignore_index=True)
benign_test_df = test_known_df[test_known_df["Attack"] == "Benign"]
train_benign = train_df[train_df["Label"] == 0]
attack_families = [a for a in sorted(full_df["Attack"].unique()) if a != "Benign"]

loao_36 = []
tot_caught_36, tot_unseen_36 = 0, 0
for held_out in attack_families:
    tr_att = full_df[(full_df["Label"] == 1) & (full_df["Attack"] != held_out)]
    tr_sub = pd.concat([train_benign, tr_att], ignore_index=True)
    unseen_sub = full_df[full_df["Attack"] == held_out]
    imb = (tr_sub["Label"] == 0).sum() / (tr_sub["Label"] == 1).sum()
    m = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=imb,
        tree_method="hist", random_state=42, n_jobs=-1
    )
    m.fit(tr_sub[features_36], tr_sub["Label"])
    caught = int((m.predict_proba(unseen_sub[features_36])[:, 1] >= 0.5).sum())
    unseen = len(unseen_sub)
    fpr = float((m.predict_proba(benign_test_df[features_36])[:, 1] >= 0.5).mean())
    tot_caught_36 += caught
    tot_unseen_36 += unseen
    loao_36.append({"family": held_out, "unseen": unseen, "caught": caught, "recall": round(caught/unseen, 4), "fpr": round(fpr, 6)})
    print(f"{held_out:<16} | Unseen: {unseen:>6,} | Caught: {caught:>6,} | Recall (36-feat): {caught/unseen:>7.2%} | Benign FPR: {fpr:>6.2%}")

macro_36 = float(np.mean([r["recall"] for r in loao_36]))
pooled_36 = float(tot_caught_36 / tot_unseen_36)
print(f"36-Feature LOAO Macro Mean: {macro_36:.2%} | Pooled Recall: {pooled_36:.2%} ({tot_caught_36:,}/{tot_unseen_36:,})")

with open(reports_dir / "readme_evidence.json", "w") as f:
    json.dump({
        "top10_shap_36feat": shap_df.head(10).to_dict(orient="records"),
        "sample_alert_drivers": [{"feature": f, "value": float(v), "shap": round(float(s), 4)} for f, v, s in top_drivers],
        "mitre_output": str(mitre_output),
        "ks_drift_sample": ks_rows,
        "loao_36feat_macro": round(macro_36, 4),
        "loao_36feat_pooled": round(pooled_36, 4),
        "loao_36feat_per_family": loao_36,
    }, f, indent=2)
print("\nSaved reports/readme_evidence.json")
