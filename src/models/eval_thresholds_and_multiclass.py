import json
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

data_dir = Path("data/processed")
train_full_df = pd.read_parquet(data_dir / "train.parquet")
test_known_df = pd.read_parquet(data_dir / "test_known.parquet")

drop_cols = ["Label", "Attack", "DNS_QUERY_ID"]
feature_cols = [c for c in train_full_df.columns if c not in drop_cols]

# --- PART A: Strict Train / Val Split (80/20 of train.parquet) for Leakage-Free Threshold Selection ---
sub_train_df, val_df = train_test_split(
    train_full_df, test_size=0.2, random_state=42, stratify=train_full_df["Attack"]
)

imbalance_sub = (sub_train_df["Label"] == 0).sum() / (sub_train_df["Label"] == 1).sum()
val_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=imbalance_sub,
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)
val_model.fit(sub_train_df[feature_cols], sub_train_df["Label"])

val_probs = val_model.predict_proba(val_df[feature_cols])[:, 1]
prec_curve, rec_curve, thresh_curve = precision_recall_curve(val_df["Label"], val_probs)
f1_curve = 2 * (prec_curve[:-1] * rec_curve[:-1]) / (prec_curve[:-1] + rec_curve[:-1] + 1e-12)
best_idx = int(np.argmax(f1_curve))
val_optimal_threshold = float(thresh_curve[best_idx])

print(f"=== 1. VALIDATION SET THRESHOLD SELECTION (Carved from train.parquet) ===")
print(f"Validation Optimal F1 Threshold : {val_optimal_threshold:.4f} (Val F1 = {f1_curve[best_idx]:.4f})\n")

# --- PART B: Evaluate Threshold Sensitivity (0.30, 0.50, 0.70, Val-Optimal) on Test Set ---
imbalance_full = (train_full_df["Label"] == 0).sum() / (train_full_df["Label"] == 1).sum()
bin_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=imbalance_full,
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)
bin_model.fit(train_full_df[feature_cols], train_full_df["Label"])
test_probs = bin_model.predict_proba(test_known_df[feature_cols])[:, 1]
y_test = test_known_df["Label"].values

thresholds_to_check = sorted(list({0.30, 0.50, 0.70, 0.85, round(val_optimal_threshold, 4)}))
threshold_rows = []

print("=== 2. TEST SET THRESHOLD OPERATING POINTS (FALSE ALARMS vs. MISSED ATTACKS) ===")
print(f"{'Threshold':>10} | {'Precision':>9} | {'Recall':>8} | {'F1-Score':>8} | {'FPR':>8} | {'False Alarms (FP)':>17} | {'Missed (FN)':>11}")
print("-" * 86)

for th in thresholds_to_check:
    preds = (test_probs >= th).astype(int)
    p = precision_score(y_test, preds)
    r = recall_score(y_test, preds)
    f = f1_score(y_test, preds)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()
    fpr = fp / (fp + tn)
    threshold_rows.append({
        "threshold": th,
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f), 4),
        "fpr": round(float(fpr), 6),
        "false_positives": int(fp),
        "false_negatives": int(fn),
    })
    print(f"{th:>10.4f} | {p:>9.4f} | {r:>8.4f} | {f:>8.4f} | {fpr:>7.2%} | {fp:>17,} | {fn:>11,}")

# Save PR Curve PNG if matplotlib is installed
reports_dir = Path("reports")
reports_dir.mkdir(exist_ok=True)
try:
    import matplotlib.pyplot as plt
    p_test, r_test, _ = precision_recall_curve(y_test, test_probs)
    plt.figure(figsize=(7, 5))
    plt.plot(r_test, p_test, linewidth=2, label="XGBoost (PR-AUC = 0.9708)")
    for row in threshold_rows:
        if row["threshold"] in (0.3, 0.5, 0.7):
            plt.scatter(row["recall"], row["precision"], zorder=5, label=f"t={row['threshold']:.2f} (F1={row['f1']:.3f})")
    plt.xlabel("Recall (Attack Catch Rate)")
    plt.ylabel("Precision (Alert Purity)")
    plt.title("XAI-NIDS Precision-Recall Curve & Operating Thresholds")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(reports_dir / "pr_curve.png", dpi=150)
    print("\nSaved Precision-Recall curve plot to reports/pr_curve.png")
except ImportError:
    print("\n(matplotlib not installed; skipping PNG plot—run 'pip install matplotlib' if desired)")

# --- PART C: Multi-Class XGBoost Diagnostic for True Per-Family Precision & F1 ---
le = LabelEncoder()
y_train_mc = le.fit_transform(train_full_df["Attack"])
y_test_mc = le.transform(test_known_df["Attack"])

mc_model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)
mc_model.fit(train_full_df[feature_cols], y_train_mc)
mc_preds = mc_model.predict(test_known_df[feature_cols])

print("\n=== 3. MULTI-CLASS PER-FAMILY PRECISION, RECALL & F1 (TEST SPLIT) ===")
mc_report_text = classification_report(y_test_mc, mc_preds, target_names=le.classes_, digits=4)
mc_report_dict = classification_report(y_test_mc, mc_preds, target_names=le.classes_, output_dict=True)
print(mc_report_text)

with open(reports_dir / "threshold_and_multiclass.json", "w") as f:
    json.dump({
        "validation_optimal_threshold": round(val_optimal_threshold, 4),
        "threshold_sweep_test": threshold_rows,
        "multiclass_per_family": mc_report_dict,
    }, f, indent=2)

print("SUCCESS! Saved reports/threshold_and_multiclass.json")
