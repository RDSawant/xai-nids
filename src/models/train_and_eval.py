import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# 1. Load the clean datasets from Milestone 1
data_dir = Path("data/processed")
train_df = pd.read_parquet(data_dir / "train.parquet")
test_known_df = pd.read_parquet(data_dir / "test_known.parquet")
test_zeroday_df = pd.read_parquet(data_dir / "test_zeroday.parquet")

# 2. Separate Input Features (X) from the Target Answer (y)
drop_cols = ["Label", "Attack", "DNS_QUERY_ID"]
feature_cols = [c for c in train_df.columns if c not in drop_cols]

X_train, y_train = train_df[feature_cols], train_df["Label"]
X_test, y_test = test_known_df[feature_cols], test_known_df["Label"]
X_zeroday = test_zeroday_df[feature_cols]

# Calculate imbalance ratio so XGBoost pays extra attention to rare attacks
benign_count = (y_train == 0).sum()
attack_count = (y_train == 1).sum()
imbalance_ratio = benign_count / attack_count

print(f"Training on {len(X_train):,} flows using {len(feature_cols)} network features...")
print(f"Benign-to-Attack ratio: {imbalance_ratio:.2f}:1 (applying scale_pos_weight)")

# 3. Build and Train the XGBoost Model
model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=imbalance_ratio,
    tree_method="hist",
    random_state=42,
    n_jobs=-1,
)

model.fit(X_train, y_train)
print("Training complete!\n")

# 4. Evaluate on KNOWN Attacks (test_known.parquet)
probs_known = model.predict_proba(X_test)[:, 1]
preds_known = (probs_known >= 0.5).astype(int)

pr_auc = average_precision_score(y_test, probs_known)
precision = precision_score(y_test, preds_known)
recall = recall_score(y_test, preds_known)
f1 = f1_score(y_test, preds_known)
cm = confusion_matrix(y_test, preds_known)
tn, fp, fn, tp = cm.ravel()
fpr = fp / (fp + tn)

print("=== 1. KNOWN TRAFFIC EVALUATION ===")
print(f"PR-AUC Score        : {pr_auc:.4f}")
print(f"Attack Precision    : {precision:.4f}")
print(f"Attack Recall       : {recall:.4f}")
print(f"Attack F1-Score     : {f1:.4f}")
print(f"False Positive Rate : {fpr:.4%} ({fp:,} / {tn+fp:,})")
print("\nConfusion Matrix (Rows=Actual [Benign, Attack], Cols=Pred [Benign, Attack]):")
print(f"  TN={tn:,} | FP={fp:,}")
print(f"  FN={fn:,} | TP={tp:,}")
print("\nDetailed Classification Report:")
print(classification_report(y_test, preds_known, target_names=["Benign (0)", "Attack (1)"], digits=4))

# 5. Per-Attack-Family Detection Breakdown on Known Test Set
print("=== 2. PER-ATTACK-FAMILY DETECTION BREAKDOWN (TEST SPLIT) ===")
per_family = []
for family in sorted(test_known_df["Attack"].unique()):
    mask = test_known_df["Attack"] == family
    total = int(mask.sum())
    flagged = int((preds_known[mask] == 1).sum())
    if family == "Benign":
        rate = (total - flagged) / total if total else 0.0
        metric_name = "True Negative Rate"
    else:
        rate = flagged / total if total else 0.0
        metric_name = "Recall (Caught)"
    per_family.append({
        "attack_family": family,
        "test_samples": total,
        "flagged_as_attack": flagged,
        "metric": metric_name,
        "rate": round(rate, 4),
    })
    print(f"  {family:<15} | Samples: {total:>7,} | Flagged: {flagged:>7,} | {metric_name}: {rate:.2%}")

# 6. Evaluate on ZERO-DAY Attacks (Hidden 'Backdoor' flows)
probs_zeroday = model.predict_proba(X_zeroday)[:, 1]
preds_zeroday = (probs_zeroday >= 0.5).astype(int)
zeroday_recall = recall_score(np.ones(len(X_zeroday)), preds_zeroday)

print("\n=== 3. ZERO-DAY ('BACKDOOR') EVALUATION ===")
print(f"Unseen Backdoor Attacks Caught: {preds_zeroday.sum()} / {len(X_zeroday)} ({zeroday_recall:.2%})")

# 7. Save metrics report and trained model
reports_dir = Path("reports")
reports_dir.mkdir(exist_ok=True)
eval_payload = {
    "feature_count": len(feature_cols),
    "features": feature_cols,
    "known_test": {
        "pr_auc": round(float(pr_auc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "fpr": round(float(fpr), 6),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    },
    "per_family_known_test": per_family,
    "zeroday_backdoor": {
        "caught": int(preds_zeroday.sum()),
        "total": int(len(X_zeroday)),
        "recall": round(float(zeroday_recall), 4),
    },
}
with open(reports_dir / "eval_metrics.json", "w") as f:
    json.dump(eval_payload, f, indent=2)

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)
joblib.dump({"model": model, "features": feature_cols}, model_dir / "xgb_nids.joblib")
print("\nSUCCESS! Saved reports/eval_metrics.json and models/xgb_nids.joblib")
