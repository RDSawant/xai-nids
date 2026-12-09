import json
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

data_dir = Path("data/processed")
train_df = pd.read_parquet(data_dir / "train.parquet")
test_known_df = pd.read_parquet(data_dir / "test_known.parquet")
test_zeroday_df = pd.read_parquet(data_dir / "test_zeroday.parquet")

drop_cols = ["Label", "Attack", "DNS_QUERY_ID"]
full_features = [c for c in train_df.columns if c not in drop_cols]
ttl_cols = [c for c in full_features if "TTL" in c.upper()]
ablated_features = [c for c in full_features if c not in ttl_cols]

print(f"Identified TTL features to ablate: {ttl_cols}")
print(f"Feature count: {len(full_features)} (Full) -> {len(ablated_features)} (TTL-Ablated)\n")

y_train = train_df["Label"]
y_test = test_known_df["Label"]
imbalance_ratio = (y_train == 0).sum() / (y_train == 1).sum()

def evaluate_feature_set(features: list[str], label: str) -> dict:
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
    model.fit(train_df[features], y_train)

    probs_known = model.predict_proba(test_known_df[features])[:, 1]
    preds_known = (probs_known >= 0.5).astype(int)

    pr_auc = average_precision_score(y_test, probs_known)
    precision = precision_score(y_test, preds_known)
    recall = recall_score(y_test, preds_known)
    f1 = f1_score(y_test, preds_known)
    tn, fp, fn, tp = confusion_matrix(y_test, preds_known).ravel()
    fpr = fp / (fp + tn)

    probs_zd = model.predict_proba(test_zeroday_df[features])[:, 1]
    preds_zd = (probs_zd >= 0.5).astype(int)
    zd_recall = recall_score(np.ones(len(test_zeroday_df)), preds_zd)

    return {
        "variant": label,
        "num_features": len(features),
        "pr_auc": round(float(pr_auc), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "fpr": round(float(fpr), 6),
        "fp_count": int(fp),
        "fn_count": int(fn),
        "zeroday_backdoor_caught": int(preds_zd.sum()),
        "zeroday_backdoor_total": int(len(test_zeroday_df)),
        "zeroday_backdoor_recall": round(float(zd_recall), 4),
    }

res_full = evaluate_feature_set(full_features, "Full (With TTL)")
res_ablated = evaluate_feature_set(ablated_features, "TTL-Ablated (No TTL)")

print("=== TTL ABLATION STUDY (BEFORE vs. AFTER) ===")
print(f"{'Metric':<25} | {'With TTL (39)':>15} | {'No TTL (37)':>15} | {'Delta':>10}")
print("-" * 74)
for key, name, is_pct in [
    ("pr_auc", "PR-AUC", False),
    ("precision", "Attack Precision", False),
    ("recall", "Attack Recall", False),
    ("f1", "Attack F1-Score", False),
    ("fpr", "False Positive Rate", True),
    ("zeroday_backdoor_recall", "Zero-Day Backdoor Recall", True),
]:
    v1, v2 = res_full[key], res_ablated[key]
    diff = v2 - v1
    if is_pct:
        print(f"{name:<25} | {v1:>14.2%} | {v2:>14.2%} | {diff:>+9.2%}")
    else:
        print(f"{name:<25} | {v1:>15.4f} | {v2:>15.4f} | {diff:>+10.4f}")

reports_dir = Path("reports")
reports_dir.mkdir(exist_ok=True)
with open(reports_dir / "ttl_ablation.json", "w") as f:
    json.dump({"ablated_columns": ttl_cols, "with_ttl": res_full, "without_ttl": res_ablated}, f, indent=2)

print("\nSUCCESS! Saved reports/ttl_ablation.json")
