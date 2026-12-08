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
f1 = f1_score(y_test, preds_known)
tn, fp, fn, tp = confusion_matrix(y_test, preds_known).ravel()
fpr = fp / (fp + tn)

print("=== 1. KNOWN TRAFFIC EVALUATION ===")
print(f"PR-AUC Score        : {pr_auc:.4f}  (1.0000 is perfect)")
print(f"Attack F1-Score     : {f1:.4f}")
print(f"False Positive Rate : {fpr:.4%} ({fp:,} normal flows wrongly flagged out of {tn+fp:,})")
print("\nDetailed Classification Report:")
print(classification_report(y_test, preds_known, target_names=["Benign (0)", "Attack (1)"]))

# 5. Evaluate on ZERO-DAY Attacks (Hidden 'Backdoor' flows)
probs_zeroday = model.predict_proba(X_zeroday)[:, 1]
preds_zeroday = (probs_zeroday >= 0.5).astype(int)
zeroday_recall = recall_score(np.ones(len(X_zeroday)), preds_zeroday)

print("=== 2. ZERO-DAY ('BACKDOOR') EVALUATION ===")
print(f"Unseen Backdoor Attacks Caught: {preds_zeroday.sum()} / {len(X_zeroday)} ({zeroday_recall:.2%})")

# 6. Save the trained model and feature list for Milestone 3 (Explainability)
model_dir = Path("models")
model_dir.mkdir(exist_ok=True)
joblib.dump({"model": model, "features": feature_cols}, model_dir / "xgb_nids.joblib")
print("\nSUCCESS! Saved trained model to models/xgb_nids.joblib")
