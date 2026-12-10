import json
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import recall_score

data_dir = Path("data/processed")
train_df = pd.read_parquet(data_dir / "train.parquet")
test_known_df = pd.read_parquet(data_dir / "test_known.parquet")
test_zeroday_df = pd.read_parquet(data_dir / "test_zeroday.parquet")

full_df = pd.concat([train_df, test_known_df, test_zeroday_df], ignore_index=True)
benign_test_df = test_known_df[test_known_df["Attack"] == "Benign"]
train_benign = train_df[train_df["Label"] == 0]

drop_cols = ["Label", "Attack", "DNS_QUERY_ID"]
feature_cols = [c for c in full_df.columns if c not in drop_cols]

seeds = [42, 123, 2024]
weak_families = ["Exploits", "Fuzzers"]
results = {}

for fam in weak_families:
    train_attacks = full_df[(full_df["Label"] == 1) & (full_df["Attack"] != fam)]
    train_subset = pd.concat([train_benign, train_attacks], ignore_index=True)
    unseen_subset = full_df[full_df["Attack"] == fam]

    X_tr, y_tr = train_subset[feature_cols], train_subset["Label"]
    imbalance_ratio = (y_tr == 0).sum() / (y_tr == 1).sum()

    recalls, fprs = [], []
    for s in seeds:
        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=imbalance_ratio,
            tree_method="hist",
            random_state=s,
            n_jobs=-1,
        )
        model.fit(X_tr, y_tr)
        rec = float(recall_score(np.ones(len(unseen_subset)), (model.predict_proba(unseen_subset[feature_cols])[:, 1] >= 0.5).astype(int)))
        fpr = float((model.predict_proba(benign_test_df[feature_cols])[:, 1] >= 0.5).mean())
        recalls.append(round(rec, 4))
        fprs.append(round(fpr, 6))

    results[fam] = {
        "seeds": seeds,
        "recalls": recalls,
        "recall_min": min(recalls),
        "recall_max": max(recalls),
        "recall_mean": round(float(np.mean(recalls)), 4),
        "fprs": fprs,
    }
    print(f"{fam:<10} | Seeds {seeds} -> Recalls: {[f'{r:.2%}' for r in recalls]} (Range: {min(recalls):.2%}–{max(recalls):.2%})")

with open("reports/zeroday_stability.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved reports/zeroday_stability.json")
