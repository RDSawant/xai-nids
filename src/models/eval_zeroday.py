import json
import numpy as np
import pandas as pd
from pathlib import Path
from xgboost import XGBClassifier
from sklearn.metrics import recall_score

data_dir = Path("data/processed")
full_df = pd.concat(
    [
        pd.read_parquet(data_dir / "train.parquet"),
        pd.read_parquet(data_dir / "test_known.parquet"),
        pd.read_parquet(data_dir / "test_zeroday.parquet"),
    ],
    ignore_index=True,
)

drop_cols = ["Label", "Attack", "DNS_QUERY_ID"]
feature_cols = [c for c in full_df.columns if c not in drop_cols]

attack_families = [a for a in sorted(full_df["Attack"].unique()) if a != "Benign"]
print(f"Running Leave-One-Attack-Family-Out (LOAO) across {len(attack_families)} attack families...\n")
print(f"{'Held-Out Family':<18} | {'Unseen Flows':>12} | {'Caught':>10} | {'Zero-Day Recall':>15}")
print("-" * 64)

loao_results = []
for held_out in attack_families:
    train_subset = full_df[full_df["Attack"] != held_out]
    unseen_subset = full_df[full_df["Attack"] == held_out]

    X_tr, y_tr = train_subset[feature_cols], train_subset["Label"]
    X_unseen = unseen_subset[feature_cols]

    imbalance_ratio = (y_tr == 0).sum() / (y_tr == 1).sum()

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
    model.fit(X_tr, y_tr)

    probs = model.predict_proba(X_unseen)[:, 1]
    preds = (probs >= 0.5).astype(int)
    caught = int(preds.sum())
    total = int(len(X_unseen))
    zd_recall = float(recall_score(np.ones(total), preds))

    loao_results.append({
        "held_out_family": held_out,
        "unseen_samples": total,
        "caught": caught,
        "zero_day_recall": round(zd_recall, 4),
    })
    print(f"{held_out:<18} | {total:>12,} | {caught:>10,} | {zd_recall:>14.2%}")

mean_recall = float(np.mean([r["zero_day_recall"] for r in loao_results]))
print("-" * 64)
print(f"{'Macro Mean Recall':<18} | {'':>12} | {'':>10} | {mean_recall:>14.2%}")

reports_dir = Path("reports")
reports_dir.mkdir(exist_ok=True)
with open(reports_dir / "zeroday_loao.json", "w") as f:
    json.dump({"macro_mean_recall": round(mean_recall, 4), "per_family_loao": loao_results}, f, indent=2)

print("\nSUCCESS! Saved reports/zeroday_loao.json")
