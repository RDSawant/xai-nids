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

drop_cols = ["Label", "Attack", "DNS_QUERY_ID"]
feature_cols = [c for c in full_df.columns if c not in drop_cols]

attack_families = [a for a in sorted(full_df["Attack"].unique()) if a != "Benign"]
print(f"Running Leave-One-Attack-Family-Out (LOAO) with Benign FPR across {len(attack_families)} families...\n")
print(f"{'Held-Out Family':<18} | {'Unseen Flows':>12} | {'Caught':>10} | {'Zero-Day Recall':>15} | {'Benign FPR':>10}")
print("-" * 77)

loao_results = []
total_caught = 0
total_unseen = 0

for held_out in attack_families:
    # Train on all non-held-out attacks + training benign flows (excluding benign_test_df to prevent overlap)
    train_attacks = full_df[(full_df["Label"] == 1) & (full_df["Attack"] != held_out)]
    train_benign = train_df[train_df["Label"] == 0]
    train_subset = pd.concat([train_benign, train_attacks], ignore_index=True)

    unseen_subset = full_df[full_df["Attack"] == held_out]

    X_tr, y_tr = train_subset[feature_cols], train_subset["Label"]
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

    # 1. Zero-day recall on held-out attack family
    probs_zd = model.predict_proba(unseen_subset[feature_cols])[:, 1]
    preds_zd = (probs_zd >= 0.5).astype(int)
    caught = int(preds_zd.sum())
    total = int(len(unseen_subset))
    zd_recall = float(recall_score(np.ones(total), preds_zd))

    # 2. False Positive Rate on held-out benign test flows
    probs_ben = model.predict_proba(benign_test_df[feature_cols])[:, 1]
    preds_ben = (probs_ben >= 0.5).astype(int)
    ben_fpr = float(preds_ben.mean())

    total_caught += caught
    total_unseen += total

    loao_results.append({
        "held_out_family": held_out,
        "unseen_samples": total,
        "caught": caught,
        "zero_day_recall": round(zd_recall, 4),
        "benign_fpr": round(ben_fpr, 6),
    })
    print(f"{held_out:<18} | {total:>12,} | {caught:>10,} | {zd_recall:>14.2%} | {ben_fpr:>9.2%}")

macro_recall = float(np.mean([r["zero_day_recall"] for r in loao_results]))
pooled_recall = float(total_caught / total_unseen)
mean_fpr = float(np.mean([r["benign_fpr"] for r in loao_results]))

print("-" * 77)
print(f"{'Macro Mean (9 Fam)':<18} | {'':>12} | {'':>10} | {macro_recall:>14.2%} | {mean_fpr:>9.2%}")
print(f"{'Pooled (Flow-Wtd)':<18} | {total_unseen:>12,} | {total_caught:>10,} | {pooled_recall:>14.2%} | {mean_fpr:>9.2%}")

reports_dir = Path("reports")
reports_dir.mkdir(exist_ok=True)
with open(reports_dir / "zeroday_loao.json", "w") as f:
    json.dump({
        "macro_mean_recall": round(macro_recall, 4),
        "pooled_flow_weighted_recall": round(pooled_recall, 4),
        "total_caught": total_caught,
        "total_unseen_flows": total_unseen,
        "mean_benign_fpr": round(mean_fpr, 6),
        "per_family_loao": loao_results,
    }, f, indent=2)

print("\nSUCCESS! Updated reports/zeroday_loao.json")
