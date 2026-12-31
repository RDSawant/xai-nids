import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

raw_file = Path("data/raw/NF-UNSW-NB15-V2.parquet")

if not raw_file.exists():
    print(f"ERROR: Could not find {raw_file}. Check the filename in data/raw/!")
    exit()

print("Loading dataset...")
df = pd.read_parquet(raw_file)

print(f"\n--- RAW DATA SUMMARY ---")
print(f"Total rows (network connections): {len(df):,}")
print(f"Total columns (features): {df.shape[1]}")
print(f"Columns: {df.columns.tolist()}")
print("\nBreakdown of Traffic Types (Benign vs Attacks):")
print(df["Attack"].value_counts())

# Drop topology-specific IPs/ports so the model learns attack behavior rather than memorizing lab IPs
cols_to_drop = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "DNS_QUERY_ID"]
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# Remove broken numbers (infinity or missing values) and exact duplicate rows
df = df.replace([np.inf, -np.inf], np.nan).dropna()
df = df.drop_duplicates().reset_index(drop=True)

print(f"\nRows remaining after cleaning & removing duplicates: {len(df):,}")

# Hide ALL 'Backdoor' attacks from training to test zero-day generalization later
unseen_attack = "Backdoor"
zeroday_df = df[df["Attack"] == unseen_attack].copy()
known_df = df[df["Attack"] != unseen_attack].copy()

# Split known traffic into 80% Training and 20% Testing
train_df, test_df = train_test_split(
    known_df, test_size=0.2, random_state=42, stratify=known_df["Attack"]
)

out_dir = Path("data/processed")
out_dir.mkdir(parents=True, exist_ok=True)

train_df.to_parquet(out_dir / "train.parquet", index=False)
test_df.to_parquet(out_dir / "test_known.parquet", index=False)
zeroday_df.to_parquet(out_dir / "test_zeroday.parquet", index=False)

print("\nSUCCESS! Saved 3 clean files in data/processed/:")
print(f"  1. train.parquet        ({len(train_df):,} rows) -> Used to teach the AI")
print(f"  2. test_known.parquet   ({len(test_df):,} rows) -> Used to grade the AI on known attacks")
print(f"  3. test_zeroday.parquet ({len(zeroday_df):,} rows) -> Hidden '{unseen_attack}' attacks for zero-day testing")

