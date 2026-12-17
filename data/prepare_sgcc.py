import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

INPUT_CSV = "data/data.csv"
OUTPUT_NPZ = "data/SGCC_ZHENG_REAL_SPLIT_80_20.npz"
SEQ_LEN = 365
TEST_SIZE = 0.2
RANDOM_STATE = 42

df = pd.read_csv(INPUT_CSV)

labels = df["FLAG"].values.astype(np.int64)
feature_cols = [c for c in df.columns if c not in ["CONS_NO", "FLAG"]]
date_cols = sorted(feature_cols)[:SEQ_LEN]

X = df[date_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float32)

valid_mask = ~np.isnan(X).all(axis=1)
X = X[valid_mask]
y = labels[valid_mask]

X_df = pd.DataFrame(X)
X_df = X_df.interpolate(method="linear", axis=1, limit_direction="both")
X_df = X_df.fillna(0.0)
X = X_df.values.astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

np.savez_compressed(
    OUTPUT_NPZ,
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test,
)

print(f"Saved: {OUTPUT_NPZ}")
print(f"Train: {X_train.shape}, Anomalies: {int(y_train.sum())}")
print(f"Test:  {X_test.shape}, Anomalies: {int(y_test.sum())}")