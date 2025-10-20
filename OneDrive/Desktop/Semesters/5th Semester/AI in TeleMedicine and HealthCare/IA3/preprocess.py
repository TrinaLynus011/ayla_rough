# preprocess.py
"""
Preprocess clinical_data.csv:
 - Cleans, encodes, scales
 - Automatically maps mismatched column names
 - Saves data/processed.npz and data/raw_test.csv
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

os.makedirs("data", exist_ok=True)

CSV = "clinical_data.csv"  # place this in same folder
df = pd.read_csv(CSV)

# --- Ensure patient_id exists ---
if "patient_id" not in df.columns:
    df["patient_id"] = np.arange(len(df)) + 1  # auto-generate IDs

# --- Expected features ---
expected_cols = [
    "age", "sex", "bmi",
    "systolic_bp", "diastolic_bp",
    "glucose", "cholesterol", "creatinine",
    "diabetes", "hypertension", "diagnosis",
    "readmission30", "mortality"
]

# --- Common name variants ---
alt_names = {
    "age": ["age", "patient_age"],
    "sex": ["sex", "gender"],
    "bmi": ["bmi", "body_mass_index"],
    "systolic_bp": ["systolic", "sbp", "systolic_bp"],
    "diastolic_bp": ["diastolic", "dbp", "diastolic_bp"],
    "glucose": ["glucose", "blood_glucose"],
    "cholesterol": ["cholesterol", "chol"],
    "creatinine": ["creatinine", "creatinine_mg_dl"],
    "diabetes": ["diabetes", "has_diabetes"],
    "hypertension": ["hypertension", "has_hypertension"],
    "diagnosis": ["diagnosis", "diag"],
    "readmission30": ["readmission", "readmission30", "readmit30"],
    "mortality": ["mortality", "death", "died"]
}

cols_lower = {c.lower(): c for c in df.columns}
col_map = {}

for key, alts in alt_names.items():
    found = None
    for cand in alts:
        if cand.lower() in cols_lower:
            found = cols_lower[cand.lower()]
            break
    if found:
        col_map[key] = found
    else:
        print(f"⚠️ Warning: '{key}' not found, filling with default 0 values.")
        df[key] = 0
        col_map[key] = key

# Select and rename features
df2 = df[[col_map[k] for k in col_map]].rename(columns={col_map[k]: k for k in col_map})

# --- Add patient_id back for dashboard ---
df2["patient_id"] = df["patient_id"]

# --- Cleaning and Encoding ---
if df2["sex"].dtype == object:
    df2["sex"] = df2["sex"].str.lower().map({
        "male": 1, "m": 1, "female": 0, "f": 0
    }).fillna(0).astype(int)

df2["diagnosis"] = df2["diagnosis"].astype(str).fillna("Unknown")
df2["diagnosis_code"] = pd.Categorical(df2["diagnosis"]).codes

for c in ["diabetes", "hypertension", "readmission30", "mortality"]:
    if df2[c].dtype == object:
        df2[c] = df2[c].str.lower().map({
            "yes": 1, "y": 1, "true": 1, "1": 1,
            "no": 0, "n": 0, "false": 0, "0": 0
        }).fillna(0).astype(int)
    else:
        df2[c] = df2[c].fillna(0).astype(int)

num_cols = ["age", "bmi", "systolic_bp", "diastolic_bp", "glucose", "cholesterol", "creatinine"]
for c in num_cols:
    df2[c] = pd.to_numeric(df2[c], errors="coerce").fillna(df2[c].median())

# --- Feature set and target ---
FEATURES = [
    "age", "sex", "bmi", "systolic_bp", "diastolic_bp",
    "glucose", "cholesterol", "creatinine",
    "diabetes", "hypertension", "diagnosis_code"
]
TARGET = "mortality"

X = df2[FEATURES].values
y = df2[TARGET].values

# --- Split ---
X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
    X, y, df2.index.values, test_size=0.2, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
)

# --- Scale numeric columns ---
scaler = StandardScaler()
numeric_idx = [FEATURES.index(c) for c in num_cols if c in FEATURES]
X_train[:, numeric_idx] = scaler.fit_transform(X_train[:, numeric_idx])
X_test[:, numeric_idx] = scaler.transform(X_test[:, numeric_idx])

# --- Save outputs ---
np.savez_compressed(
    "data/processed.npz",
    X_train=X_train, X_test=X_test,
    y_train=y_train, y_test=y_test,
    feature_names=np.array(FEATURES),
    idx_test=idx_test
)
df2.loc[idx_test].to_csv("data/raw_test.csv", index=False)

print("\n✅ Preprocessing complete!")
print("➡ Saved processed data to data/processed.npz")
print("➡ Saved raw test set to data/raw_test.csv")
print(f"Detected columns: {col_map}")
