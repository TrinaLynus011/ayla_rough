"""
train_lifespan.py
-----------------
Trains a regression model to predict the *remaining lifespan* (in years)
based on patient clinical features.

Output:
 - Model saved as models/rf_lifespan.joblib
 - Evaluation metrics printed
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# =====================================================
# 1️⃣ Load dataset
# =====================================================
CSV = "clinical_data.csv"  # make sure it's in same directory
df = pd.read_csv(CSV)

os.makedirs("models", exist_ok=True)

# =====================================================
# 2️⃣ Prepare dataset
# =====================================================
# Select numeric / relevant columns (adjust as needed)
FEATURES = [
    "age", "bmi", "systolic_bp", "diastolic_bp",
    "glucose", "cholesterol", "creatinine",
    "diabetes", "hypertension"
]

# Add a synthetic target (years_left)
# For testing/demo purposes only
# You can later replace this with actual survival data
np.random.seed(42)
df["years_left"] = np.maximum(
    1,
    np.random.normal(15 - (df["age"] / 10) + np.random.randn(len(df)) * 2, 3)
)

# =====================================================
# 3️⃣ Preprocess
# =====================================================
X = df[FEATURES].copy()
y = df["years_left"].values

# Fill missing and standardize
X = X.fillna(X.median())
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =====================================================
# 4️⃣ Train model
# =====================================================
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    max_depth=10,
    min_samples_split=4
)
model.fit(X_train, y_train)

# =====================================================
# 5️⃣ Evaluate
# =====================================================
preds = model.predict(X_test)
r2 = r2_score(y_test, preds)
mae = mean_absolute_error(y_test, preds)

print("✅ Lifespan model trained successfully!")
print(f"R² Score: {r2:.3f}")
print(f"Mean Absolute Error: {mae:.2f} years")

# =====================================================
# 6️⃣ Save model
# =====================================================
joblib.dump(model, "models/rf_lifespan.joblib")
print("💾 Model saved to: models/rf_lifespan.joblib")

# Optionally, save scaler for consistent dashboard scaling
joblib.dump(scaler, "models/scaler_lifespan.joblib")
print("💾 Scaler saved to: models/scaler_lifespan.joblib")
