# explain_tabular.py
"""
Explain trained tabular model using SHAP.
Ensures feature and SHAP value alignment.
"""

import numpy as np
import shap
import joblib
import matplotlib.pyplot as plt

# === Load model and processed data ===
model = joblib.load("models/model.joblib")
data = np.load("data/processed.npz", allow_pickle=True)

X_test = data["X_test"]
y_test = data["y_test"]
feature_names = data["feature_names"].tolist()

print(f"Loaded model and test data: {X_test.shape[1]} features")

# === Pick a sample for explanation ===
X_sample = X_test[:100]  # explain first 100 rows (or fewer)

# === SHAP Explainer (Tree or Generic) ===
try:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
except Exception as e:
    print("⚠️ TreeExplainer failed, switching to KernelExplainer...", e)
    background = X_test[np.random.choice(X_test.shape[0], 50, replace=False)]
    explainer = shap.KernelExplainer(model.predict_proba, background)
    shap_values = explainer.shap_values(X_sample)

# === Handle binary classifier case ===
# shap_values can be a list for [class0, class1]
if isinstance(shap_values, list):
    shap_values = shap_values[1]  # focus on positive class

# === Ensure correct shape ===
if shap_values.shape[1] != X_sample.shape[1]:
    print(f"⚠️ Adjusting shape: SHAP {shap_values.shape} vs X {X_sample.shape}")
    min_cols = min(shap_values.shape[1], X_sample.shape[1])
    shap_values = shap_values[:, :min_cols]
    X_sample = X_sample[:, :min_cols]
    feature_names = feature_names[:min_cols]

# === Summary Plot ===
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, features=X_sample, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig("data/shap_summary.png", dpi=300)
plt.close()

print("\n✅ SHAP summary saved to data/shap_summary.png")
