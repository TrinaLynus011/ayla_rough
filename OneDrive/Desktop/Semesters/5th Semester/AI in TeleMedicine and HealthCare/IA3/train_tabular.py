# train_tabular.py
"""
Train a RandomForest classifier on processed data and save model + metrics.
"""

import joblib
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, classification_report, confusion_matrix

os.makedirs("models", exist_ok=True)

data = np.load("data/processed.npz", allow_pickle=True)
X_train = data['X_train']; X_test = data['X_test']
y_train = data['y_train']; y_test = data['y_test']
feature_names = list(data['feature_names'])

# Train a RandomForest (fast, interpretable with SHAP TreeExplainer)
clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1)
clf.fit(X_train, y_train)

# Predictions & metrics
y_proba = clf.predict_proba(X_test)[:,1]
y_pred = (y_proba >= 0.5).astype(int)

auc = roc_auc_score(y_test, y_proba)
auprc = average_precision_score(y_test, y_proba)
acc = accuracy_score(y_test, y_pred)

print("AUC-ROC: %.4f, AUPRC: %.4f, ACC: %.4f" % (auc, auprc, acc))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model and metadata
joblib.dump(clf, "models/rf_mortality.joblib")
np.savez_compressed("models/metadata.npz", feature_names=np.array(feature_names))

print("Saved model to models/rf_mortality.joblib")


