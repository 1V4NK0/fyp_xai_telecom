"""Trains an XGBoost classifier on the same 80/20 split and 23-feature schema as the baseline Random Forest.

Reads: data/deepslice_data.csv, models/model_features.joblib
Outputs: models/xgboost_model.joblib, models/xgb_label_encoder.joblib
"""

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# Loads DeepSlice CSV and applies the exact same One-Hot Encoding used for baseline Random Forest.
network_dataframe = pd.read_csv("data/deepslice_data.csv", index_col=0)
X_encoded_inputs = pd.get_dummies(network_dataframe.drop(columns=["slice Type"]), dtype=int)

# Loads the saved 23-column order so XGBoost and Random Forest share an identical input schema in 04_lime_explainability.py.
feature_names = joblib.load("models/model_features.joblib")
X_encoded_inputs = X_encoded_inputs[feature_names]

# XGBoost requires integer class labels (0, 1, 2) instead of text strings ("URLLC", "eMBB", "mMTC").
# LabelEncoder returns integer codes and remembers the original class names in .classes_.
label_encoder = LabelEncoder()
y_encoded_target = label_encoder.fit_transform(network_dataframe["slice Type"])

# Uses the exact same stratified 80/20 split (random_state=42) as 02_train_baseline_model.py for a fair comparison.
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded_inputs, y_encoded_target, test_size=0.2, random_state=42, stratify=y_encoded_target
)

# Trains 100 boosted decision trees sequentially (each fixing prior errors); eval_metric="mlogloss" avoids warnings.
xgb_model = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss",
)
xgb_model.fit(X_train, y_train)

# Evaluates on the unseen 20% test set and prints per-slice Precision/Recall/F1 using original slice names.
y_predictions = xgb_model.predict(X_test)
print(f"XGBoost Test Accuracy: {accuracy_score(y_test, y_predictions):.4f}")
print(classification_report(y_test, y_predictions, target_names=label_encoder.classes_))

# Saves both the trained XGBoost model and label_encoder so 04_lime_explainability.py can load & decode predictions cleanly.
joblib.dump(xgb_model, "models/xgboost_model.joblib")
joblib.dump(label_encoder, "models/xgb_label_encoder.joblib")
print("Saved: models/xgboost_model.joblib and models/xgb_label_encoder.joblib")