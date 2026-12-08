import time
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
import shap

# Loads the dataset and recreates the exact 23 encoded columns used when baseline Random Forest was trained.
network_dataframe = pd.read_csv("data/deepslice_data.csv", index_col=0)
X_encoded_inputs = pd.get_dummies(network_dataframe.drop(columns=["slice Type"]), dtype=int)

# Loads the saved Random Forest classifier and exact training column order (prevents column mismatch).
random_forest_model = joblib.load("models/baseline_random_forest_model.joblib")
feature_names = joblib.load("models/model_features.joblib")

# Ensures columns match the exact order the saved Random Forest expects.
X_encoded_inputs = X_encoded_inputs[feature_names]

# Initializes LIME's tabular explainer using training-set column statistics to know realistic feature ranges.
# random_state=42 makes LIME's random perturbations reproducible across runs.
lime_explainer = LimeTabularExplainer(
    training_data=X_encoded_inputs.values,
    feature_names=list(feature_names),
    class_names=list(random_forest_model.classes_),
    mode="classification",
    random_state=42,
)
print("LIME explainer ready! Classes:", list(random_forest_model.classes_))

# Same two use cases as our SHAP plots so we can compare LIME vs SHAP on identical packets.
sample_cases = {"urllc": "Healthcare", "embb": "Smartphone"}

# TreeSHAP explainer initialized once (matches how SHAP explains this Random Forest in production).
shap_explainer = shap.TreeExplainer(random_forest_model)