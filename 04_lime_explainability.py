import time
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer

# Loads the dataset and recreates the exact 23 encoded columns used when baseline Random Forest was trained.
network_dataframe = pd.read_csv("data/deepslice_data.csv", index_col=0)
X_encoded_inputs = pd.get_dummies(network_dataframe.drop(columns=["slice Type"]), dtype=int)

# Loads the saved Random Forest classifier and exact training column order (prevents column mismatch).
random_forest_model = joblib.load("models/baseline_random_forest_model.joblib")
feature_names = joblib.load("models/model_features.joblib")

# Ensures columns match the exact order the saved Random Forest expects.
X_encoded_inputs = X_encoded_inputs[feature_names]

