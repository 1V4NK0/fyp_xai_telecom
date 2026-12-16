"""Side-by-side TreeSHAP vs. LIME explainability, latency, and local fidelity (R^2) comparison across Random Forest and XGBoost.

Reads: data/deepslice_data.csv, models/baseline_random_forest_model.joblib, models/xgboost_model.joblib
Outputs: outputs/figures/shap_vs_lime_*.png
"""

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

# Loads the XGBoost model and its encoder for the predicting labels (maps 0,1,2 back to URLLC, emBB, mMTC)
xgboost_model = joblib.load("models/xgboost_model.joblib")
xgb_label_encoder = joblib.load("models/xgb_label_encoder.joblib")

models_to_explain = {
    "RF": random_forest_model,
    "XGBoost": xgboost_model
}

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

# factory function to reuse one LIME pipeline for any passed model without duplicating code
def make_predict_fn(model):
    def predict_probabilites(numpy_batch):
        batch_dataframe = pd.DataFrame(numpy_batch, columns=feature_names)
        return model.predict_proba(batch_dataframe)
    return predict_probabilites

class_names = list(random_forest_model.classes_)

comparison_results = []

for model_name, current_model in models_to_explain.items():
    # build a TreeSHAP explainer and LIME prediction wrapper function specific to the current model
    shap_explainer = shap.TreeExplainer(current_model)
    current_prediction_fn = make_predict_fn(current_model)
    model_tag = model_name.lower()

    for slice_tag, use_case_name in sample_cases.items():
        row_index = network_dataframe[network_dataframe["Use Case"] == use_case_name].index[0]
        packet_array = X_encoded_inputs.loc[row_index].values
        packet_dataframe = X_encoded_inputs.loc[[row_index]]

        # track completion time for LIME explaining 
        lime_start = time.time()
        lime_explanation = lime_explainer.explain_instance(
            data_row=packet_array,
            predict_fn=current_prediction_fn,
            num_features=8,
            top_labels=1
        )
        lime_complete_time = (time.time() - lime_start) * 1000

        # track completion time for SHAP explaining
        shap_start = time.time()
        shap_values = shap_explainer(packet_dataframe)
        shap_complete_time = (time.time() - shap_start) * 1000

        predicted_label_idx = lime_explanation.top_labels[0]
        predicted_slice = class_names[predicted_label_idx]

        # extract top 8 SHAP contributions and labels each 
        shap_all_contributions = pd.Series(shap_values.values[0, :, predicted_label_idx], index=feature_names)
        top_shap_contributions = shap_all_contributions.reindex(shap_all_contributions.abs().sort_values().tail(8).index)
        top_shap_feature = top_shap_contributions.index[-1]
        top_shap_contributions.index = [f"{packet_dataframe.iloc[0][col]:g} = {col}" for col in top_shap_contributions.index]

        # extract top 8 LIME features and reverses the order so the #1 features is at the top
        lime_pairs = lime_explanation.as_list(label=predicted_label_idx)
        top_lime = pd.Series({rule: weight for rule, weight in lime_pairs}).iloc[::-1]

        # Saves side-by-side SHAP vs LIME comparison plot per model and slice.
        compare_figure, axes = plt.subplots(1, 2, figsize=(16, 5.5), layout="constrained")
        shap_colors = ["#ff0051" if val > 0 else "#008bfb" for val in top_shap_contributions]
        lime_colors = ["#2ca02c" if val > 0 else "#d62728" for val in top_lime]

        top_shap_contributions.plot(kind="barh", ax=axes[0], color=shap_colors)
        axes[0].axvline(0, color="black", linewidth=0.8)
        axes[0].set_title(f"{model_name} TreeSHAP Top 8 ({shap_complete_time:.1f} ms)", fontweight="bold")
        axes[0].set_xlabel("SHAP Value (Contribution to Prediction)")

        top_lime.plot(kind="barh", ax=axes[1], color=lime_colors)
        axes[1].axvline(0, color="black", linewidth=0.8)
        axes[1].set_title(f"{model_name} LIME Top 8 ({lime_complete_time:.1f} ms | R^2 = {lime_explanation.score:.2f})", fontweight="bold")
        axes[1].set_xlabel("LIME Surrogate Weight")

        compare_figure.suptitle(f"{model_name} — SHAP vs. LIME: {use_case_name} -> {predicted_slice}", fontsize=13, fontweight="bold")
        compare_figure.savefig(f"outputs/figures/shap_vs_lime_{model_tag}_{slice_tag}.png", dpi=300, bbox_inches="tight")
        plt.close(compare_figure)

        # log metrics into a list so we can print RF vs XGBoost comparison table at the end
        comparison_results.append({
            "Model": model_name,
            "Use_Case": use_case_name,
            "Slice": predicted_slice,
            "TreeSHAP_ms": round(shap_complete_time, 2),
            "LIME_ms": round(lime_complete_time, 1),
            "LIME_R2": round(lime_explanation.score, 4),
            "Top_SHAP": top_shap_feature,
            "Top_LIME": lime_pairs[0][0]
        })

print("\n=== Random Forest vs. XGBoost XAI Comparison ===")
print(pd.DataFrame(comparison_results).to_string(index=False))



