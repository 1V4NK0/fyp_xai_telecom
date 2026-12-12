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

# TreeSHAP explainer initialized once (matches how SHAP explains this Random Forest in production).
shap_explainer = shap.TreeExplainer(random_forest_model)

# factory function to reuse one LIME pipeline for any passed model without duplicating code
def make_predict_fn(model):
    def predict_probabilites(numpy_batch):
        batch_dataframe = pd.DataFrame(numpy_batch, columns=feature_names)
        return model.predict_proba(batch_dataframe)
    return predict_probabilites

for slice_tag, use_case_name in sample_cases.items():
    # Finds the first dataset row matching this Use Case and grabs its 23 encoded inputs.
    row_index = network_dataframe[network_dataframe["Use Case"] == use_case_name].index[0]
    packet_array = X_encoded_inputs.loc[row_index].values
    packet_dataframe = X_encoded_inputs.loc[[row_index]]

    # Times LIME explanation generation in milliseconds (real-time 5G latency check).
    # explain_instance generates ~5,000 perturbed samples, fits a local weighted Ridge surrogate,
    # and returns an Explanation object containing top_labels, local fidelity (.score), and feature weights.
    lime_start = time.time()
    lime_explanation = lime_explainer.explain_instance(
        data_row=packet_array,
        predict_fn=predict_probabilities,
        num_features=8,
        top_labels=1,
    )
    lime_ms = (time.time() - lime_start) * 1000

    # Times TreeSHAP on the exact same single packet in milliseconds for a fair speed comparison.
    shap_start = time.time()
    shap_values = shap_explainer(packet_dataframe)
    shap_ms = (time.time() - shap_start) * 1000

    # Gets the top predicted slice index and its text label (e.g., "URLLC" or "eMBB").
    predicted_label_idx = lime_explanation.top_labels[0]
    predicted_slice = random_forest_model.classes_[predicted_label_idx]

    print(f"\n=== {use_case_name} Packet -> Predicted: {predicted_slice} ===")
    print(f"LIME Local Fidelity (R^2): {lime_explanation.score:.4f} | LIME Time: {lime_ms:.1f} ms | TreeSHAP Time: {shap_ms:.1f} ms")
    print("Top LIME Feature Rules:", lime_explanation.as_list(label=predicted_label_idx))

    # Converts LIME's explanation into a Matplotlib Figure object (green = supports slice, red = opposes slice).
    lime_figure = lime_explanation.as_pyplot_figure(label=predicted_label_idx)
    lime_figure.suptitle(f"LIME Local Explanation ({use_case_name} -> {predicted_slice})", fontsize=11, fontweight="bold")
    lime_figure.savefig(f"outputs/figures/lime_explanation_{slice_tag}.png", dpi=300, bbox_inches="tight")
    plt.close(lime_figure)
    print(f"Saved: outputs/figures/lime_explanation_{slice_tag}.png")

        # Extracts the 23 SHAP values for sample 0 and predicted slice, then keeps the top 8 by absolute impact.
    # Sorted smallest-to-largest so barh draws the strongest feature right at the top of the chart.
    shap_series = pd.Series(shap_values.values[0, :, predicted_label_idx], index=feature_names)
    top_shap = shap_series.reindex(shap_series.abs().sort_values().tail(8).index)

    # Builds "value = feature_name" labels matching SHAP's official waterfall plots (e.g., "100 = Packet delay").
    # :g formats whole numbers cleanly ("1", "100") while keeping tiny floats exact ("1e-06").
    top_shap.index = [f"{packet_dataframe.iloc[0][col]:g} = {col}" for col in top_shap.index]

    # Converts LIME's top-8 (rule, weight) list into a Series and reverses order (.iloc[::-1]) so #1 sits at the top.
    lime_pairs = lime_explanation.as_list(label=predicted_label_idx)
    top_lime = pd.Series({rule: weight for rule, weight in lime_pairs}).iloc[::-1]

    # Creates one 1x2 figure comparing SHAP (left) and LIME (right) side by side with generous spacing (wspace).
    compare_figure, axes = plt.subplots(1, 2, figsize=(16, 5.5), layout="constrained")
    shap_colors = ["#ff0051" if val > 0 else "#008bfb" for val in top_shap]
    lime_colors = ["#2ca02c" if val > 0 else "#d62728" for val in top_lime]

    top_shap.plot(kind="barh", ax=axes[0], color=shap_colors)
    axes[0].axvline(0, color="black", linewidth=0.8)
    axes[0].set_title(f"TreeSHAP Top 8 ({shap_ms:.1f} ms)", fontweight="bold")
    axes[0].set_xlabel("SHAP Value (Contribution to Prediction)")

    top_lime.plot(kind="barh", ax=axes[1], color=lime_colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title(f"LIME Top 8 ({lime_ms:.1f} ms | R^2 = {lime_explanation.score:.2f})", fontweight="bold")
    axes[1].set_xlabel("LIME Surrogate Weight")

    compare_figure.suptitle(f"SHAP vs. LIME Comparison: {use_case_name} -> {predicted_slice}", fontsize=13, fontweight="bold")
    # plt.subplots_adjust(wspace=0.65, top=0.86)
    compare_figure.savefig(f"outputs/figures/shap_vs_lime_{slice_tag}.png", dpi=300, bbox_inches="tight")
    plt.close(compare_figure)
    print(f"Saved: outputs/figures/shap_vs_lime_{slice_tag}.png")