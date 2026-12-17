# Explainable AI (xAI) for Automated Telecom Networks (`fyp_xai_telecom`)

> **Level 8 Final Year Project & Minor Dissertation**  
> Department of Computer Science & Applied Physics — Atlantic Technological University (ATU)  
> **Student:** Ivan Cherkes | **Academic Supervisor:** Dr. John Healy | **Industry Context:** Ericsson

---

## Overview

Modern 5G and emerging 6G networks rely on machine learning for automated radio resource management, traffic steering, and dynamic **network slicing** (`eMBB`, `URLLC`, `mMTC`). Because standard ML classifiers act as opaque black boxes, telecommunications operators require transparent, auditable, and fast explanations before trusting automated decisions in production SLA environments.

This project investigates and benchmarks post-hoc **Explainable Artificial Intelligence (xAI)** frameworks—primarily **SHAP** (SHapley Additive exPlanations) and **LIME** (Local Interpretable Model-Agnostic Explanations)—on 5G network slicing telemetry.

### Key Research Objectives
1. **Model Diversity & Rigour:** Evaluate and compare multiple ML classifier families (**Random Forest**, **AdaBoost**, **SVM**, **MLP**, **Naive Bayes**, **K-Nearest Neighbors**) using **Stratified N-Fold Cross-Validation**.
2. **Robustness & Generalisation:** Investigate baseline overfitting on clean simulated telemetry via **controlled noise stress-testing** and deeper Exploratory Data Analysis (EDA).
3. **xAI Benchmarking (SHAP vs. LIME):** Compare explanation fidelity, feature attribution agreement, execution latency (ms/sample), and perturbation stability across model types.
4. **Interactive Inspection:** Deliver a prototype dashboard (Streamlit) allowing telecom engineers to inspect per-slice predictions alongside live local explanations.

---

## Dataset & Provenance

* **File:** `data/deepslice_data.csv`
* **Scale:** 63,167 records | 0 missing values | 8 input features (`Use Case`, `LTE/5g Category`, `Technology Supported`, `Day`, `Time`, `GBR`, `Packet Loss Rate`, `Packet delay`)
* **Target (`slice Type`):**
  * `eMBB` (Enhanced Mobile Broadband): 33,599 rows (53.19%)
  * `URLLC` (Ultra-Reliable Low-Latency Communication): 14,784 rows (23.40%)
  * `mMTC` (Massive Machine-Type Communications): 14,784 rows (23.40%)
* **Download Source (Kaggle Mirror):** https://www.kaggle.com/datasets/puspakmeher/networkslicing/data
* **Academic Origin:** DeepSlice benchmark dataset — *"DeepSlice: A Deep Learning Approach to Network Slicing in 5G Cellular Networks"* (Thantharate et al.)
* **Note on Trustworthiness & Limitations:** DeepSlice is a **simulated** 5G telemetry benchmark built around 3GPP QoS profiles rather than live Ericsson production traffic. Its deterministic synthetic rules explain why an unperturbed baseline Random Forest achieves 100% test accuracy—motivating the cross-validation, expanded EDA, and noise-injection robustness experiments in this repository.

---

## Repository Structure

```text
fyp_xai_telecom/
├── 01_data_exploration.py                # Initial EDA & per-slice summary statistics
├── 02_train_baseline_model.py            # Stratified 80/20 split, One-Hot Encoding & RF baseline
├── 03_shap_explainability.py             # TreeSHAP local waterfall visualisations
├── data/
│   ├── deepslice_data.csv                # DeepSlice 5G network slicing dataset
│   └── slice_type_summary.csv            # Generated summary statistics table
├── models/
│   ├── baseline_random_forest_model.joblib
│   └── model_features.joblib
├── outputs/
│   └── figures/                          # Saved SHAP waterfall visualisations (.png)
├── scrapbook/
│   └── 2026-11-10_ericsson_meeting_notes.txt  # Ideas, meeting logs, and experiment backlog
├── PROJECT_PROGRESS_LOG.md               # Milestone & assessment tracking
├── project_context_technical_blueprint.md
└── README.md
```

---

## Technology Stack

* **Language:** Python 3.11+ (developed on Python 3.13)
* **Data & ML:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `joblib`
* **Explainability:** `shap`, `lime`
* **Visualisation:** `matplotlib`, `seaborn`

---

## Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com/1V4NK0/fyp_xai_telecom.git
   cd fyp_xai_telecom
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate        # macOS / Linux
   # venv\Scripts\activate         # Windows (Command Prompt)
   ```

3. **Install system & Python dependencies:**
   * **macOS only (required for `xgboost`):**
     ```bash
     brew install libomp
     ```
   * **Install Python packages:**
     ```bash
     pip install --upgrade pip
     pip install pandas numpy scikit-learn xgboost shap lime matplotlib seaborn joblib
     ```

4. **Run the scripts from the project root** (so `data/`, `models/`, and `outputs/` paths resolve correctly):
   ```bash
   python src/01_data_exploration.py
   python src/01b_detailed_eda.py
   python src/02_train_baseline_model.py
   python src/02c_model_comparison.py
   python src/02d_train_xgboost.py
   python src/03_shap_explainability.py
   python src/04_lime_and_shap_explainability_trees.py
   ```

---

## Progress & Roadmap

- [x] **Phase 1:** Initial Data Exploration (`src/01_data_exploration.py`) & summary export
- [x] **Phase 2:** Baseline Random Forest classifier (`src/02_train_baseline_model.py`)
- [x] **Phase 3 (Initial):** Local TreeSHAP Waterfall explainability (`src/03_shap_explainability.py`)
- [x] **Milestone:** Kickoff / Progress Review with Dr. John Healy & Ericsson Engineers (Juan Jose Agullo, Kalyan Desaraju)
- [x] **Phase 3b:** Dataset provenance verification (DeepSlice, IEEE Access 2019) & 10-phase detailed EDA (`src/01b_detailed_eda.py`)
- [x] **Phase 4:** 6-model 5-fold Stratified CV benchmark (RF, AdaBoost, SVM, MLP, Naive Bayes, KNN) & `0%`–`20%` Gaussian noise stress-test (`src/02c_model_comparison.py`)
- [x] **Phase 5:** XGBoost training (`src/02d_train_xgboost.py`) & side-by-side TreeSHAP vs. LIME benchmark across RF & XGBoost (`src/04_lime_and_shap_explainability_trees.py`)
- [x] **Milestone:** Ericsson Engineer Progress Update & Prototype Demo (December 2026)
- [ ] **Phase 6:** Christmas Seminar Presentation & Review (14 January 2027)
- [ ] **Phase 7:** Full 6-model XAI benchmark (`KernelSHAP` + `LIME` across AdaBoost, SVM, MLP, Naive Bayes, KNN) & global SHAP analysis (Semester 2)
- [ ] **Phase 8:** Explanation stability under noisy telemetry, interactive Streamlit dashboard & Minor Dissertation (LaTeX) (Semester 2)
