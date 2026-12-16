# ⚙️ Factory Machine Predictive Maintenance System (UCI AI4I 2020)

An end-to-end, industry-oriented Machine Learning decision-support system for **Manufacturing** predictive maintenance. Built on the **UCI AI4I 2020 Predictive Maintenance Dataset** (10,000 machine cycles, 14 columns, ~3.39% failure rate), this project combines physics-based feature engineering, strict data-leakage prevention, an 11-model benchmark across 6 algorithm families, hyperparameter optimization, SHAP explainability, and an interactive Streamlit dashboard for plant engineers.

---

## 1. Industry Problem, Stakeholders & Expected Outcomes

### Problem & Industry Significance
Unplanned downtime on CNC milling and rotating manufacturing equipment halts entire production lines, costing industrial plants thousands of dollars per hour in lost throughput, scrapped workpieces, and emergency repair labor. Traditional **reactive maintenance** suffers full breakdown costs, while **fixed-interval preventive maintenance** replaces healthy tooling prematurely.

### Intended Users & Stakeholders
- **Plant Reliability Engineers:** Monitor live sensor telemetry, diagnose failure drivers via SHAP, and tune risk thresholds.
- **Maintenance Technicians:** Receive exact, subsystem-level preventive maintenance work orders (cooling, spindle drive, tooling, or chuck overstrain).
- **Shift Supervisors & Plant Managers:** Prioritize limited maintenance windows using **Expected Downtime Cost at Risk ($)** across the entire machine fleet.

### Proposed ML Solution & Measurable Outcomes
- **Leakage-Free Risk Scoring:** Predicts probability of machine failure strictly from pre-failure operational sensors (`Type`, `Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, `Tool wear`) and physics features.
- **Imbalance-Aware Thresholding:** Uses 5-fold stratified out-of-fold Precision-Recall optimization instead of naive accuracy (avoiding the 96.61% "always-predict-normal" accuracy trap).
- **Measurable Benefits:** High failure recall and precision on unseen machines, ranked fleet work-order lists, and quantified net expected savings comparing **Expected Downtime Cost at Risk** against **Planned PM Cost**.

---

## 2. Project Architecture

```text
├── app.py                        # 4-tab Streamlit Plant Engineer & Analytics Dashboard
├── data/
│   └── ai4i2020.csv              # Raw UCI AI4I 2020 dataset (10,000 rows, 14 columns)
├── src/
│   ├── features.py               # Leakage validation & physics feature engineering
│   ├── eda.py                    # Missing/outlier/distribution/correlation EDA & plots
│   ├── train.py                  # 11-model benchmark, 3-model tuning, leakage proof, SHAP
│   ├── explain.py                # Unified Tree/Linear/Kernel SHAP local & global explainers
│   └── maintenance_advisor.py    # Downtime Cost-at-Risk & exact PM action engine
├── tests/
│   └── test_pipeline.py          # Automated tests for leakage, physics, tuning & SHAP
├── artifacts/                    # Saved best_model.joblib, metrics JSONs, EDA & eval plots
└── requirements.txt
```

---

## 3. Methodology Highlights (Rubric Alignment)

### A. Dataset & Exploratory Data Analysis (`src/eda.py`)
- **Source:** UCI Machine Learning Repository — AI4I 2020 Predictive Maintenance Dataset (10,000 cycles, 0 missing values, 0 duplicates).
- **Target Imbalance:** `9,661` normal cycles (`96.61%`) vs `339` machine failures (`3.39%`).
- **Diagnostics:** Automated IQR outlier profiling, distribution overlays (Normal vs Failure), boxplots, and correlation heatmaps stored in `artifacts/eda/`.

### B. Preprocessing, Physics Features & Data Leakage Prevention (`src/features.py`)
- **Built-In Data Leakage Prevention:** The raw CSV includes 5 post-failure diagnostic flags (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) whose union matches `Machine failure` 99.7%–99.9% of the time, plus `UDI` and `Product ID`. Keeping them produces fake ~99.8% metrics. `engineer_features()` explicitly drops all 7 columns and `validate_no_leakage()` enforces this at runtime.
- **Physics-Based Feature Engineering:**
  - `Type_Quality`: Ordinal quality tier encoding (`L = 0, M = 1, H = 2`)
  - `Temp_Diff_K = Process temperature [K] - Air temperature [K]` (governs Heat Dissipation Failure `HDF`)
  - `Mechanical_Power_W = Torque [Nm] × (Rotational speed [rpm] × 2π / 60)` (governs Power Failure `PWF`, nominal 3,500–9,000 W)
  - `Tool_Strain_Nm_min = Torque [Nm] × Tool wear [min]` (governs Overstrain Failure `OSF`)
- **Zero-Leakage Scaling & Splitting:** Stratified 80/20 train/test split (`random_state=42`); `StandardScaler` is wrapped inside `sklearn.pipeline.Pipeline` so scaling statistics are fitted strictly on training folds.

### C. Model Benchmark (11 Models Across 6 Algorithm Families)
1. **Linear Models:** `Logistic Regression`, `SGD Logistic`
2. **Kernel / SVM:** `SVC (RBF)`
3. **Instance-Based:** `K-Nearest Neighbors`
4. **Probabilistic:** `Gaussian Naive Bayes`
5. **Trees & Ensembles:** `Decision Tree`, `Random Forest` (Bagging), `Extra Trees` (Randomized Bagging), `HistGradientBoosting` (Boosting), `XGBoost` (Regularized Boosting)
6. **Neural Networks:** `MLP Neural Network` (`MLPClassifier`)

### D. Hyperparameter Tuning & E. Evaluation / Explainability (`src/train.py`, `src/explain.py`)
- **Hyperparameter Tuning:** `RandomizedSearchCV` (5-fold `StratifiedKFold`, optimizing `average_precision` / PR-AUC) on **XGBoost**, **Random Forest**, and **MLP Neural Network**, reporting exact **Before vs After** metrics.
- **Winner Selection:** Selected strictly by 5-fold CV PR-AUC (never peeking at the held-out test set).
- **Explainability:** Global and per-machine local **SHAP** attributions identify the exact physical sensor drivers behind every failure alert.

---

## 4. Quickstart

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate EDA summary and plots
python -m src.eda

# 3. Train 11 baseline models, tune 3 models, verify leakage proof, and export artifacts
python -m src.train

# 4. Run automated verification suite
python -m unittest discover -s tests -v

# 5. Launch the interactive Streamlit Plant Engineer Dashboard
streamlit run app.py
```
