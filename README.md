# Bank Loan Default Risk Modeling

This project builds a production-ready **credit risk prediction system** for bank loan default detection, based on the Home Credit Default Risk dataset. It covers the full lifecycle from data exploration and feature engineering to model selection, calibration, statistical inference, and deployment as a scalable HTTP API on **Google Cloud Run**.

---

## Dataset

- **Source**: Kaggle — Home Credit Default Risk  
- **Core files used** (joined into a feature store):
  - `application_train.csv`, `application_test.csv`
  - `bureau.csv`, `bureau_balance.csv`
  - `previous_application.csv`
  - `POS_CASH_balance.csv`
  - `installments_payments.csv`
  - `credit_card_balance.csv`
- **Feature store artifacts**:
  - Engineered feature tables (e.g. `bureau_features_v2.parquet`, `prev_features_v3_opt.parquet`, etc.)
  - Final merged feature matrix: `features.parquet` (for training) and `features_deploy.parquet` (for deployment)
  - Raw schema: `raw_schema.json` (789 input features)

The target variable is **`TARGET`** (1 = default, 0 = non-default).

---

## Objective

The goal is to predict **loan default risk** for retail bank clients and provide:

1. A **high-performing, calibrated default probability model** suitable for decision support.  
2. An **API-based service** that banks can call for both real-time and batch credit risk scoring.  
3. Transparent, auditable modeling with statistical inference and explainability.

---

## Methodology

### 1. Exploratory Data Analysis (EDA)

- Inspected distributions, missingness, and class imbalance in `TARGET`.
- Analyzed key relationships:
  - Default rate vs. income, credit amount, age, employment duration.
  - External scores (`EXT_SOURCE_*`) vs. default probability.
- Checked correlations and target-encoded behavior across categorical variables (e.g., `NAME_EDUCATION_TYPE`, `NAME_HOUSING_TYPE`).
- Identified high-leakage or redundant features and removed or transformed them.

### 2. Feature Engineering

The feature pipeline (implemented in `feature_engineering.py` and cached under `utils/fe_cache`) performs:

- **Table joins** across bureau, previous applications, POS, installments, and card balances.
- Aggregations such as:
  - Number of previous loans, active loans, overdue amounts.
  - Payment behaviors (DPD, late payments, repayment ratios).
  - Utilization ratios and credit-to-income relationships.
- Outlier handling and transformations for highly skewed financial variables.
- Consistent feature schemas saved as:
  - `features.parquet` / `features_deploy.parquet`
  - `features.schema.json` / `raw_schema.json`

All of this is orchestrated in the main notebook `BANK.ipynb` via a cached EDA/FE framework (`utils.py`).

### 3. Statistical Inference

- Defined the **target population** as Home Credit loan applicants.
- Used **bootstrap-based** statistical inference to:
  - Compare models on PR-AUC and ROC-AUC with confidence intervals.
  - Assess whether small differences in performance (e.g., ensemble vs. best single model) are likely due to noise.
- Applied **paired bootstrap tests** on the holdout set to compare:
  - Best tuned single model vs. equal-weight ensemble.
- Constructed confidence intervals around key performance metrics to quantify uncertainty, not just point estimates.

### 4. Modeling and Model Selection

Models were trained and evaluated against a **stratified holdout set** with cross-validation using a shared evaluation framework:

- Baseline:
  - Logistic Regression (SAGA + ElasticNet, sparse features)
- Gradient boosting models:
  - XGBoost (baseline and tuned)
  - LightGBM (baseline and tuned)
  - CatBoost (tuned via custom wrapper)
- AutoML:
  - FLAML (300s budget as an additional baseline)
- Ensemble:
  - **Equal-weight soft-vote ensemble** over tuned gradient boosting models:
    - `xgb_tuned`, `lgb_tuned`, `cb_tuned`

Hyperparameter tuning for XGBoost and LightGBM was done with **Optuna**, optimizing **PR-AUC** with cross-validation, using class weighting to handle class imbalance.

Primary metric: **PR-AUC on the holdout set**, due to the imbalanced target and business focus on identifying true defaulters.

---

## Final Model and Performance

### Best Single Model (Uncalibrated)

- **Model**: `xgb_tuned` (XGBoost, tuned with Optuna)
- **Holdout performance**:
  - PR-AUC: **0.2864**
  - ROC-AUC: **0.7860**

### Ensemble (Evaluation-Only)

An equal-weight soft-vote ensemble over the tuned gradient boosting models:

- **Models used**: `xgb_tuned`, `lgb_tuned`, `cb_tuned`  
- **Holdout performance** (evaluation-only, not deployed):
  - PR-AUC: **0.2887**
  - ROC-AUC: **0.7879**
- Relative uplift vs. best single:
  - PR-AUC: ~**+0.8%**
  - ROC-AUC: ~**+0.2%**

The ensemble provides **slightly better metrics**, but at the cost of greater deployment and monitoring complexity. The gain was judged **too small to justify** the added operational overhead for this POC.

### Deployed Model (Calibrated)

For deployment, the project uses a **calibrated version** of the best tuned single model:

- **Model key**: `calibrated_best_single`  
- **Type**: `CalibratedClassifierCV` (isotonic, `cv="prefit"`) wrapping `xgb_tuned`  
- **Holdout performance**:
  - PR-AUC: **0.2806**
  - ROC-AUC: **0.7859**
- **Decision threshold**:
  - **0.179** (F1-optimized on the validation set)
- **Calibration**:
  - Calibration curves and ECE (Expected Calibration Error) show improved probability calibration compared to the raw tuned XGBoost model.

Trade-off: calibration slightly reduces ranking performance (PR-AUC) but yields **better-calibrated probabilities**, more suitable for real-world credit decisions.

---

## Threshold Policy and Risk Bands

- Primary operating threshold is tuned to **maximize F1** on the validation set (≈0.179 for the calibrated model).
- The **decision rule** in the API:
  - If `p(default) ≥ threshold` → **Reject**
  - Else → **Approve**
- Thresholds are stored in deployment config (`api_config_*.json`) and also exposed via the `/health` endpoint.
- Risk levels are computed **relative to the threshold actually used**:

  - `< 0.50 × threshold` → Very Low  
  - `< 0.80 × threshold` → Low  
  - `< 1.00 × threshold` → Medium  
  - `< 1.20 × threshold` → High  
  - `≥ 1.20 × threshold` → Very High  

This makes risk bands **threshold-aware** and easy to re-interpret if the bank changes its operating point (e.g., optimize for recall, profit, or regulatory constraints instead of F1).

---

## Model Interpretation

- The notebook uses **SHAP** to interpret the best single model:
  - Global feature importance (summary plots).
  - Distribution of SHAP values to understand how features push risk up or down.
- For tree-based models, SHAP helps highlight:
  - External risk scores.
  - Credit vs. income ratios.
  - Payment behavior, delinquencies, and prior loan history.
- Interpretation is designed to support:
  - **Internal risk management teams**, and
  - Regulatory expectations (e.g. explaining why an application was rejected).

---

## Deployment Architecture

The system is deployed as a **containerized FastAPI service** on **Google Cloud Run**.

### Key Components

- **Model artifacts** (under `deployment/`):
  - `credit_risk_model_YYYYMMDD_HHMMSS.pkl` — main calibrated model  
  - `preprocessor_YYYYMMDD_HHMMSS.pkl` — fitted preprocessing pipeline  
  - `simple_model_lgb_*.pkl` + `simple_config_lgb_*.json` — application-only fallback model  
  - `api_config_*.json` — configuration for thresholds, model key, schema  
  - `leaderboard_*.csv` — model comparison results  
  - `raw_schema.json` — raw feature schema

- **API service**:
  - `app.py` — main FastAPI application
  - `Dockerfile` — container definition
  - `.dockerignore` / `.gcloudignore` — deployment hygiene

- **Feature store**:
  - Precomputed feature matrix stored in **GCS** as `features.parquet`
  - Loaded at startup and indexed by `SK_ID_CURR`
  - Supports **ID-based lookups** and overrides via request payload

- **Configuration & logging**:
  - Startup logs list loaded models, feature store status, thresholds.
  - Thresholds are resolved from deployment JSON configs and environment variables.

---

## API Overview

Base URL (example Cloud Run deployment):

- `https://credit-risk-api-40353070244.europe-north1.run.app`

### Endpoints

#### `POST /predict`

- **Purpose**: Predict default risk for a **single** application.
- **Input**:
  - Either:
    - `{ "SK_ID_CURR": <existing_id> }` → uses the feature store row for that ID, plus any overrides.
    - Or an **application-only payload** without ID (the simple model path).
- **Output** (`PredictionResponse`):
  - `default_probability` — calibrated probability of default
  - `risk_level` — Very Low / Low / Medium / High / Very High
  - `decision` — Approve / Reject
  - `threshold_used` — numeric threshold applied
  - `features_used` — number of non-null features
  - `feature_source` — `"feature_store"` or `"payload_only"`
  - `model_used` — `"main"` or `"simple"`

#### `POST /predict/bulk`

- **Purpose**: Batch-scoring for multiple applications.
- **Input**:
  - `{ "applications": [ {...}, {...}, ... ] }` (up to `MAX_BATCH_SIZE`, default 1000)
- **Output**:
  - `{ "results": [ PredictionResponse, ... ] }`

#### `GET /health`

- **Purpose**: Health and configuration probe.
- **Returns**:
  - Service status and loaded models (`main`, `simple`, `preprocessor`)
  - Feature store status (rows, columns, index type)
  - Current thresholds (`main`, `simple`)
  - Startup errors (if any)

#### `GET /debug/lookup`

- **Purpose**: Debug feature store lookups by ID.
- **Input**: `id` (query parameter)
- **Returns**: Whether the ID is found, index type, number of non-null features, sample features.

#### `GET /schema/simple`

- **Purpose**: Expose the simple model’s expected raw features.
- **Returns**:
  - Count and list of feature names
  - `id_col`

---

## Testing the Deployed API

`test_api.py` provides a comprehensive test script that:

- Warms up the API and checks `/health`.
- Sends:
  - Existing IDs (feature-store + main model)
  - Existing IDs with overrides (simulating credit officer edits)
  - Application-only cases (simple model path)
  - Mixed bulk requests to `/predict/bulk`
- Prints results in **tabular form** using `tabulate`, including:
  - Inputs (truncated JSON)
  - Used model/path
  - Default probability, risk band, decision
  - Threshold and feature counts

You can run it with:

```bash
export API_URL="https://<your-cloud-run-url>"
python test_api.py