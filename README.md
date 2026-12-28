# Customer Churn Copilot

End-to-end machine learning application that pairs a trained telecom churn classifier with an LLM natural-language interface. Retention analysts and account managers can describe a customer in plain English, and the app parses the structured attributes, runs inference with the best MLflow-tracked model, and returns a churn probability, key drivers, retention takeaways, and caveats.

## 1. Project Description

- **What it does:** Turns plain-English customer descriptions (e.g., *"4 months on a month-to-month fiber plan paying $95/mo, no tech support, paying by electronic check — are they about to cancel?"*) into real churn probability estimates backed by a trained XGBoost pipeline.
- **Who it is for:** Telecom customer success, account management, and retention teams who want quick risk checks without manually filling out a 19-column spreadsheet.
- **Problem solved:** Tabular ML models are accurate but awkward for non-technical staff to query directly, while standalone LLMs cannot produce calibrated predictions on a company's historical data. Connecting the two keeps the math grounded in a real model while making the interface effortless to use.
- **Dataset & Prediction Task (Bring-Your-Own Dataset):**
  - **Source:** Public **IBM Telco Customer Churn** dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`, mirrored from IBM's official `telco-customer-churn-on-icp4d` GitHub repository).
  - **Size:** 7,043 rows, 21 columns (19 predictive features + `customerID` + target `Churn`).
  - **Task:** Binary classification predicting whether a customer will churn (`Churn = Yes`, 26.5% positive rate; `No`, 73.5%).

## 2. Setup Instructions

### Prerequisites
- Python 3.11+ (tested on Python 3.13)
- An API key for **Anthropic Claude** or **OpenAI / OpenAI-compatible** provider (such as Nebius AI Studio)

### Install Dependencies
```bash
git clone https://github.com/YoStoo/customer-churn-copilot.git
cd customer-churn-copilot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Configure API Keys
Copy `.env.example` to `.env` and set **one** provider key (never commit `.env`):
```bash
cp .env.example .env
```
Supported environment variables:
- `ANTHROPIC_API_KEY` (optional `ANTHROPIC_MODEL`, default `claude-3-5-haiku-latest`)
- `OPENAI_API_KEY` (optional `OPENAI_BASE_URL` for Nebius AI Studio or other compatible endpoints, and `OPENAI_MODEL`)

### Download Dataset & Train Models
Data files, trained model binaries, and MLflow databases are excluded from Git via `.gitignore`. Reproduce them locally in two commands:
```bash
python -m src.download_data
python -m src.train
```

## 3. Usage Guide

### Train All Configured Models (MLflow Tracking)
All dataset paths, preprocessing options, and model hyperparameters live in `configs/config.yaml`:
```bash
python -m src.train
```

### Compare MLflow Experiments Programmatically
Uses `mlflow.search_runs()` to rank all logged runs by `roc_auc` and print the best run:
```bash
python -m src.evaluate
```
To inspect runs in the MLflow UI:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### Run the Test Suite
```bash
pytest tests/ -v
```

### Launch the Streamlit App
```bash
streamlit run src/app.py
```

### Run with Docker (Optional Bonus)
```bash
docker build -t customer-churn-copilot .
docker run -p 8501:8501 --env-file .env customer-churn-copilot
```
Then open `http://localhost:8501`.

## 4. Architecture Overview

```
User plain-English question (Streamlit UI)
        │
        ▼
[Step 1: LLM Feature Parser]  ──► Classifies intent: in_scope / incomplete / ambiguous / out_of_scope
        │                         Extracts canonical Telco features as strict JSON
        ▼
[Step 2: Validation & Guardrails]
   ├── out_of_scope ─────────────► Polite scope notice + example query (model NOT called)
   ├── incomplete / ambiguous ───► Friendly clarifying questions (model NOT called)
   └── in_scope (>=2 features + core commercial attribute)
        │
        ▼
[Step 3: Real Trained ML Pipeline (models/best_model.joblib)]
   ├── Clean & apply domain rules (e.g., InternetService='No' -> 'No internet service' add-ons)
   ├── Track any unmentioned optional fields filled with training-set defaults
   └── ColumnTransformer (impute + StandardScaler + OneHotEncoder) -> XGBClassifier.predict_proba()
        │
        ▼
[Step 4: LLM Contextual Explanation]
   └── Combines exact model probability, risk tier (Low / Medium / High), customer drivers,
       and defaulted-field caveats into a clear, conversational response
```

### Key Preprocessing Decisions (No Data Leakage)
- **`customerID` dropped:** Unique identifier with no predictive value.
- **`TotalCharges` blanks (11 rows):** Every blank `TotalCharges` value in the IBM Telco dataset belongs to a brand-new customer with `tenure == 0` who has not received their first bill yet. Those blanks are filled with `0.0`, while any other unexpected missing values are handled by a `SimpleImputer(strategy="median")` fitted **strictly on the training split**.
- **`SeniorCitizen` normalized:** Raw `0/1` integers are normalized to `"No"/"Yes"` so all categorical features share uniform labels.
- **No mutation:** `clean_dataframe()` and `prepare_train_test_split()` always operate on deep copies of the input DataFrame.

## 5. Results Summary

Six distinct model configurations across three algorithm families were trained on the stratified 80/20 split (5,634 train / 1,409 test rows) and logged to MLflow (`telco-customer-churn`):

| Run Name | Model Family | ROC-AUC | F1 | Precision | Recall | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`xgb_tuned_regularized`** | **XGBoost** | **0.8477** | **0.6310** | 0.6019 | 0.6631 | 0.7942 |
| `xgb_baseline` | XGBoost | 0.8468 | 0.5930 | 0.6829 | 0.5241 | 0.8091 |
| `rf_balanced_tuned` | Random Forest | 0.8427 | 0.6258 | 0.5175 | 0.7914 | 0.7488 |
| `rf_default_depth` | Random Forest | 0.8425 | 0.5879 | 0.6783 | 0.5187 | 0.8070 |
| `logreg_baseline_l2` | Logistic Regression | 0.8420 | 0.6040 | 0.6572 | 0.5588 | 0.8055 |
| `logreg_balanced_reg` | Logistic Regression | 0.8415 | 0.6123 | 0.5026 | 0.7834 | 0.7367 |

### Model Selection Justification
Because only 26.5% of customers churn, raw accuracy is misleading (predicting "No" for everyone already gets 73.5% accuracy). **ROC-AUC** was chosen as the primary selection metric because the copilot outputs calibrated churn probabilities to rank retention priority, with **F1** as a secondary check on the precision/recall balance.

**`xgb_tuned_regularized`** won on both **ROC-AUC (0.8477)** and **F1 (0.6310)**. Using shallower trees (`max_depth=3`), a lower learning rate (`0.03`), stronger L2 regularization (`reg_lambda=2.0`), and mild positive class weighting (`scale_pos_weight=1.5`) lifted recall from 52.4% (baseline XGBoost) to 66.3% without tanking precision down to ~50% like the `class_weight="balanced"` Random Forest and Logistic Regression runs.

### Top Global Churn Drivers
From the winning XGBoost model's feature importances:
1. **Month-to-month contract** (0.374) — by far the strongest churn signal
2. **No Online Security** (0.094)
3. **No Tech Support** (0.071)
4. **Fiber optic internet service** (0.069)
5. **Electronic check payment method** (0.035)
6. **Two-year contract** (0.033 — strong retention signal)

## 6. Demo

Watch the end-to-end walkthrough of the live Streamlit app, powered by Claude and the trained `xgb_tuned_regularized` model:

- **Demo video (MP4, 46 seconds, 1280×720):** [demo/demo.mp4](demo/demo.mp4)

What the demo covers:
1. **High-risk natural-language query:** A plain-English description of a customer who joined 4 months ago on a month-to-month fiber optic plan, paying $95/month by electronic check, with no tech support or online security. The app returns **78.6% High Risk**, the explanation, retention actions, caveats, and the expanded parsed features and defaulted optional fields.
2. **Incomplete query:** *"Will Sarah cancel?"* asks clarifying questions and does not run the model.
3. **Out-of-scope query:** *"What is the weather in Indianapolis tomorrow?"* gets a polite scope notice and an example telecom churn question. The model is not invoked.

![Customer Churn Copilot live high-risk prediction](demo/high_risk_demo.png)

![Out-of-scope query handled politely](demo/edge_case_demo.png)

## 7. Reflection

- **What I learned:** Putting a trained tabular model behind an LLM interface is a completely different design problem than just training a notebook model. Most of the real engineering happens at the boundary — constraining the LLM to emit strict canonical feature names, keeping defaults transparent, and making sure the model is never called on vague or off-topic inputs.
- **What was challenging:** Handling partial customer descriptions cleanly without silently hiding assumptions. A user rarely mentions all 19 Telco columns in a single sentence, so deciding which fields are truly required before running inference (at least 2 features including a core commercial attribute like tenure, contract, internet plan, or monthly bill) and surfacing defaulted optional fields as explicit caveats took careful thought. Also, upgrading to MLflow 3.x surfaced a couple of real-world tooling quirks (switching from the deprecated filesystem store to SQLite and using `cloudpickle` serialization for the sklearn + XGBoost pipeline).
- **What I would improve next:** Add per-customer SHAP values so the explanation shows exact local feature contributions rather than combining global importances with rule-based customer drivers, support multi-turn follow-up questions in Streamlit (so a user can answer a clarifying question in the same thread), and add probability calibration monitoring if deployed on live CRM data.
