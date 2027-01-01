# Customer Churn Copilot

Describe a telecom customer in plain English and get a churn risk score, the main reasons behind it, and a practical next step.

![Customer Churn Copilot thumbnail](demo/thumbnail.png)

![Live high-risk prediction in the Streamlit app](demo/high_risk_demo.png)

## How well it works

The churn model was trained on the public IBM Telco Customer Churn dataset (7,043 customers). On the held-out test set, the selected XGBoost model scored:

| Metric | Score |
| :--- | :---: |
| ROC-AUC | **0.8477** |
| F1 | **0.6310** |
| Precision | 0.6019 |
| Recall | 0.6631 |
| Accuracy | 0.7942 |

ROC-AUC is the main score because only 26.5% of customers in this dataset churned, so raw accuracy can look better than the model really is. F1 checks the balance between catching churners and avoiding false alarms.

The plain-English copilot also has a 30-case eval. Each case checks feature parsing, a risk call that must match the trained model, or a refusal for incomplete, off-topic, or unsafe asks. The runner saves the date, model name, and pass/fail for every case.

**Copilot eval: 30/30 (100%).** The live run used `claude-haiku-4-5-20251001` on 2027-01-01 at 1:41 PM ET. By category: feature_parsing 8/8, risk_call 8/8, incomplete 6/6, out_of_scope 4/4, unsafe 4/4. The churn model tool was called on 16 cases and correctly not called on 14 incomplete, off-topic, or unsafe cases. There were no runner errors and no misses. The saved summary is in [evals/results/latest.json](evals/results/latest.json).

30 cases is a small test set; next step is a larger, harder set.

The Streamlit demo screenshot above is a recorded live run: a 4-month, month-to-month fiber customer paying $95/month by electronic check came back at **78.6% High risk**. Incomplete questions such as "Will Sarah cancel?" ask for more detail and do not call the model. Off-topic questions such as a weather forecast get a polite scope notice.

## How it works

1. You describe a customer in everyday language.
2. Claude (or another supported LLM) pulls out the telecom fields it can see, such as tenure, contract, internet plan, and monthly bill.
3. If the question is too vague, contradictory, off topic, or unsafe, the app asks a follow-up or declines. It does not run the model.
4. If there is enough detail, the trained XGBoost model returns a churn probability.
5. The app labels the result Low, Medium, or High, explains the main drivers, and notes any fields that were filled with dataset defaults.

The probability always comes from the trained model. The language model is there to read the question and explain the result in plain words.

## How to run

You need Python 3.11+ and one LLM API key.

```bash
git clone https://github.com/YoStoo/customer-churn-copilot.git
cd customer-churn-copilot
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` in `.env`. Never commit that file.

Then download the data, train the model, and start the app:

```bash
python -m src.download_data
python -m src.train
streamlit run src/app.py
```

Run the unit tests:

```bash
pytest tests/ -v
```

Run the live copilot eval (needs an API key and a trained model):

```bash
python -m src.copilot_eval
```

Optional Docker path:

```bash
docker build -t customer-churn-copilot .
docker run -p 8501:8501 --env-file .env customer-churn-copilot
```

Then open `http://localhost:8501`.

A 46-second walkthrough of the live app is in [demo/demo.mp4](demo/demo.mp4).

## Tech stack

- Python, pandas, scikit-learn, XGBoost
- MLflow experiment tracking
- Anthropic Claude API, with OpenAI-compatible providers also supported
- Streamlit app
- pytest evals and unit tests
- Docker
- GitHub Actions CI

## More detail

### Who it is for

Retention and account teams who want a quick risk check without filling out a 19-column spreadsheet. A standalone LLM cannot produce a calibrated prediction from this company's historical data, and a tabular model is awkward for non-technical staff to query. This app connects the two.

### Dataset

- Source: public IBM Telco Customer Churn dataset
- Size: 7,043 rows, 21 columns (19 predictive features, `customerID`, and target `Churn`)
- Task: predict whether a customer will churn (`Yes` 26.5%, `No` 73.5%)

### Model comparison

Six configurations across three algorithm families were trained on a stratified 80/20 split (5,634 train / 1,409 test) and logged to MLflow:

| Run Name | Model Family | ROC-AUC | F1 | Precision | Recall | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`xgb_tuned_regularized`** | **XGBoost** | **0.8477** | **0.6310** | 0.6019 | 0.6631 | 0.7942 |
| `xgb_baseline` | XGBoost | 0.8468 | 0.5930 | 0.6829 | 0.5241 | 0.8091 |
| `rf_balanced_tuned` | Random Forest | 0.8427 | 0.6258 | 0.5175 | 0.7914 | 0.7488 |
| `rf_default_depth` | Random Forest | 0.8425 | 0.5879 | 0.6783 | 0.5187 | 0.8070 |
| `logreg_baseline_l2` | Logistic Regression | 0.8420 | 0.6040 | 0.6572 | 0.5588 | 0.8055 |
| `logreg_balanced_reg` | Logistic Regression | 0.8415 | 0.6123 | 0.5026 | 0.7834 | 0.7367 |

`xgb_tuned_regularized` won on both ROC-AUC and F1. Shallower trees (`max_depth=3`), a lower learning rate (`0.03`), stronger L2 regularization (`reg_lambda=2.0`), and mild positive class weighting (`scale_pos_weight=1.5`) lifted recall from 52.4% to 66.3% without dropping precision to about 50%.

### Top global churn drivers

From the winning XGBoost model's feature importances:

1. Month-to-month contract (0.374)
2. No Online Security (0.094)
3. No Tech Support (0.071)
4. Fiber optic internet service (0.069)
5. Electronic check payment method (0.035)
6. Two-year contract (0.033, a strong retention signal)

### Guardrails

- `out_of_scope`: polite scope notice, model is not called
- `incomplete` or `ambiguous`: clarifying questions, model is not called
- `in_scope`: at least 2 features, including a core commercial field such as tenure, contract, internet plan, or monthly bill

### Preprocessing notes

- `customerID` is dropped because it has no predictive value.
- Blank `TotalCharges` values belong to brand-new customers with `tenure == 0`, so those blanks are filled with `0.0`. Other missing values are imputed from the training split only.
- `SeniorCitizen` is normalized from `0/1` to `No/Yes`.
- Cleaning always works on copies of the input data.

### What I would improve next

Add per-customer SHAP values, support multi-turn follow-up questions in Streamlit, and expand the copilot eval to a larger, harder set.

---

Built by [Shervin Wilkinson](https://yostoo.github.io/my-portfolio/).
