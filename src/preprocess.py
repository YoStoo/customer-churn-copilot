"""Data cleaning, preprocessing pipeline, and inference helpers for Telco Churn."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

INTERNET_DEPENDENT_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

# Typical dataset mode / neutral defaults used only for unmentioned optional fields at inference time
DEFAULT_FEATURE_VALUES: dict[str, Any] = {
    "gender": "Male",
    "SeniorCitizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 70.0,
    "TotalCharges": 840.0,
}

# Canonical allowed values for categorical fields (used for validation and LLM parsing prompts)
VALID_CATEGORICAL_VALUES: dict[str, list[str]] = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": ["No", "Yes"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes", "No phone service"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes", "No internet service"],
    "OnlineBackup": ["No", "Yes", "No internet service"],
    "DeviceProtection": ["No", "Yes", "No internet service"],
    "TechSupport": ["No", "Yes", "No internet service"],
    "StreamingTV": ["No", "Yes", "No internet service"],
    "StreamingMovies": ["No", "Yes", "No internet service"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}


def load_config(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _normalize_senior_citizen(series: pd.Series) -> pd.Series:
    """Normalize SeniorCitizen (0/1 or No/Yes) into consistent 'No'/'Yes' labels."""
    mapping = {
        0: "No",
        1: "Yes",
        "0": "No",
        "1": "Yes",
        False: "No",
        True: "Yes",
        "no": "No",
        "yes": "Yes",
        "No": "No",
        "Yes": "Yes",
    }
    return series.map(lambda v: mapping.get(v, v) if pd.notna(v) else np.nan)


def clean_dataframe(
    df: pd.DataFrame,
    id_column: str = "customerID",
    total_charges_blank_strategy: str = "zero",
) -> pd.DataFrame:
    """Clean raw Telco Churn data without mutating the caller's DataFrame.

    Domain-specific decisions:
    - Drop customerID (unique identifier, no predictive signal).
    - Coerce TotalCharges from string to float. In the IBM Telco dataset, the 11 blank
      TotalCharges rows all have tenure == 0 (new customers before their first bill),
      so filling tenure == 0 blanks with 0.0 reflects real billing behavior. Any other
      unexpected NaNs are left for the training-only median imputer to prevent leakage.
    - Normalize SeniorCitizen (0/1) to 'No'/'Yes' so all categoricals share uniform labels.
    """
    cleaned = df.copy(deep=True)

    if id_column in cleaned.columns:
        cleaned = cleaned.drop(columns=[id_column])

    if "tenure" in cleaned.columns:
        cleaned["tenure"] = pd.to_numeric(cleaned["tenure"], errors="coerce")

    if "MonthlyCharges" in cleaned.columns:
        cleaned["MonthlyCharges"] = pd.to_numeric(cleaned["MonthlyCharges"], errors="coerce")

    if "TotalCharges" in cleaned.columns:
        tc = cleaned["TotalCharges"].replace(r"^\s*$", np.nan, regex=True)
        cleaned["TotalCharges"] = pd.to_numeric(tc, errors="coerce")
        if total_charges_blank_strategy == "zero" and "tenure" in cleaned.columns:
            new_customer_mask = cleaned["TotalCharges"].isna() & (cleaned["tenure"] == 0)
            cleaned.loc[new_customer_mask, "TotalCharges"] = 0.0

    if "SeniorCitizen" in cleaned.columns:
        cleaned["SeniorCitizen"] = _normalize_senior_citizen(cleaned["SeniorCitizen"])

    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].map(lambda v: v.strip() if isinstance(v, str) else v)

    return cleaned


def encode_target(
    series: pd.Series,
    positive_label: str = "Yes",
) -> pd.Series:
    """Encode target Churn column ('Yes'/'No' or 1/0) to binary int (1/0)."""
    s = series.copy()
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(int)
    return (s.astype(str).str.strip() == positive_label).astype(int)


def build_preprocessor(
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Build an unfitted scikit-learn ColumnTransformer.

    Must only be fitted on training data to avoid any data leakage.
    """
    num_cols = numeric_features or NUMERIC_FEATURES
    cat_cols = categorical_features or CATEGORICAL_FEATURES

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


def prepare_train_test_split(
    df: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Clean dataset and return stratified train/test splits without mutating df."""
    cfg_data = (config or {}).get("data", {})
    cfg_prep = (config or {}).get("preprocessing", {})

    id_col = cfg_data.get("id_column", "customerID")
    target_col = cfg_data.get("target_column", "Churn")
    pos_label = cfg_data.get("positive_label", "Yes")
    test_size = cfg_data.get("test_size", 0.2)
    random_state = cfg_data.get("random_state", 42)
    stratify_flag = cfg_data.get("stratify", True)
    tc_strategy = cfg_prep.get("total_charges_blank_strategy", "zero")

    cleaned = clean_dataframe(
        df,
        id_column=id_col,
        total_charges_blank_strategy=tc_strategy,
    )

    if target_col not in cleaned.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    y = encode_target(cleaned[target_col], positive_label=pos_label)
    X = cleaned.drop(columns=[target_col])

    stratify_arg = y if stratify_flag else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arg,
    )
    return X_train, X_test, y_train, y_test


def build_inference_dataframe(
    parsed_features: dict[str, Any],
    defaults: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Construct a single-row DataFrame ready for the fitted model pipeline.

    Applies domain consistency rules (e.g., if InternetService == 'No', dependent add-ons
    become 'No internet service'; if TotalCharges is omitted, estimates tenure * MonthlyCharges)
    and fills any remaining unmentioned optional fields with defaults.

    Returns:
        (row_df, defaulted_fields): single-row cleaned DataFrame and list of field names
        that were filled from defaults so the LLM interface can surface them as caveats.
    """
    base_defaults = dict(DEFAULT_FEATURE_VALUES)
    if defaults:
        base_defaults.update(defaults)

    row: dict[str, Any] = {}
    defaulted_fields: list[str] = []

    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    provided = {k: v for k, v in parsed_features.items() if v is not None and v != ""}

    for col in all_features:
        if col in provided:
            row[col] = provided[col]

    if row.get("InternetService") == "No":
        for col in INTERNET_DEPENDENT_COLS:
            row.setdefault(col, "No internet service")

    if row.get("PhoneService") == "No":
        row.setdefault("MultipleLines", "No phone service")

    if "TotalCharges" not in row and "tenure" in row and "MonthlyCharges" in row:
        try:
            row["TotalCharges"] = round(float(row["tenure"]) * float(row["MonthlyCharges"]), 2)
        except (TypeError, ValueError):
            pass

    for col in all_features:
        if col not in row:
            row[col] = base_defaults[col]
            defaulted_fields.append(col)

    df = pd.DataFrame([row])
    cleaned = clean_dataframe(df)
    return cleaned[all_features], defaulted_fields
