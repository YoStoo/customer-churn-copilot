"""Unit tests for data cleaning and preprocessing (src/preprocess.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_inference_dataframe,
    build_preprocessor,
    clean_dataframe,
    encode_target,
    prepare_train_test_split,
)


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customerID": "0001-A",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.5,
                "TotalCharges": " ",
                "Churn": "Yes",
            },
            {
                "customerID": "0002-B",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 24,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "Yes",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 60.0,
                "TotalCharges": "1440.0",
                "Churn": "No",
            },
            {
                "customerID": "0003-C",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "Yes",
                "tenure": 60,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "OnlineBackup": "No internet service",
                "DeviceProtection": "No internet service",
                "TechSupport": "No internet service",
                "StreamingTV": "No internet service",
                "StreamingMovies": "No internet service",
                "Contract": "Two year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Bank transfer (automatic)",
                "MonthlyCharges": 20.0,
                "TotalCharges": "1200.0",
                "Churn": "No",
            },
            {
                "customerID": "0004-D",
                "gender": "Male",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 5,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.0,
                "TotalCharges": np.nan,
                "Churn": "Yes",
            },
        ]
    )


def test_missing_values_total_charges_handled() -> None:
    """Blank TotalCharges for tenure==0 fills to 0.0; other NaNs are imputed cleanly by preprocessor."""
    raw = _sample_raw_df()
    cleaned = clean_dataframe(raw)

    # Row 0 had tenure=0 and blank TotalCharges -> filled with 0.0
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    # Row 3 had tenure=5 and NaN TotalCharges -> left as NaN for train-only imputer
    assert pd.isna(cleaned.loc[3, "TotalCharges"])

    preprocessor = build_preprocessor()
    X = cleaned.drop(columns=["Churn"])
    transformed = preprocessor.fit_transform(X)
    assert not np.isnan(transformed).any()


def test_categorical_encoding_produces_expected_binary_columns() -> None:
    """OneHotEncoder encodes categoricals into binary indicator columns and handles unseen values."""
    cleaned = clean_dataframe(_sample_raw_df()).drop(columns=["Churn"])
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(cleaned)

    feature_names = list(preprocessor.get_feature_names_out())
    cat_indices = [i for i, name in enumerate(feature_names) if name.startswith("cat__")]
    assert len(cat_indices) > len(CATEGORICAL_FEATURES)

    cat_values = transformed[:, cat_indices]
    assert set(np.unique(cat_values)).issubset({0.0, 1.0})

    # Unseen category at inference time should not crash (handle_unknown='ignore')
    unseen_row = cleaned.iloc[[0]].copy()
    unseen_row["PaymentMethod"] = "Crypto wallet"
    unseen_transformed = preprocessor.transform(unseen_row)
    assert unseen_transformed.shape == (1, transformed.shape[1])


def test_numeric_scaling_zero_mean_unit_variance() -> None:
    """StandardScaler scales numeric features on training data to ~0 mean and ~1 std."""
    cleaned = clean_dataframe(_sample_raw_df()).drop(columns=["Churn"])
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(cleaned)

    num_block = transformed[:, : len(NUMERIC_FEATURES)]
    np.testing.assert_allclose(num_block.mean(axis=0), 0.0, atol=1e-7)
    np.testing.assert_allclose(num_block.std(axis=0), 1.0, atol=1e-7)


def test_original_dataframe_not_modified() -> None:
    """clean_dataframe and prepare_train_test_split must never mutate the caller's DataFrame."""
    raw = _sample_raw_df()
    snapshot = raw.copy(deep=True)

    _ = clean_dataframe(raw)
    pd.testing.assert_frame_equal(raw, snapshot)

    _ = prepare_train_test_split(raw, {"data": {"test_size": 0.5, "random_state": 42, "stratify": True}})
    pd.testing.assert_frame_equal(raw, snapshot)


def test_inference_dataframe_applies_domain_consistency_and_tracks_defaults() -> None:
    """Inference helper estimates TotalCharges and sets internet-dependent cols when InternetService='No'."""
    row_df, defaulted = build_inference_dataframe(
        {"tenure": 10, "MonthlyCharges": 25.0, "InternetService": "No", "Contract": "One year"}
    )
    assert row_df.shape == (1, len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))
    assert row_df.loc[0, "TotalCharges"] == 250.0
    assert row_df.loc[0, "TechSupport"] == "No internet service"
    assert row_df.loc[0, "OnlineSecurity"] == "No internet service"
    assert "Contract" not in defaulted
    assert "gender" in defaulted

    encoded = encode_target(pd.Series(["Yes", "No", "Yes"]))
    assert encoded.tolist() == [1, 0, 1]
