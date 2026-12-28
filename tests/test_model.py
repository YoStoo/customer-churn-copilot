"""Unit tests for the trained churn model artifact (models/best_model.joblib)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from src.preprocess import build_inference_dataframe, load_config, prepare_train_test_split

MODEL_PATH = Path("models/best_model.joblib")
CONFIG_PATH = Path("configs/config.yaml")


def _load_model_and_test_split():
    assert MODEL_PATH.exists(), "Trained model missing; run 'python -m src.train' first."
    cfg = load_config(CONFIG_PATH)
    df = pd.read_csv(cfg["data"]["raw_path"])
    _, X_test, _, y_test = prepare_train_test_split(df, cfg)
    model = joblib.load(MODEL_PATH)
    return model, X_test, y_test


def test_model_predictions_valid_type_shape_and_probability_bounds() -> None:
    """Model returns 1D binary predictions and valid probabilities in [0, 1]."""
    model, X_test, _ = _load_model_and_test_split()
    sample = X_test.head(25)

    preds = model.predict(sample)
    probs = model.predict_proba(sample)

    assert isinstance(preds, np.ndarray)
    assert preds.shape == (len(sample),)
    assert set(np.unique(preds)).issubset({0, 1})

    assert probs.shape == (len(sample), 2)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_model_meets_minimum_performance_thresholds() -> None:
    """Best model exceeds minimum ROC-AUC and accuracy thresholds on the held-out test set."""
    model, X_test, y_test = _load_model_and_test_split()

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, probs)
    acc = accuracy_score(y_test, preds)

    assert auc >= 0.80, f"Expected ROC-AUC >= 0.80, got {auc:.4f}"
    assert acc >= 0.75, f"Expected accuracy >= 0.75, got {acc:.4f}"


def test_model_ranks_high_risk_profile_above_low_risk_profile() -> None:
    """Directional sanity check: new month-to-month fiber customer scores higher risk than loyal 2-yr customer."""
    model = joblib.load(MODEL_PATH)

    high_risk_df, _ = build_inference_dataframe(
        {
            "tenure": 2,
            "Contract": "Month-to-month",
            "InternetService": "Fiber optic",
            "MonthlyCharges": 98.0,
            "TechSupport": "No",
            "OnlineSecurity": "No",
            "PaymentMethod": "Electronic check",
            "PaperlessBilling": "Yes",
        }
    )
    low_risk_df, _ = build_inference_dataframe(
        {
            "tenure": 60,
            "Contract": "Two year",
            "InternetService": "DSL",
            "MonthlyCharges": 52.0,
            "TechSupport": "Yes",
            "OnlineSecurity": "Yes",
            "PaymentMethod": "Credit card (automatic)",
            "PaperlessBilling": "No",
        }
    )

    p_high = float(model.predict_proba(high_risk_df)[0, 1])
    p_low = float(model.predict_proba(low_risk_df)[0, 1])

    assert p_high > 0.55, f"Expected high-risk probability > 0.55, got {p_high:.3f}"
    assert p_low < 0.15, f"Expected low-risk probability < 0.15, got {p_low:.3f}"
    assert p_high > p_low + 0.40
