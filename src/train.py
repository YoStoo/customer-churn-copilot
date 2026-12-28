"""Train and compare churn models with MLflow experiment tracking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.download_data import download_dataset
from src.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_preprocessor,
    load_config,
    prepare_train_test_split,
)


def build_estimator(model_type: str, params: dict[str, Any]):
    """Instantiate a classifier from YAML config without hardcoded hyperparameters."""
    if model_type == "logistic_regression":
        return LogisticRegression(**params)
    if model_type == "random_forest":
        return RandomForestClassifier(**params)
    if model_type == "xgboost":
        return XGBClassifier(**params)
    raise ValueError(f"Unsupported model_type: {model_type}")


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def extract_feature_importances(pipeline: Pipeline, top_k: int = 15) -> list[dict[str, Any]]:
    """Extract top global feature importances or coefficients from the fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = list(preprocessor.get_feature_names_out())

    if hasattr(classifier, "coef_"):
        coefs = classifier.coef_[0]
        ranked = sorted(
            zip(feature_names, coefs),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_k]
        return [
            {
                "feature": name,
                "importance": round(float(abs(val)), 4),
                "direction": "increases_churn" if val > 0 else "decreases_churn",
                "coefficient": round(float(val), 4),
            }
            for name, val in ranked
        ]

    if hasattr(classifier, "feature_importances_"):
        imps = classifier.feature_importances_
        ranked = sorted(
            zip(feature_names, imps),
            key=lambda item: item[1],
            reverse=True,
        )[:top_k]
        return [
            {
                "feature": name,
                "importance": round(float(val), 4),
                "direction": "global_importance",
            }
            for name, val in ranked
        ]

    return []


def compute_training_defaults(X_train: pd.DataFrame) -> dict[str, Any]:
    """Compute mode/median defaults strictly from the training split."""
    defaults: dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        if col in X_train.columns:
            defaults[col] = round(float(X_train[col].median()), 2)
    for col in CATEGORICAL_FEATURES:
        if col in X_train.columns:
            mode_vals = X_train[col].mode(dropna=True)
            defaults[col] = str(mode_vals.iloc[0]) if len(mode_vals) else "No"
    return defaults


def train_all_models(config_path: str | Path = "configs/config.yaml") -> dict[str, Any]:
    cfg = load_config(config_path)
    raw_path = Path(cfg["data"]["raw_path"])

    if not raw_path.exists():
        download_dataset(raw_path, urls=cfg["data"].get("source_urls"))

    df = pd.read_csv(raw_path)
    X_train, X_test, y_train, y_test = prepare_train_test_split(df, cfg)

    num_cols = cfg["preprocessing"]["numeric_features"]
    cat_cols = cfg["preprocessing"]["categorical_features"]
    primary_metric = cfg["mlflow"]["primary_metric"]

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    dataset_info = {
        "dataset_name": cfg["data"]["dataset_name"],
        "dataset_version": str(cfg["data"]["dataset_version"]),
        "n_rows_total": int(len(df)),
        "n_rows_train": int(len(X_train)),
        "n_rows_test": int(len(X_test)),
        "n_raw_features": int(X_train.shape[1]),
        "test_size": float(cfg["data"]["test_size"]),
        "random_state": int(cfg["data"]["random_state"]),
        "train_positive_rate": round(float(y_train.mean()), 4),
        "test_positive_rate": round(float(y_test.mean()), 4),
        "total_charges_blank_strategy": cfg["preprocessing"]["total_charges_blank_strategy"],
    }

    best_score = -1.0
    best_pipeline: Pipeline | None = None
    best_summary: dict[str, Any] = {}
    results: list[dict[str, Any]] = []

    for model_cfg in cfg["models"]:
        run_name = model_cfg["run_name"]
        model_type = model_cfg["model_type"]
        params = dict(model_cfg["params"])

        preprocessor = build_preprocessor(num_cols, cat_cols)
        classifier = build_estimator(model_type, params)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier),
            ]
        )

        with mlflow.start_run(run_name=run_name) as run:
            pipeline.fit(X_train, y_train)
            y_pred = pipeline.predict(X_test)
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            metrics = compute_metrics(y_test, y_pred, y_prob)

            loggable_params = {
                "model_type": model_type,
                **{f"data_{k}": v for k, v in dataset_info.items()},
                **{k: ("None" if v is None else v) for k, v in params.items()},
            }
            mlflow.log_params(loggable_params)
            mlflow.log_metrics(metrics)
            mlflow.set_tag(
                "dataset_description",
                f"{dataset_info['dataset_name']} v{dataset_info['dataset_version']} ({dataset_info['n_rows_total']} rows)",
            )
            mlflow.set_tag("model_family", model_type)

            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                input_example=X_train.head(3),
                serialization_format="cloudpickle",
            )

            run_record = {
                "run_id": run.info.run_id,
                "run_name": run_name,
                "model_type": model_type,
                "params": params,
                "metrics": metrics,
            }
            results.append(run_record)

            print(
                f"[{run_name:<22}] "
                f"ROC-AUC={metrics['roc_auc']:.4f} | "
                f"F1={metrics['f1']:.4f} | "
                f"Prec={metrics['precision']:.4f} | "
                f"Rec={metrics['recall']:.4f} | "
                f"Acc={metrics['accuracy']:.4f}"
            )

            if metrics[primary_metric] > best_score:
                best_score = metrics[primary_metric]
                best_pipeline = pipeline
                best_summary = run_record

    if best_pipeline is None:
        raise RuntimeError("No models were trained.")

    best_model_path = Path(cfg["artifacts"]["best_model_path"])
    metadata_path = Path(cfg["artifacts"]["metadata_path"])
    best_model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_pipeline, best_model_path)

    metadata = {
        "best_run_id": best_summary["run_id"],
        "best_run_name": best_summary["run_name"],
        "model_type": best_summary["model_type"],
        "primary_metric": primary_metric,
        "params": best_summary["params"],
        "metrics": best_summary["metrics"],
        "dataset_info": dataset_info,
        "training_defaults": compute_training_defaults(X_train),
        "top_features": extract_feature_importances(best_pipeline, top_k=15),
        "all_runs": results,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"\nBest model selected by {primary_metric}: {best_summary['run_name']} "
        f"({primary_metric}={best_score:.4f}) -> saved to {best_model_path}"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Telco Churn models with MLflow.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config file.")
    args = parser.parse_args()
    train_all_models(args.config)


if __name__ == "__main__":
    main()
