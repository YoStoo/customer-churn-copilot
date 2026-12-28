"""Compare MLflow experiment runs programmatically using mlflow.search_runs()."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from src.preprocess import load_config


def compare_runs(
    config_path: str | Path = "configs/config.yaml",
    primary_metric: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Query MLflow runs, rank them by primary metric, and identify the best run."""
    cfg = load_config(config_path)
    metric = primary_metric or cfg["mlflow"]["primary_metric"]

    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    experiment = mlflow.get_experiment_by_name(cfg["mlflow"]["experiment_name"])
    if experiment is None:
        raise RuntimeError(
            f"MLflow experiment '{cfg['mlflow']['experiment_name']}' not found. "
            "Run 'python -m src.train' first."
        )

    runs_df = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
    )

    if runs_df.empty:
        raise RuntimeError("No MLflow runs found. Run 'python -m src.train' first.")

    if "tags.mlflow.runName" in runs_df.columns and "start_time" in runs_df.columns:
        runs_df = (
            runs_df.sort_values("start_time", ascending=False)
            .drop_duplicates(subset=["tags.mlflow.runName"], keep="first")
            .sort_values(f"metrics.{metric}", ascending=False)
            .reset_index(drop=True)
        )

    summary_cols = {
        "run_id": runs_df["run_id"],
        "run_name": runs_df.get("tags.mlflow.runName", pd.Series(["unknown"] * len(runs_df))),
        "model_type": runs_df.get("params.model_type", pd.Series(["unknown"] * len(runs_df))),
        "roc_auc": runs_df.get("metrics.roc_auc"),
        "f1": runs_df.get("metrics.f1"),
        "precision": runs_df.get("metrics.precision"),
        "recall": runs_df.get("metrics.recall"),
        "accuracy": runs_df.get("metrics.accuracy"),
    }
    summary = pd.DataFrame(summary_cols)
    best_row = summary.iloc[0].to_dict()
    return summary, best_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare MLflow runs for Telco Churn.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config file.")
    parser.add_argument("--metric", default=None, help="Override primary metric (default from config).")
    args = parser.parse_args()

    summary, best_run = compare_runs(args.config, primary_metric=args.metric)

    print("=== MLflow Experiment Comparison (ranked by primary metric) ===")
    formatted = summary.copy()
    for col in ["roc_auc", "f1", "precision", "recall", "accuracy"]:
        if col in formatted.columns:
            formatted[col] = formatted[col].map(lambda v: f"{v:.4f}" if pd.notna(v) else "N/A")
    print(formatted[["run_name", "model_type", "roc_auc", "f1", "precision", "recall", "accuracy"]].to_string(index=False))

    print("\n=== Best Run ===")
    print(f"Run Name   : {best_run['run_name']}")
    print(f"Run ID     : {best_run['run_id']}")
    print(f"Model Type : {best_run['model_type']}")
    print(f"ROC-AUC    : {best_run['roc_auc']:.4f}")
    print(f"F1         : {best_run['f1']:.4f}")
    print(f"Precision  : {best_run['precision']:.4f}")
    print(f"Recall     : {best_run['recall']:.4f}")
    print(f"Accuracy   : {best_run['accuracy']:.4f}")


if __name__ == "__main__":
    main()
