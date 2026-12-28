"""Download the public IBM Telco Customer Churn dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests
import yaml

# Reliable public mirrors of IBM's WA_Fn-UseC_-Telco-Customer-Churn.csv (7,043 rows)
DEFAULT_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]


def load_config(config_path: str | Path = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_dataset(output_path: str | Path, urls: list[str] | None = None) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    candidates = urls or DEFAULT_URLS
    last_error: Exception | None = None

    for url in candidates:
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            output.write_bytes(resp.content)
            df = pd.read_csv(output)
            if len(df) < 500 or "Churn" not in df.columns:
                raise ValueError(f"Unexpected dataset shape {df.shape} from {url}")
            print(f"Downloaded IBM Telco Customer Churn dataset ({len(df):,} rows, {df.shape[1]} columns) to {output}")
            return output
        except Exception as exc:
            last_error = exc
            print(f"Mirror failed ({url}): {exc}")

    raise RuntimeError(f"Could not download dataset from any mirror: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download IBM Telco Customer Churn dataset.")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to YAML config file.")
    parser.add_argument("--force", action="store_true", help="Re-download even if file already exists.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_path = Path(cfg["data"]["raw_path"])
    urls = cfg["data"].get("source_urls", DEFAULT_URLS)

    if raw_path.exists() and not args.force:
        df = pd.read_csv(raw_path)
        print(f"Dataset already exists at {raw_path} ({len(df):,} rows, {df.shape[1]} columns).")
        return

    download_dataset(raw_path, urls=urls)


if __name__ == "__main__":
    main()
