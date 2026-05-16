"""Shared utilities for the credit risk modeling pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


RANDOM_SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

DATA_PATH = DATA_DIR / "synthetic_corporate_credit_data.csv"
SCENARIO_PATH = DATA_DIR / "macro_scenarios.csv"
METRICS_PATH = OUTPUT_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = OUTPUT_DIR / "feature_importance.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "predicted_probabilities.csv"
RATINGS_BENCHMARK_PATH = OUTPUT_DIR / "ratings_benchmark.csv"
STRESS_TEST_PATH = OUTPUT_DIR / "stress_test_results.csv"
LIMIT_RECOMMENDATIONS_PATH = OUTPUT_DIR / "limit_recommendations.csv"
REPORT_PATH = OUTPUT_DIR / "credit_risk_report.md"
MODEL_PATH = MODEL_DIR / "credit_pd_pipeline.joblib"

RATING_ORDER = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]
INVESTMENT_GRADE = {"AAA", "AA", "A", "BBB"}
SPECULATIVE_GRADE = {"BB", "B", "CCC"}


def ensure_directories() -> None:
    """Create project data, output, model, and notebook folders."""
    for path in [DATA_DIR, OUTPUT_DIR, MODEL_DIR, NOTEBOOK_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def sigmoid(values: np.ndarray | pd.Series | float) -> np.ndarray | float:
    """Numerically stable logistic transform."""
    return 1.0 / (1.0 + np.exp(-np.clip(values, -35, 35)))


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Write a dictionary as pretty JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON file into a dictionary."""
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def clean_feature_name(name: str) -> str:
    """Remove sklearn transformer prefixes from feature names."""
    return (
        name.replace("numeric__", "")
        .replace("categorical__", "")
        .replace("onehot__", "")
        .replace("remainder__", "")
    )


def format_pct(value: float, decimals: int = 2) -> str:
    """Format a decimal value as a percentage."""
    if pd.isna(value):
        return "n/a"
    return f"{value * 100:.{decimals}f}%"


def format_number(value: float, decimals: int = 2) -> str:
    """Format a numeric value with thousands separators."""
    if pd.isna(value):
        return "n/a"
    return f"{value:,.{decimals}f}"


def format_currency(value: float) -> str:
    """Format large USD values compactly."""
    if pd.isna(value):
        return "n/a"
    abs_value = abs(value)
    if abs_value >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"
    if abs_value >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if abs_value >= 1_000:
        return f"${value / 1_000:,.2f}K"
    return f"${value:,.0f}"


def markdown_table(
    frame: pd.DataFrame,
    columns: list[str] | None = None,
    formatters: dict[str, Callable[[Any], str]] | None = None,
    max_rows: int | None = None,
) -> str:
    """Render a small DataFrame as a markdown table without optional dependencies."""
    if columns is not None:
        frame = frame.loc[:, columns]
    if max_rows is not None:
        frame = frame.head(max_rows)
    formatters = formatters or {}

    rendered = frame.copy()
    for column in rendered.columns:
        formatter = formatters.get(column)
        if formatter is not None:
            rendered[column] = rendered[column].map(formatter)
        else:
            rendered[column] = rendered[column].map(
                lambda value: "" if pd.isna(value) else str(value)
            )

    headers = list(rendered.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in rendered.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in headers) + " |")
    return "\n".join(lines)


def ordered_rating_categorical(series: pd.Series) -> pd.Categorical:
    """Return an ordered S&P-style rating categorical."""
    return pd.Categorical(series, categories=RATING_ORDER, ordered=True)
