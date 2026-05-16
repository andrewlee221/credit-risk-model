"""Benchmark model-implied PDs against S&P-style rating buckets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import RATINGS_BENCHMARK_PATH, RATING_ORDER, ordered_rating_categorical


def create_ratings_benchmark(
    test_context: pd.DataFrame,
    predicted_pd: np.ndarray,
    output_path: Path = RATINGS_BENCHMARK_PATH,
) -> pd.DataFrame:
    """Aggregate predicted PD, observed default rate, EAD, and EL by rating."""
    benchmark_data = test_context.copy()
    benchmark_data["predicted_pd"] = predicted_pd
    benchmark_data["expected_loss"] = (
        benchmark_data["predicted_pd"]
        * benchmark_data["loss_given_default"]
        * benchmark_data["exposure_at_default"]
    )
    benchmark_data["sp_rating"] = ordered_rating_categorical(benchmark_data["sp_rating"])

    benchmark = (
        benchmark_data.groupby("sp_rating", observed=False)
        .agg(
            Count=("company_id", "count"),
            **{
                "Avg Predicted PD": ("predicted_pd", "mean"),
                "Observed Default Rate": ("default_flag", "mean"),
                "Avg EAD": ("exposure_at_default", "mean"),
                "Expected Loss": ("expected_loss", "sum"),
                "Avg LGD": ("loss_given_default", "mean"),
            },
        )
        .reset_index()
        .rename(columns={"sp_rating": "Rating"})
    )

    benchmark["Rating"] = pd.Categorical(benchmark["Rating"], categories=RATING_ORDER, ordered=True)
    benchmark = benchmark.sort_values("Rating")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    benchmark.to_csv(output_path, index=False)
    return benchmark


def rating_alignment_summary(benchmark: pd.DataFrame) -> dict[str, object]:
    """Assess whether weaker ratings carry higher average predicted PDs."""
    ordered = benchmark.copy()
    ordered["Rating"] = pd.Categorical(ordered["Rating"], categories=RATING_ORDER, ordered=True)
    ordered = ordered.sort_values("Rating")
    pd_values = ordered["Avg Predicted PD"].to_numpy()
    differences = np.diff(pd_values)
    violations = int(np.sum(differences < -0.0025))
    return {
        "is_directionally_aligned": bool(violations == 0),
        "monotonic_violations": violations,
        "best_rating_avg_pd": float(pd_values[0]) if len(pd_values) else np.nan,
        "worst_rating_avg_pd": float(pd_values[-1]) if len(pd_values) else np.nan,
    }
