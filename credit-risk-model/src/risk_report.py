"""Markdown credit risk report generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .ratings_benchmark import rating_alignment_summary
from .utils import (
    FEATURE_IMPORTANCE_PATH,
    LIMIT_RECOMMENDATIONS_PATH,
    METRICS_PATH,
    RATINGS_BENCHMARK_PATH,
    REPORT_PATH,
    STRESS_TEST_PATH,
    format_currency,
    format_number,
    format_pct,
    load_json,
    markdown_table,
    ordered_rating_categorical,
)


def _scenario_summary(stress_results: pd.DataFrame) -> pd.DataFrame:
    summary = (
        stress_results.groupby("scenario", observed=False)
        .agg(
            Counterparties=("company_id", "nunique"),
            **{
                "Avg Stressed PD": ("stressed_predicted_pd", "mean"),
                "Avg PD Increase": ("pd_increase", "mean"),
                "Total EAD": ("exposure_at_default", "sum"),
                "Expected Loss": ("expected_loss", "sum"),
            },
        )
        .reset_index()
    )
    order = ["Base Case", "Mild Recession", "Severe Recession"]
    summary["scenario"] = pd.Categorical(summary["scenario"], categories=order, ordered=True)
    return summary.sort_values("scenario")


def _severe_subset(stress_results: pd.DataFrame) -> pd.DataFrame:
    severe = stress_results.loc[stress_results["scenario"] == "Severe Recession"].copy()
    if severe.empty:
        severe = stress_results.copy()
    severe["sp_rating"] = ordered_rating_categorical(severe["sp_rating"])
    return severe


def _risk_driver_sentence(feature_importance: pd.DataFrame) -> str:
    top_features = feature_importance.head(6)["feature"].tolist()
    cleaned = [feature.replace("_", " ") for feature in top_features]
    return ", ".join(cleaned[:-1]) + f", and {cleaned[-1]}" if len(cleaned) > 1 else cleaned[0]


def generate_credit_risk_report(
    metrics_path: Path = METRICS_PATH,
    benchmark_path: Path = RATINGS_BENCHMARK_PATH,
    stress_path: Path = STRESS_TEST_PATH,
    recommendations_path: Path = LIMIT_RECOMMENDATIONS_PATH,
    feature_importance_path: Path = FEATURE_IMPORTANCE_PATH,
    report_path: Path = REPORT_PATH,
) -> str:
    """Generate a structured markdown report for credit risk management."""
    metrics = load_json(metrics_path)
    benchmark = pd.read_csv(benchmark_path)
    stress_results = pd.read_csv(stress_path)
    recommendations = pd.read_csv(recommendations_path)
    feature_importance = pd.read_csv(feature_importance_path)

    scenario_summary = _scenario_summary(stress_results)
    severe = _severe_subset(stress_results)
    base_el = float(scenario_summary.loc[scenario_summary["scenario"] == "Base Case", "Expected Loss"].iloc[0])
    severe_el = float(scenario_summary.loc[scenario_summary["scenario"] == "Severe Recession", "Expected Loss"].iloc[0])
    severe_el_increase = (severe_el / base_el - 1.0) if base_el else np.nan

    sector_summary = (
        severe.groupby("sector", observed=False)
        .agg(
            Counterparties=("company_id", "count"),
            **{
                "Avg Stressed PD": ("stressed_predicted_pd", "mean"),
                "Avg PD Increase": ("pd_increase", "mean"),
                "Expected Loss": ("expected_loss", "sum"),
                "Total EAD": ("exposure_at_default", "sum"),
            },
        )
        .reset_index()
        .sort_values("Expected Loss", ascending=False)
    )

    rating_summary = (
        severe.groupby("sp_rating", observed=False)
        .agg(
            Counterparties=("company_id", "count"),
            **{
                "Avg Stressed PD": ("stressed_predicted_pd", "mean"),
                "Avg PD Increase": ("pd_increase", "mean"),
                "Expected Loss": ("expected_loss", "sum"),
            },
        )
        .reset_index()
        .rename(columns={"sp_rating": "Rating"})
        .sort_values("Rating")
    )

    top_counterparties = severe.nlargest(10, "expected_loss")[
        [
            "company_id",
            "sector",
            "region",
            "sp_rating",
            "stressed_predicted_pd",
            "pd_increase",
            "exposure_at_default",
            "expected_loss",
            "limit_recommendation",
        ]
    ].rename(
        columns={
            "company_id": "Company",
            "sector": "Sector",
            "region": "Region",
            "sp_rating": "Rating",
            "stressed_predicted_pd": "Severe PD",
            "pd_increase": "PD Increase",
            "exposure_at_default": "EAD",
            "expected_loss": "Expected Loss",
            "limit_recommendation": "Recommendation",
        }
    )

    recommendation_counts = (
        recommendations.groupby("limit_recommendation", observed=False)
        .agg(Count=("company_id", "count"), Expected_Loss=("expected_loss", "sum"))
        .reset_index()
        .rename(columns={"limit_recommendation": "Recommendation", "Expected_Loss": "Severe Expected Loss"})
        .sort_values("Severe Expected Loss", ascending=False)
    )

    alignment = rating_alignment_summary(benchmark)
    alignment_text = (
        "The model is directionally aligned with the S&P-style rating scale: weaker ratings carry higher average predicted PDs."
        if alignment["is_directionally_aligned"]
        else f"The benchmark shows {alignment['monotonic_violations']} minor monotonicity break(s), which should be reviewed during validation."
    )

    report = f"""# Corporate Credit Risk Model and Stress Test Report

## Executive Summary

This report summarizes a gradient-boosted probability of default model built for a synthetic corporate counterparty portfolio. The holdout ROC AUC is **{metrics["roc_auc"]:.3f}**, with a Brier score of **{metrics["brier_score"]:.4f}**. Under the severe recession scenario, expected loss increases from **{format_currency(base_el)}** in the base case to **{format_currency(severe_el)}**, a change of **{format_pct(severe_el_increase)}**.

The workflow translates model output into credit risk management actions by combining stressed PD, PD sensitivity, expected loss concentration, rating quality, leverage, and interest coverage.

## Model Overview

- Model type: {metrics["model_type"]}
- Target: one-period corporate default indicator
- Scoring output: probability of default (PD)
- Validation design: stratified train/test split with cross-validated ROC AUC on the training sample
- Leakage controls: default outcome, EAD, and LGD are excluded from the PD feature matrix and used only for evaluation, expected loss, benchmarking, and recommendations

## Dataset Description

The synthetic dataset represents corporate borrowers across sectors and regions, with borrower-level financial statements, liquidity metrics, agency-style ratings, macroeconomic variables, EAD, LGD, and observed default outcomes. Default risk is generated from an economically motivated latent risk process: higher leverage, lower interest coverage, weaker liquidity, prior default history, adverse macro conditions, and lower ratings increase default probability.

## Key Features Used

The most influential model drivers in the fitted pipeline are { _risk_driver_sentence(feature_importance) }.

{markdown_table(feature_importance.head(10).assign(importance=lambda df: df["importance"]), columns=["rank", "feature", "importance"], formatters={"importance": lambda value: format_pct(float(value), 2)})}

## Model Performance

{markdown_table(pd.DataFrame([
    {"Metric": "ROC AUC", "Value": f'{metrics["roc_auc"]:.3f}'},
    {"Metric": "Cross-validated ROC AUC", "Value": f'{metrics["cv_auc_mean"]:.3f} +/- {metrics["cv_auc_std"]:.3f}'},
    {"Metric": "Precision", "Value": f'{metrics["precision"]:.3f}'},
    {"Metric": "Recall", "Value": f'{metrics["recall"]:.3f}'},
    {"Metric": "F1-score", "Value": f'{metrics["f1_score"]:.3f}'},
    {"Metric": "Brier score", "Value": f'{metrics["brier_score"]:.4f}'},
    {"Metric": "Classification threshold", "Value": f'{metrics["classification_threshold"]:.3f}'},
]))}

Confusion matrix: TN={metrics["confusion_matrix"]["true_negative"]}, FP={metrics["confusion_matrix"]["false_positive"]}, FN={metrics["confusion_matrix"]["false_negative"]}, TP={metrics["confusion_matrix"]["true_positive"]}.

## Benchmark vs. S&P Ratings

{alignment_text}

{markdown_table(
    benchmark,
    columns=["Rating", "Count", "Avg Predicted PD", "Observed Default Rate", "Avg EAD", "Expected Loss"],
    formatters={
        "Avg Predicted PD": lambda value: format_pct(float(value)),
        "Observed Default Rate": lambda value: format_pct(float(value)),
        "Avg EAD": lambda value: format_currency(float(value)),
        "Expected Loss": lambda value: format_currency(float(value)),
    },
)}

## Stress Testing Methodology

The stress engine applies three macroeconomic scenarios to the test portfolio: Base Case, Mild Recession, and Severe Recession. Scenario shocks lower GDP growth, increase unemployment, increase funding rates and inflation, raise asset volatility, reduce revenue growth and EBITDA margin, and compress interest coverage. The fitted model then rescored each shocked portfolio. Expected loss is calculated as:

`expected_loss = predicted_PD * loss_given_default * exposure_at_default`

## Scenario Results

{markdown_table(
    scenario_summary,
    columns=["scenario", "Counterparties", "Avg Stressed PD", "Avg PD Increase", "Total EAD", "Expected Loss"],
    formatters={
        "Avg Stressed PD": lambda value: format_pct(float(value)),
        "Avg PD Increase": lambda value: format_pct(float(value)),
        "Total EAD": lambda value: format_currency(float(value)),
        "Expected Loss": lambda value: format_currency(float(value)),
    },
)}

## Sector-Level Expected Loss Summary

{markdown_table(
    sector_summary,
    columns=["sector", "Counterparties", "Avg Stressed PD", "Avg PD Increase", "Total EAD", "Expected Loss"],
    formatters={
        "Avg Stressed PD": lambda value: format_pct(float(value)),
        "Avg PD Increase": lambda value: format_pct(float(value)),
        "Total EAD": lambda value: format_currency(float(value)),
        "Expected Loss": lambda value: format_currency(float(value)),
    },
    max_rows=10,
)}

## Rating-Level Expected Loss Summary

{markdown_table(
    rating_summary,
    columns=["Rating", "Counterparties", "Avg Stressed PD", "Avg PD Increase", "Expected Loss"],
    formatters={
        "Avg Stressed PD": lambda value: format_pct(float(value)),
        "Avg PD Increase": lambda value: format_pct(float(value)),
        "Expected Loss": lambda value: format_currency(float(value)),
    },
)}

## Top 10 Counterparties by Stressed Expected Loss

{markdown_table(
    top_counterparties,
    formatters={
        "Severe PD": lambda value: format_pct(float(value)),
        "PD Increase": lambda value: format_pct(float(value)),
        "EAD": lambda value: format_currency(float(value)),
        "Expected Loss": lambda value: format_currency(float(value)),
    },
)}

## Limit Recommendations

Recommendations are calibrated for credit risk management review rather than automated limit changes. The logic combines stressed PD, PD increase, expected loss concentration, credit rating, leverage ratio, interest coverage ratio, and liquidity.

{markdown_table(
    recommendation_counts,
    columns=["Recommendation", "Count", "Severe Expected Loss"],
    formatters={"Severe Expected Loss": lambda value: format_currency(float(value))},
)}

- Maintain Limit: low stressed PD, investment-grade profile, and manageable expected loss.
- Monitor: moderate PD, non-investment-grade signal, elevated leverage, weak liquidity, or moderate stress sensitivity.
- Reduce Limit: high stressed PD, large PD increase, weak coverage, high leverage, or material expected loss.
- Freeze / Escalate: very high stressed PD, distressed rating profile, or extreme expected loss concentration.

## Key Risk Drivers

Key drivers are consistent with credit fundamentals: leverage and coverage capture debt service capacity; liquidity ratios capture near-term resilience; growth and margin trends capture operating momentum; asset volatility captures uncertainty in firm value; macro variables capture cyclical stress; and prior default history captures borrower credit behavior.

## Model Limitations

- The portfolio is synthetic and should not be interpreted as a production default study.
- S&P-style ratings are simulated proxies rather than licensed agency ratings.
- The model uses a single-period default target and does not estimate full transition matrices.
- Probability calibration should be revisited with real observed default history before production use.
- Stress shocks are deterministic and do not model second-order contagion, collateral liquidation, or wrong-way risk.

## Next Steps

- Replace synthetic observations with actual borrower financials, rating histories, and default events.
- Add time-based validation, out-of-time testing, and reject-inference considerations.
- Calibrate PDs to long-run default rates by rating and region.
- Extend the framework to rating migration, exposure simulation, covenant triggers, and portfolio concentration limits.
- Add model governance artifacts: population stability, sensitivity analysis, challenger models, and monitoring thresholds.
"""

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    return report
