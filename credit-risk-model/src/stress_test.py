"""Macroeconomic stress testing and limit recommendation logic."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from .preprocess import FEATURE_COLUMNS
from .utils import (
    INVESTMENT_GRADE,
    LIMIT_RECOMMENDATIONS_PATH,
    SCENARIO_PATH,
    SPECULATIVE_GRADE,
    STRESS_TEST_PATH,
)


def load_macro_scenarios(path: Path = SCENARIO_PATH) -> pd.DataFrame:
    """Load macro scenario definitions from CSV."""
    scenarios = pd.read_csv(path)
    required = {
        "scenario",
        "macro_GDP_growth_shock",
        "macro_unemployment_shock",
        "macro_interest_rate_shock",
        "macro_inflation_shock",
        "asset_volatility_multiplier",
        "revenue_growth_shock",
        "EBITDA_margin_shock",
        "interest_coverage_multiplier",
    }
    missing = sorted(required.difference(scenarios.columns))
    if missing:
        raise ValueError(f"Macro scenario file is missing required columns: {missing}")
    return scenarios


def apply_macro_scenario(X: pd.DataFrame, scenario: pd.Series) -> pd.DataFrame:
    """Apply macro and financial shocks to a feature matrix."""
    shocked = X.copy()
    shocked["macro_GDP_growth"] = np.clip(
        shocked["macro_GDP_growth"] + scenario["macro_GDP_growth_shock"], -0.12, 0.08
    )
    shocked["macro_unemployment"] = np.clip(
        shocked["macro_unemployment"] + scenario["macro_unemployment_shock"], 0.02, 0.18
    )
    shocked["macro_interest_rate"] = np.clip(
        shocked["macro_interest_rate"] + scenario["macro_interest_rate_shock"], 0.0, 0.14
    )
    shocked["macro_inflation"] = np.clip(
        shocked["macro_inflation"] + scenario["macro_inflation_shock"], 0.0, 0.14
    )
    shocked["asset_volatility"] = np.clip(
        shocked["asset_volatility"] * scenario["asset_volatility_multiplier"], 0.05, 1.05
    )
    shocked["revenue_growth"] = np.clip(
        shocked["revenue_growth"] + scenario["revenue_growth_shock"], -0.55, 0.40
    )
    shocked["EBITDA_margin"] = np.clip(
        shocked["EBITDA_margin"] + scenario["EBITDA_margin_shock"], -0.20, 0.55
    )
    shocked["interest_coverage_ratio"] = np.clip(
        shocked["interest_coverage_ratio"] * scenario["interest_coverage_multiplier"], 0.05, 28.0
    )
    return shocked[FEATURE_COLUMNS]


def _recommendation_reason(row: pd.Series, high_loss: float, extreme_loss: float) -> tuple[str, str]:
    """Return a CRM-style limit recommendation and its primary reason."""
    rating = row["sp_rating"]
    stressed_pd = row["stressed_predicted_pd"]
    pd_increase = row["pd_increase"]
    expected_loss = row["expected_loss"]
    leverage = row["leverage_ratio"]
    coverage = row["interest_coverage_ratio"]
    current_ratio = row.get("current_ratio", np.nan)

    if (
        stressed_pd >= 0.35
        or expected_loss >= extreme_loss
        or (rating == "CCC" and stressed_pd >= 0.18)
        or (rating in {"B", "CCC"} and pd_increase >= 0.14 and expected_loss >= high_loss)
    ):
        return "Freeze / Escalate", "severe PD, concentrated expected loss, or distressed rating"

    if (
        stressed_pd >= 0.18
        or pd_increase >= 0.075
        or expected_loss >= high_loss
        or leverage >= 5.75
        or coverage <= 1.35
        or (rating in {"B", "CCC"} and stressed_pd >= 0.12)
    ):
        return "Reduce Limit", "high stressed PD, leverage, weak coverage, or material EL"

    if (
        stressed_pd >= 0.075
        or pd_increase >= 0.030
        or rating in SPECULATIVE_GRADE
        or leverage >= 4.25
        or coverage <= 2.40
        or current_ratio <= 0.95
    ):
        return "Monitor", "moderate PD, non-investment-grade signal, or stress sensitivity"

    if rating in INVESTMENT_GRADE and stressed_pd < 0.075 and expected_loss < high_loss:
        return "Maintain Limit", "investment-grade profile with manageable stressed loss"

    return "Monitor", "requires routine watchlist review"


def build_limit_recommendations(
    stress_results: pd.DataFrame,
    severe_scenario: str = "Severe Recession",
    output_path: Path = LIMIT_RECOMMENDATIONS_PATH,
) -> pd.DataFrame:
    """Create counterparty-level CRM recommendations using severe stress outputs."""
    severe = stress_results.loc[stress_results["scenario"] == severe_scenario].copy()
    if severe.empty:
        raise ValueError(f"No rows found for severe scenario '{severe_scenario}'")

    high_loss = float(severe["expected_loss"].quantile(0.95))
    extreme_loss = float(severe["expected_loss"].quantile(0.99))

    recommendations = severe[
        [
            "company_id",
            "sector",
            "region",
            "sp_rating",
            "base_predicted_pd",
            "stressed_predicted_pd",
            "pd_increase",
            "exposure_at_default",
            "loss_given_default",
            "expected_loss",
            "leverage_ratio",
            "interest_coverage_ratio",
            "current_ratio",
            "cash_ratio",
        ]
    ].copy()
    actions = recommendations.apply(lambda row: _recommendation_reason(row, high_loss, extreme_loss), axis=1)
    recommendations["limit_recommendation"] = [action for action, _ in actions]
    recommendations["recommendation_reason"] = [reason for _, reason in actions]
    recommendations = recommendations.sort_values(
        ["limit_recommendation", "expected_loss"],
        ascending=[True, False],
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    recommendations.to_csv(output_path, index=False)
    return recommendations


def run_stress_tests(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    test_context: pd.DataFrame,
    scenarios: pd.DataFrame,
    output_path: Path = STRESS_TEST_PATH,
    recommendations_path: Path = LIMIT_RECOMMENDATIONS_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run scenario PD and expected-loss calculations for the test portfolio."""
    base_predicted_pd = pipeline.predict_proba(X_test)[:, 1]
    results = []

    for _, scenario in scenarios.iterrows():
        shocked_X = apply_macro_scenario(X_test, scenario)
        stressed_pd = pipeline.predict_proba(shocked_X)[:, 1]

        scenario_result = test_context.copy()
        scenario_result["scenario"] = scenario["scenario"]
        scenario_result["base_predicted_pd"] = base_predicted_pd
        scenario_result["stressed_predicted_pd"] = stressed_pd
        scenario_result["pd_increase"] = np.maximum(stressed_pd - base_predicted_pd, 0)
        scenario_result["expected_loss"] = (
            scenario_result["stressed_predicted_pd"]
            * scenario_result["loss_given_default"]
            * scenario_result["exposure_at_default"]
        )
        scenario_result["scenario_GDP_growth_shock"] = scenario["macro_GDP_growth_shock"]
        scenario_result["scenario_unemployment_shock"] = scenario["macro_unemployment_shock"]
        scenario_result["scenario_interest_rate_shock"] = scenario["macro_interest_rate_shock"]
        scenario_result["scenario_inflation_shock"] = scenario["macro_inflation_shock"]
        results.append(scenario_result)

    stress_results = pd.concat(results, ignore_index=True)
    recommendations = build_limit_recommendations(stress_results, output_path=recommendations_path)
    stress_results = stress_results.merge(
        recommendations[["company_id", "limit_recommendation", "recommendation_reason"]],
        on="company_id",
        how="left",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    stress_results.to_csv(output_path, index=False)
    return stress_results, recommendations
