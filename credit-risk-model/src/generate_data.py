"""Synthetic corporate credit portfolio generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .utils import DATA_PATH, RANDOM_SEED, RATING_ORDER, SCENARIO_PATH, ensure_directories, sigmoid


SECTOR_PROFILES = {
    "Technology": {"weight": 0.12, "revenue_median_mn": 950, "margin": 0.23, "growth": 0.055, "leverage": -0.35, "vol": 0.08, "lgd": 0.00},
    "Healthcare": {"weight": 0.10, "revenue_median_mn": 780, "margin": 0.19, "growth": 0.035, "leverage": -0.10, "vol": 0.03, "lgd": -0.02},
    "Industrials": {"weight": 0.13, "revenue_median_mn": 1_150, "margin": 0.145, "growth": 0.020, "leverage": 0.15, "vol": 0.02, "lgd": 0.03},
    "Energy": {"weight": 0.08, "revenue_median_mn": 1_650, "margin": 0.18, "growth": 0.010, "leverage": 0.30, "vol": 0.10, "lgd": 0.05},
    "Consumer Discretionary": {"weight": 0.10, "revenue_median_mn": 620, "margin": 0.115, "growth": 0.020, "leverage": 0.20, "vol": 0.06, "lgd": 0.04},
    "Consumer Staples": {"weight": 0.09, "revenue_median_mn": 900, "margin": 0.125, "growth": 0.015, "leverage": -0.05, "vol": -0.02, "lgd": 0.00},
    "Financials": {"weight": 0.10, "revenue_median_mn": 1_350, "margin": 0.22, "growth": 0.018, "leverage": 0.55, "vol": 0.04, "lgd": 0.02},
    "Utilities": {"weight": 0.07, "revenue_median_mn": 1_050, "margin": 0.28, "growth": 0.010, "leverage": 0.55, "vol": -0.04, "lgd": -0.03},
    "Real Estate": {"weight": 0.07, "revenue_median_mn": 520, "margin": 0.30, "growth": 0.012, "leverage": 0.85, "vol": 0.05, "lgd": 0.08},
    "Telecommunications": {"weight": 0.06, "revenue_median_mn": 1_200, "margin": 0.26, "growth": 0.008, "leverage": 0.65, "vol": 0.02, "lgd": 0.02},
    "Materials": {"weight": 0.08, "revenue_median_mn": 760, "margin": 0.135, "growth": 0.012, "leverage": 0.20, "vol": 0.07, "lgd": 0.06},
}

REGION_PROFILES = {
    "North America": {"weight": 0.42, "gdp": 0.022, "unemployment": 0.044, "rate": 0.037, "inflation": 0.026, "risk": -0.05},
    "Europe": {"weight": 0.24, "gdp": 0.015, "unemployment": 0.063, "rate": 0.030, "inflation": 0.024, "risk": 0.05},
    "Asia Pacific": {"weight": 0.22, "gdp": 0.036, "unemployment": 0.049, "rate": 0.034, "inflation": 0.028, "risk": -0.02},
    "Latin America": {"weight": 0.08, "gdp": 0.020, "unemployment": 0.078, "rate": 0.061, "inflation": 0.046, "risk": 0.25},
    "Middle East & Africa": {"weight": 0.04, "gdp": 0.025, "unemployment": 0.092, "rate": 0.055, "inflation": 0.051, "risk": 0.30},
}


def _profile_array(labels: np.ndarray, profiles: dict[str, dict[str, float]], key: str) -> np.ndarray:
    return np.array([profiles[label][key] for label in labels])


def _assign_ratings(risk_score: np.ndarray) -> np.ndarray:
    """Assign S&P-style ratings from a continuous risk score."""
    cutoffs = np.quantile(risk_score, [0.02, 0.10, 0.32, 0.64, 0.84, 0.96])
    bucket = np.digitize(risk_score, cutoffs, right=True)
    return np.array(RATING_ORDER, dtype=object)[bucket]


def generate_synthetic_credit_data(n_counterparties: int = 7_500, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create a realistic synthetic corporate credit portfolio.

    The target is generated from a noisy structural risk process. Credit quality
    worsens with leverage, weak coverage, poor liquidity, prior defaults, low
    growth, high asset volatility, and adverse macro conditions.
    """
    rng = np.random.default_rng(seed)

    sectors = np.array(list(SECTOR_PROFILES))
    sector_probs = np.array([SECTOR_PROFILES[sector]["weight"] for sector in sectors])
    sector_probs = sector_probs / sector_probs.sum()
    sector = rng.choice(sectors, size=n_counterparties, p=sector_probs)

    regions = np.array(list(REGION_PROFILES))
    region_probs = np.array([REGION_PROFILES[region]["weight"] for region in regions])
    region_probs = region_probs / region_probs.sum()
    region = rng.choice(regions, size=n_counterparties, p=region_probs)

    sector_margin = _profile_array(sector, SECTOR_PROFILES, "margin")
    sector_growth = _profile_array(sector, SECTOR_PROFILES, "growth")
    sector_leverage = _profile_array(sector, SECTOR_PROFILES, "leverage")
    sector_volatility = _profile_array(sector, SECTOR_PROFILES, "vol")
    sector_lgd = _profile_array(sector, SECTOR_PROFILES, "lgd")
    revenue_median_mn = _profile_array(sector, SECTOR_PROFILES, "revenue_median_mn")

    region_gdp = _profile_array(region, REGION_PROFILES, "gdp")
    region_unemployment = _profile_array(region, REGION_PROFILES, "unemployment")
    region_rate = _profile_array(region, REGION_PROFILES, "rate")
    region_inflation = _profile_array(region, REGION_PROFILES, "inflation")
    region_risk = _profile_array(region, REGION_PROFILES, "risk")

    macro_gdp_growth = np.clip(rng.normal(region_gdp, 0.008), -0.025, 0.065)
    macro_unemployment = np.clip(rng.normal(region_unemployment, 0.010), 0.025, 0.13)
    macro_interest_rate = np.clip(rng.normal(region_rate, 0.008), 0.002, 0.095)
    macro_inflation = np.clip(rng.normal(region_inflation, 0.009), 0.002, 0.095)

    revenue_mn = rng.lognormal(mean=np.log(revenue_median_mn), sigma=0.95)
    revenue_mn = np.clip(revenue_mn, 25, 450_000)
    revenue = revenue_mn * 1_000_000

    revenue_growth = np.clip(
        rng.normal(sector_growth + 0.38 * (macro_gdp_growth - 0.022), 0.055),
        -0.32,
        0.34,
    )
    ebitda_margin = np.clip(
        rng.normal(sector_margin + 0.18 * revenue_growth - 0.22 * np.maximum(macro_inflation - 0.03, 0), 0.065),
        -0.09,
        0.48,
    )
    ebitda_growth = np.clip(
        revenue_growth + rng.normal(0.0, 0.070) + 0.20 * (ebitda_margin - sector_margin),
        -0.42,
        0.45,
    )

    leverage_ratio = np.clip(
        rng.normal(
            3.0
            + sector_leverage
            - 2.1 * revenue_growth
            - 1.4 * (ebitda_margin - sector_margin)
            + 5.0 * np.maximum(macro_interest_rate - 0.035, 0),
            1.10,
        ),
        0.15,
        9.75,
    )

    interest_coverage_ratio = np.clip(
        rng.lognormal(
            mean=np.log(np.maximum(0.55, 5.6 - 0.50 * leverage_ratio + 4.0 * ebitda_margin - 7.0 * macro_interest_rate)),
            sigma=0.42,
        ),
        0.15,
        24.0,
    )

    current_ratio = np.clip(
        rng.normal(1.45 + 1.25 * ebitda_margin - 0.06 * leverage_ratio - 0.55 * np.maximum(macro_rate := macro_interest_rate - 0.035, 0), 0.33),
        0.35,
        3.8,
    )
    cash_ratio = np.clip(
        rng.lognormal(mean=np.log(np.maximum(0.035, 0.22 + 0.35 * ebitda_margin - 0.015 * leverage_ratio)), sigma=0.55),
        0.01,
        1.25,
    )
    operating_cash_flow_ratio = np.clip(
        rng.normal(0.105 + 0.52 * ebitda_margin + 0.28 * revenue_growth - 0.035 * leverage_ratio, 0.085),
        -0.22,
        0.55,
    )

    positive_ebitda = revenue * np.maximum(ebitda_margin, 0.025)
    total_debt = np.clip(leverage_ratio * positive_ebitda * rng.lognormal(0.0, 0.18), 250_000, None)

    sales_multiple = np.clip(
        rng.lognormal(
            mean=np.log(np.maximum(0.18, 1.65 + 5.5 * ebitda_margin + 5.0 * revenue_growth - 1.7 * sector_volatility)),
            sigma=0.48,
        ),
        0.10,
        18.0,
    )
    market_cap = np.clip(revenue * sales_multiple, 2_000_000, None)
    debt_to_equity = np.clip(total_debt / np.maximum(market_cap, 1.0) * rng.lognormal(0.0, 0.20), 0.01, 8.5)

    asset_volatility = np.clip(
        rng.normal(
            0.24
            + sector_volatility
            + 0.020 * leverage_ratio
            - 0.10 * cash_ratio
            - 0.65 * np.maximum(revenue_growth, 0)
            + 0.50 * np.maximum(-revenue_growth, 0),
            0.060,
        ),
        0.07,
        0.86,
    )

    years_since_founding = np.clip(rng.gamma(shape=4.5, scale=8.0, size=n_counterparties) + rng.normal(0, 5, n_counterparties), 1, 165).round()

    z_leverage = (leverage_ratio - 3.1) / 1.45
    z_coverage = (4.2 - interest_coverage_ratio) / 2.25
    z_liquidity = (
        (1.25 - current_ratio) / 0.45
        + (0.18 - cash_ratio) / 0.13
        + (0.08 - operating_cash_flow_ratio) / 0.10
    ) / 3.0
    z_growth = ((0.015 - revenue_growth) / 0.055 + (0.010 - ebitda_growth) / 0.075) / 2.0
    z_macro = (
        (0.022 - macro_gdp_growth) / 0.020
        + (macro_unemployment - 0.052) / 0.020
        + (macro_interest_rate - 0.034) / 0.018
        + (macro_inflation - 0.027) / 0.018
    ) / 4.0
    z_volatility = (asset_volatility - 0.27) / 0.12

    prior_default_probability = sigmoid(
        -3.35
        + 0.50 * z_leverage
        + 0.50 * z_coverage
        + 0.35 * z_liquidity
        + 0.20 * z_macro
        + 0.20 * region_risk
    )
    prior_default_flag = rng.binomial(1, prior_default_probability)

    rating_score = (
        0.85 * z_leverage
        + 0.80 * z_coverage
        + 0.55 * z_liquidity
        + 0.55 * z_growth
        + 0.45 * z_macro
        + 0.55 * z_volatility
        + 1.05 * prior_default_flag
        + 0.25 * region_risk
        + rng.normal(0.0, 0.90, n_counterparties)
    )
    sp_rating = _assign_ratings(rating_score)
    rating_numeric = pd.Series(sp_rating).map({rating: idx for idx, rating in enumerate(RATING_ORDER)}).to_numpy()
    rating_centered = (rating_numeric - 3.0) / 2.0

    default_logit = (
        -4.05
        + 0.74 * z_leverage
        + 0.74 * z_coverage
        + 0.46 * z_liquidity
        + 0.45 * z_growth
        + 0.58 * z_macro
        + 0.66 * z_volatility
        + 1.25 * prior_default_flag
        + 0.55 * rating_centered
        + 0.24 * region_risk
        + rng.normal(0.0, 0.46, n_counterparties)
    )
    default_probability = np.clip(sigmoid(default_logit), 0.0004, 0.58)
    default_flag = rng.binomial(1, default_probability)

    exposure_ratio = np.clip(
        rng.lognormal(mean=np.log(0.075 + 0.010 * rating_numeric), sigma=0.55),
        0.006,
        0.42,
    )
    exposure_at_default = np.clip(revenue * exposure_ratio, 500_000, 1_250_000_000)
    loss_given_default = np.clip(
        rng.normal(0.38 + 0.025 * rating_numeric + sector_lgd + 0.05 * np.maximum(leverage_ratio - 4.0, 0), 0.075),
        0.16,
        0.88,
    )

    data = pd.DataFrame(
        {
            "company_id": [f"CP-{i:05d}" for i in range(1, n_counterparties + 1)],
            "sector": sector,
            "region": region,
            "revenue": revenue.round(2),
            "EBITDA_margin": ebitda_margin.round(4),
            "leverage_ratio": leverage_ratio.round(4),
            "interest_coverage_ratio": interest_coverage_ratio.round(4),
            "debt_to_equity": debt_to_equity.round(4),
            "current_ratio": current_ratio.round(4),
            "cash_ratio": cash_ratio.round(4),
            "operating_cash_flow_ratio": operating_cash_flow_ratio.round(4),
            "revenue_growth": revenue_growth.round(4),
            "EBITDA_growth": ebitda_growth.round(4),
            "total_debt": total_debt.round(2),
            "market_cap": market_cap.round(2),
            "asset_volatility": asset_volatility.round(4),
            "years_since_founding": years_since_founding.astype(int),
            "macro_GDP_growth": macro_gdp_growth.round(4),
            "macro_unemployment": macro_unemployment.round(4),
            "macro_interest_rate": macro_interest_rate.round(4),
            "macro_inflation": macro_inflation.round(4),
            "prior_default_flag": prior_default_flag.astype(int),
            "sp_rating": sp_rating,
            "exposure_at_default": exposure_at_default.round(2),
            "loss_given_default": loss_given_default.round(4),
            "default_flag": default_flag.astype(int),
        }
    )
    return data


def create_macro_scenarios() -> pd.DataFrame:
    """Create macroeconomic scenarios used by the stress-testing engine."""
    return pd.DataFrame(
        [
            {
                "scenario": "Base Case",
                "macro_GDP_growth_shock": 0.000,
                "macro_unemployment_shock": 0.000,
                "macro_interest_rate_shock": 0.000,
                "macro_inflation_shock": 0.000,
                "asset_volatility_multiplier": 1.00,
                "revenue_growth_shock": 0.000,
                "EBITDA_margin_shock": 0.000,
                "interest_coverage_multiplier": 1.00,
            },
            {
                "scenario": "Mild Recession",
                "macro_GDP_growth_shock": -0.025,
                "macro_unemployment_shock": 0.020,
                "macro_interest_rate_shock": 0.010,
                "macro_inflation_shock": 0.010,
                "asset_volatility_multiplier": 1.20,
                "revenue_growth_shock": -0.035,
                "EBITDA_margin_shock": -0.020,
                "interest_coverage_multiplier": 0.84,
            },
            {
                "scenario": "Severe Recession",
                "macro_GDP_growth_shock": -0.055,
                "macro_unemployment_shock": 0.055,
                "macro_interest_rate_shock": 0.030,
                "macro_inflation_shock": 0.024,
                "asset_volatility_multiplier": 1.55,
                "revenue_growth_shock": -0.075,
                "EBITDA_margin_shock": -0.055,
                "interest_coverage_multiplier": 0.58,
            },
        ]
    )


def save_synthetic_inputs(
    data_path: Path = DATA_PATH,
    scenario_path: Path = SCENARIO_PATH,
    n_counterparties: int = 7_500,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate and save synthetic portfolio and macro scenario inputs."""
    ensure_directories()
    data = generate_synthetic_credit_data(n_counterparties=n_counterparties, seed=seed)
    scenarios = create_macro_scenarios()
    data.to_csv(data_path, index=False)
    scenarios.to_csv(scenario_path, index=False)
    return data, scenarios


if __name__ == "__main__":
    portfolio, macro_scenarios = save_synthetic_inputs()
    print(f"Saved {len(portfolio):,} counterparties to {DATA_PATH}")
    print(f"Saved {len(macro_scenarios):,} scenarios to {SCENARIO_PATH}")
