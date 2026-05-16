"""Preprocessing and train/test split logic."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .utils import RANDOM_SEED


TARGET_COLUMN = "default_flag"

NUMERIC_FEATURES = [
    "revenue",
    "EBITDA_margin",
    "leverage_ratio",
    "interest_coverage_ratio",
    "debt_to_equity",
    "current_ratio",
    "cash_ratio",
    "operating_cash_flow_ratio",
    "revenue_growth",
    "EBITDA_growth",
    "total_debt",
    "market_cap",
    "asset_volatility",
    "years_since_founding",
    "macro_GDP_growth",
    "macro_unemployment",
    "macro_interest_rate",
    "macro_inflation",
    "prior_default_flag",
]

CATEGORICAL_FEATURES = ["sector", "region", "sp_rating"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
CONTEXT_COLUMNS = [
    "company_id",
    "sector",
    "region",
    "sp_rating",
    "exposure_at_default",
    "loss_given_default",
    "default_flag",
    "revenue",
    "leverage_ratio",
    "interest_coverage_ratio",
    "current_ratio",
    "cash_ratio",
    "asset_volatility",
]


@dataclass(frozen=True)
class CreditDataSplit:
    """Container for model-ready and context-preserving portfolio splits."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    train_context: pd.DataFrame
    test_context: pd.DataFrame


def _one_hot_encoder() -> OneHotEncoder:
    """Build a version-compatible OneHotEncoder."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def validate_input_columns(data: pd.DataFrame) -> None:
    """Validate required modeling columns and fail early with a useful message."""
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN, "exposure_at_default", "loss_given_default", "company_id"])
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")


def build_preprocessor() -> ColumnTransformer:
    """Create the sklearn preprocessing object.

    Numeric ratios are imputed but not scaled because tree-based gradient
    boosting does not require feature scaling. Categorical features are one-hot
    encoded with unknown-category handling for scenario and future scoring.
    """
    numeric_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def split_credit_data(
    data: pd.DataFrame,
    test_size: float = 0.25,
    seed: int = RANDOM_SEED,
) -> CreditDataSplit:
    """Split the portfolio into train/test samples with stratified default rates."""
    validate_input_columns(data)
    train_df, test_df = train_test_split(
        data,
        test_size=test_size,
        random_state=seed,
        stratify=data[TARGET_COLUMN],
    )

    X_train = train_df[FEATURE_COLUMNS].copy()
    X_test = test_df[FEATURE_COLUMNS].copy()
    y_train = train_df[TARGET_COLUMN].astype(int).copy()
    y_test = test_df[TARGET_COLUMN].astype(int).copy()

    context_columns = [column for column in CONTEXT_COLUMNS if column in data.columns]
    return CreditDataSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        train_context=train_df[context_columns].copy(),
        test_context=test_df[context_columns].copy(),
    )
