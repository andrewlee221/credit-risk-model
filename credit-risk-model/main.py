"""Run the full corporate credit risk modeling workflow."""

from __future__ import annotations

import os

import pandas as pd

from src.evaluate_model import evaluate_credit_model
from src.generate_data import save_synthetic_inputs
from src.preprocess import split_credit_data
from src.ratings_benchmark import create_ratings_benchmark, rating_alignment_summary
from src.risk_report import generate_credit_risk_report
from src.stress_test import run_stress_tests
from src.train_model import train_credit_model
from src.utils import (
    DATA_PATH,
    MODEL_PATH,
    OUTPUT_DIR,
    RANDOM_SEED,
    REPORT_PATH,
    SCENARIO_PATH,
    ensure_directories,
)


def main() -> None:
    """Execute the end-to-end PD modeling and stress-testing pipeline."""
    ensure_directories()
    os.environ.setdefault("MPLCONFIGDIR", str(OUTPUT_DIR / ".matplotlib"))

    print("Step 1/7 - Generating synthetic corporate credit data and macro scenarios...")
    portfolio, scenarios = save_synthetic_inputs(
        data_path=DATA_PATH,
        scenario_path=SCENARIO_PATH,
        n_counterparties=7_500,
        seed=RANDOM_SEED,
    )
    print(
        f"  Saved {len(portfolio):,} counterparties. "
        f"Portfolio default rate: {portfolio['default_flag'].mean():.2%}"
    )

    print("Step 2/7 - Preprocessing data and creating stratified train/test split...")
    split = split_credit_data(portfolio, test_size=0.25, seed=RANDOM_SEED)
    print(
        f"  Train rows: {len(split.X_train):,}; Test rows: {len(split.X_test):,}; "
        f"Test default rate: {split.y_test.mean():.2%}"
    )

    print("Step 3/7 - Training gradient-boosted probability of default model...")
    training = train_credit_model(split.X_train, split.y_train, seed=RANDOM_SEED)
    print(f"  Model: {training.model_type}")
    print(f"  Cross-validated AUC: {pd.Series(training.cv_auc_scores).mean():.3f}")
    print(f"  Saved trained pipeline to {MODEL_PATH}")

    print("Step 4/7 - Evaluating holdout performance and saving metrics...")
    metrics, predicted_pd = evaluate_credit_model(
        training.pipeline,
        split.X_test,
        split.y_test,
        split.test_context,
        model_type=training.model_type,
        cv_auc_scores=training.cv_auc_scores,
    )
    print(f"  Holdout ROC AUC: {metrics['roc_auc']:.3f}")
    print(f"  Precision: {metrics['precision']:.3f}; Recall: {metrics['recall']:.3f}; F1: {metrics['f1_score']:.3f}")

    print("Step 5/7 - Benchmarking model-implied PDs against S&P-style ratings...")
    benchmark = create_ratings_benchmark(split.test_context, predicted_pd)
    alignment = rating_alignment_summary(benchmark)
    print(
        "  Rating alignment: "
        + ("directionally aligned" if alignment["is_directionally_aligned"] else "review monotonicity")
    )

    print("Step 6/7 - Running macroeconomic stress tests and limit recommendations...")
    stress_results, recommendations = run_stress_tests(
        training.pipeline,
        split.X_test,
        split.test_context,
        scenarios,
    )
    severe = stress_results.loc[stress_results["scenario"] == "Severe Recession"]
    print(f"  Severe scenario expected loss: ${severe['expected_loss'].sum():,.0f}")
    print("  Limit recommendations:")
    for action, count in recommendations["limit_recommendation"].value_counts().items():
        print(f"    {action}: {count:,}")

    print("Step 7/7 - Generating structured credit risk report...")
    generate_credit_risk_report()
    print(f"  Report saved to {REPORT_PATH}")

    print("\nPipeline complete.")
    print(f"Final holdout AUC: {metrics['roc_auc']:.3f}")


if __name__ == "__main__":
    main()
