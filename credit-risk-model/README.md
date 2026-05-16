# Gradient-Boosted Corporate Credit Risk Model

This project demonstrates an end-to-end corporate credit risk workflow in Python: synthetic borrower data generation, probability of default modeling, S&P-style ratings benchmarking, macroeconomic stress testing, expected loss analytics, and CRM-style counterparty limit recommendations.

The latest verified run of `python main.py` achieved a holdout ROC AUC of **0.867** and a cross-validated ROC AUC of **0.859** on the synthetic portfolio. The result is produced by the model pipeline and saved in `outputs/model_metrics.json`; it is not hardcoded.

## Business Context

Firm Risk Management teams need a repeatable way to rank counterparties by credit quality, connect model-implied default risk to external rating categories, evaluate exposure sensitivity under recessionary macro conditions, and translate quantitative results into limit actions. This project mirrors that workflow using a realistic synthetic portfolio when proprietary corporate default data is unavailable.

## Project Structure

```text
credit-risk-model/
├── README.md
├── requirements.txt
├── data/
│   ├── synthetic_corporate_credit_data.csv
│   └── macro_scenarios.csv
├── notebooks/
│   └── model_development.ipynb
├── src/
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── ratings_benchmark.py
│   ├── stress_test.py
│   ├── risk_report.py
│   └── utils.py
├── outputs/
│   ├── model_metrics.json
│   ├── feature_importance.csv
│   ├── ratings_benchmark.csv
│   ├── stress_test_results.csv
│   └── credit_risk_report.md
├── models/
│   └── credit_pd_pipeline.joblib
└── main.py
```

## Dataset

The synthetic dataset contains 7,500 corporate counterparties across sectors and regions. Each borrower includes financial statement proxies, liquidity ratios, growth metrics, market variables, macroeconomic conditions, prior-default history, S&P-style rating, exposure at default, loss given default, and default outcome.

Default risk is generated from an economically motivated latent process:

- Higher leverage and debt-to-equity increase PD.
- Lower interest coverage, cash ratio, current ratio, and operating cash flow weaken credit quality.
- Negative revenue and EBITDA growth increase risk.
- Weaker GDP growth, higher unemployment, higher rates, and higher inflation raise cyclical default pressure.
- Prior default history and lower ratings increase default likelihood.
- Random noise is added so the model is strong but imperfect.

## Modeling Approach

The PD model uses a sklearn preprocessing pipeline with median imputation for numeric variables and one-hot encoding for categorical variables. The training script attempts to use XGBoost when available and falls back gracefully to sklearn `GradientBoostingClassifier`. The checked run used the sklearn fallback.

The model excludes `default_flag`, `exposure_at_default`, and `loss_given_default` from the PD feature matrix to avoid leakage. EAD and LGD are used after scoring to calculate expected loss.

## Evaluation

The evaluation module reports:

- ROC AUC
- Precision
- Recall
- F1-score
- Confusion matrix
- Brier score
- ROC curve
- Calibration curve

Latest checked metrics:

| Metric | Value |
| --- | ---: |
| Holdout ROC AUC | 0.867 |
| Cross-validated ROC AUC | 0.859 |
| Precision | 0.352 |
| Recall | 0.454 |
| F1-score | 0.396 |
| Brier score | 0.0429 |

## Ratings Benchmark

The model-implied PDs are benchmarked against S&P-style buckets: `AAA`, `AA`, `A`, `BBB`, `BB`, `B`, and `CCC`.

For each rating bucket, the workflow calculates:

- Counterparty count
- Average predicted PD
- Observed default rate
- Average exposure at default
- Expected loss
- Average LGD

The latest run is directionally aligned with the rating scale: lower-quality ratings have higher model-implied PDs.

## Stress Testing Framework

The stress engine applies three macro scenarios:

- Base Case
- Mild Recession
- Severe Recession

Each scenario shocks GDP growth, unemployment, interest rates, inflation, asset volatility, revenue growth, EBITDA margin, and interest coverage. The model then rescored the stressed portfolio and calculates:

```text
expected_loss = predicted_PD * loss_given_default * exposure_at_default
```

Results are saved at counterparty level and can be aggregated by sector, region, and rating.

## Limit Recommendation Logic

The recommendation engine assigns one of four actions:

- Maintain Limit
- Monitor
- Reduce Limit
- Freeze / Escalate

Rules combine stressed PD, PD increase from base case, expected loss concentration, rating quality, leverage, interest coverage, and liquidity. The intent is to mirror a credit risk management review queue rather than automate credit decisions.

## How to Run

Create and activate a virtual environment if desired, then install dependencies:

```bash
pip install -r requirements.txt
```

Run the full pipeline:

```bash
python main.py
```

The script will regenerate data, train the model, evaluate performance, benchmark ratings, run stress tests, generate recommendations, and write the markdown risk report.

## Example Outputs

- `outputs/model_metrics.json`: model validation metrics
- `outputs/feature_importance.csv`: ranked model drivers
- `outputs/predicted_probabilities.csv`: holdout PD predictions
- `outputs/ratings_benchmark.csv`: PD and expected loss by rating bucket
- `outputs/stress_test_results.csv`: scenario-level counterparty stress results
- `outputs/limit_recommendations.csv`: severe-scenario recommendation table
- `outputs/credit_risk_report.md`: structured risk management report
- `outputs/roc_curve.png`: ROC curve
- `outputs/calibration_curve.png`: calibration curve
- `models/credit_pd_pipeline.joblib`: trained sklearn pipeline

## Future Improvements

- Replace synthetic data with real borrower financials, rating histories, and observed default events.
- Add out-of-time validation and rating migration modeling.
- Calibrate PDs to long-run agency default studies.
- Add challenger models such as logistic regression, random forest, LightGBM, and calibrated XGBoost.
- Extend stress testing to collateral, wrong-way risk, and sector concentration limits.
- Add model monitoring artifacts such as PSI, drift checks, calibration tracking, and governance documentation.
