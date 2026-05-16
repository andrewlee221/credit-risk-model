# Corporate Credit Risk Model and Stress Test Report

## Executive Summary

This report summarizes a gradient-boosted probability of default model built for a synthetic corporate counterparty portfolio. The holdout ROC AUC is **0.867**, with a Brier score of **0.0429**. Under the severe recession scenario, expected loss increases from **$12.00B** in the base case to **$34.82B**, a change of **190.25%**.

The workflow translates model output into credit risk management actions by combining stressed PD, PD sensitivity, expected loss concentration, rating quality, leverage, and interest coverage.

## Model Overview

- Model type: sklearn GradientBoostingClassifier
- Target: one-period corporate default indicator
- Scoring output: probability of default (PD)
- Validation design: stratified train/test split with cross-validated ROC AUC on the training sample
- Leakage controls: default outcome, EAD, and LGD are excluded from the PD feature matrix and used only for evaluation, expected loss, benchmarking, and recommendations

## Dataset Description

The synthetic dataset represents corporate borrowers across sectors and regions, with borrower-level financial statements, liquidity metrics, agency-style ratings, macroeconomic variables, EAD, LGD, and observed default outcomes. Default risk is generated from an economically motivated latent risk process: higher leverage, lower interest coverage, weaker liquidity, prior default history, adverse macro conditions, and lower ratings increase default probability.

## Key Features Used

The most influential model drivers in the fitted pipeline are leverage ratio, sp rating CCC, sp rating B, asset volatility, interest coverage ratio, and prior default flag.

| rank | feature | importance |
| --- | --- | --- |
| 1 | leverage_ratio | 15.93% |
| 2 | sp_rating_CCC | 14.72% |
| 3 | sp_rating_B | 8.92% |
| 4 | asset_volatility | 8.48% |
| 5 | interest_coverage_ratio | 7.86% |
| 6 | prior_default_flag | 4.54% |
| 7 | macro_inflation | 4.20% |
| 8 | market_cap | 3.75% |
| 9 | macro_interest_rate | 3.57% |
| 10 | current_ratio | 2.83% |

## Model Performance

| Metric | Value |
| --- | --- |
| ROC AUC | 0.867 |
| Cross-validated ROC AUC | 0.859 +/- 0.033 |
| Precision | 0.352 |
| Recall | 0.454 |
| F1-score | 0.396 |
| Brier score | 0.0429 |
| Classification threshold | 0.208 |

Confusion matrix: TN=1697, FP=81, FN=53, TP=44.

## Benchmark vs. S&P Ratings

The model is directionally aligned with the S&P-style rating scale: weaker ratings carry higher average predicted PDs.

| Rating | Count | Avg Predicted PD | Observed Default Rate | Avg EAD | Expected Loss |
| --- | --- | --- | --- | --- | --- |
| AAA | 44 | 0.59% | 0.00% | $93.32M | $8.88M |
| AA | 153 | 0.69% | 0.00% | $151.21M | $88.04M |
| A | 401 | 0.94% | 0.50% | $147.77M | $256.13M |
| BBB | 599 | 1.36% | 1.34% | $175.48M | $756.41M |
| BB | 379 | 5.45% | 5.80% | $196.60M | $2.02B |
| B | 215 | 16.11% | 18.14% | $224.90M | $5.28B |
| CCC | 84 | 35.06% | 30.95% | $231.75M | $3.58B |

## Stress Testing Methodology

The stress engine applies three macroeconomic scenarios to the test portfolio: Base Case, Mild Recession, and Severe Recession. Scenario shocks lower GDP growth, increase unemployment, increase funding rates and inflation, raise asset volatility, reduce revenue growth and EBITDA margin, and compress interest coverage. The fitted model then rescored each shocked portfolio. Expected loss is calculated as:

`expected_loss = predicted_PD * loss_given_default * exposure_at_default`

## Scenario Results

| scenario | Counterparties | Avg Stressed PD | Avg PD Increase | Total EAD | Expected Loss |
| --- | --- | --- | --- | --- | --- |
| Base Case | 1875 | 5.23% | 0.00% | $333.94B | $12.00B |
| Mild Recession | 1875 | 10.76% | 5.57% | $333.94B | $24.70B |
| Severe Recession | 1875 | 15.50% | 10.31% | $333.94B | $34.82B |

## Sector-Level Expected Loss Summary

| sector | Counterparties | Avg Stressed PD | Avg PD Increase | Total EAD | Expected Loss |
| --- | --- | --- | --- | --- | --- |
| Financials | 172 | 19.07% | 12.74% | $42.41B | $6.61B |
| Energy | 122 | 19.70% | 12.50% | $40.61B | $5.18B |
| Industrials | 242 | 13.71% | 9.93% | $43.86B | $4.43B |
| Telecommunications | 109 | 25.82% | 18.83% | $22.53B | $3.69B |
| Utilities | 130 | 18.39% | 12.47% | $27.71B | $3.13B |
| Materials | 163 | 15.56% | 9.08% | $24.41B | $2.64B |
| Consumer Discretionary | 180 | 20.62% | 11.38% | $21.53B | $2.32B |
| Consumer Staples | 198 | 11.38% | 7.61% | $32.36B | $2.31B |
| Healthcare | 201 | 11.54% | 8.37% | $29.40B | $1.64B |
| Technology | 235 | 7.96% | 5.86% | $38.39B | $1.60B |

## Rating-Level Expected Loss Summary

| Rating | Counterparties | Avg Stressed PD | Avg PD Increase | Expected Loss |
| --- | --- | --- | --- | --- |
| AAA | 44 | 1.50% | 0.91% | $28.91M |
| AA | 153 | 2.81% | 2.12% | $314.28M |
| A | 401 | 4.65% | 3.71% | $1.66B |
| BBB | 599 | 7.18% | 5.82% | $4.25B |
| BB | 379 | 22.66% | 17.22% | $9.65B |
| B | 215 | 42.48% | 26.41% | $12.74B |
| CCC | 84 | 55.62% | 21.26% | $6.18B |

## Top 10 Counterparties by Stressed Expected Loss

| Company | Sector | Region | Rating | Severe PD | PD Increase | EAD | Expected Loss | Recommendation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CP-02972 | Financials | Europe | B | 94.41% | 37.68% | $1.23B | $730.13M | Freeze / Escalate |
| CP-06766 | Financials | Europe | B | 81.66% | 53.34% | $1.13B | $456.18M | Freeze / Escalate |
| CP-07446 | Financials | Europe | B | 84.91% | 50.28% | $1.09B | $450.83M | Freeze / Escalate |
| CP-05526 | Telecommunications | North America | CCC | 87.87% | 36.74% | $649.06M | $410.82M | Freeze / Escalate |
| CP-00757 | Industrials | Asia Pacific | BB | 39.57% | 26.71% | $1.21B | $379.30M | Freeze / Escalate |
| CP-01700 | Utilities | Europe | BB | 57.05% | 52.39% | $1.25B | $345.58M | Freeze / Escalate |
| CP-06936 | Financials | Asia Pacific | BB | 50.11% | 43.37% | $1.25B | $335.33M | Freeze / Escalate |
| CP-00706 | Consumer Staples | North America | B | 81.03% | 58.95% | $754.76M | $335.31M | Freeze / Escalate |
| CP-04723 | Industrials | Asia Pacific | B | 68.79% | 46.14% | $989.73M | $315.82M | Freeze / Escalate |
| CP-03376 | Energy | Europe | BB | 59.07% | 49.23% | $995.57M | $309.93M | Freeze / Escalate |

## Limit Recommendations

Recommendations are calibrated for credit risk management review rather than automated limit changes. The logic combines stressed PD, PD increase, expected loss concentration, credit rating, leverage ratio, interest coverage ratio, and liquidity.

| Recommendation | Count | Severe Expected Loss |
| --- | --- | --- |
| Freeze / Escalate | 263 | $21.32B |
| Reduce Limit | 527 | $10.17B |
| Monitor | 555 | $2.55B |
| Maintain Limit | 530 | $777.12M |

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
