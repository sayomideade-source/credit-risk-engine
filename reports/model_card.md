# Model Card — credit-risk-engine (Phase 2)

## Selected Model
- **Winner (by PR-AUC):** `hist_gradient_boosting`
- **Artifact:** `models/model.joblib`
- **PR-AUC:** 0.5512
- **ROC-AUC:** 0.7781
- **Brier Score:** 0.1351
- **Worst decile calibration error:** 0.0183

## Split & Reproducibility
- Stratified 80/20 train/test split (`random_state=42`)
- Train rows: 24000
- Test rows: 6000
- Target: `default_next_month` (binary)
- Scaling (`StandardScaler`) fit strictly inside each sklearn `Pipeline` on training data only.

## Features Used (22)
- `LIMIT_BAL`
- `log10_limit_bal`
- `BILL_AMT1`
- `PAY_AMT1`
- `mean_bill_6m`
- `mean_payment_6m`
- `credit_utilisation`
- `mean_utilisation_6m`
- `bill_nonpositive`
- `payment_ratio`
- `mean_payment_ratio_6m`
- `pay_0_clamped`
- `pay_2_clamped`
- `pay_3_clamped`
- `pay_4_clamped`
- `pay_5_clamped`
- `pay_6_clamped`
- `max_months_late`
- `count_months_late_ge2`
- `late_status_trend`
- `bill_range`
- `bill_mean_abs_change`

## Excluded Audit-Only / Identifier Columns
- `ID`
- `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` (asserted excluded before training; also verified no feature name contains `age`, `sex`, `education`, or `marriage`).

## Held-Out Test Metrics (threshold = 0.50)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression` | 0.7520 | 0.5230 | 0.6518 | 0.3414 | 0.4481 | 0.1395 |
| `hist_gradient_boosting` | 0.7781 | 0.5512 | 0.6563 | 0.3655 | 0.4695 | 0.1351 |

## Limitations
- Trained on **2005 Taiwan credit-card data** (UCI dataset 350, Yeh 2009, CC BY 4.0).
- **Not UK data** and not calibrated to current macroeconomic, regulatory, or portfolio conditions.
- **Portfolio/educational use only — NOT for real lending or credit-underwriting decisions.**
- Threshold `0.50` is reported strictly for baseline comparison; expected-loss threshold optimization belongs to a later phase.
