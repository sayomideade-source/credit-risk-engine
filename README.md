# credit-risk-engine

Portfolio credit-risk project predicting next-month credit-card default probability from 6 months of repayment, bill, and payment history, followed by leak-free expected-loss threshold analysis, capacity-constrained decision views, a post-hoc fairness audit, and an interactive Streamlit dashboard.

## Problem

Given a credit-card client's recent 6-month repayment status, billing, and payment history:
1. Predict the probability of default next month (`default_next_month`).
2. Translate probabilities into a proactive **intervention decision** (flagged = selected for intervention, **not** declined or rejected) using out-of-fold expected-loss analysis.
3. Audit model outcomes across protected/demographic attributes that were strictly excluded from training.

## Data Source, Citation & Licence

- **Dataset:** Default of Credit Card Clients (30,000 clients, Taiwan, 2005; default rate `22.12%`, `6,636 / 30,000`).
- **Source:** [UCI Machine Learning Repository (Dataset 350)](https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip).
- **Citation:** Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. DOI: `10.24432/C55S3H`.
- **Licence:** CC BY 4.0.
- The raw `.xls` file contains two header rows; `src/load_data.py` reads with `header=1`, validates shape (`30,000` rows) and default rate (`21%–23%`), writes `data/processed/clients.csv`, and loads SQLite table `clients` in `data/credit.db`.

## SQL Feature Layer (`sql/features.sql`)

All feature engineering runs in SQLite SQL inside the `client_features` view (**22** engineered model features; **28** total columns including `ID`, 4 audit-only demographics, and `default_next_month`):

- **Credit capacity:** `LIMIT_BAL`, `log10_limit_bal` (SQLite 3.45.3 supports `LOG10()`).
- **Balances & payments:** `BILL_AMT1`, `PAY_AMT1`, `mean_bill_6m`, `mean_payment_6m`.
- **Utilisation:** `credit_utilisation` (`BILL_AMT1 / LIMIT_BAL`), `mean_utilisation_6m`.
- **Payment ratios (zero/negative-bill guarded to `0.0`):** `bill_nonpositive` indicator (`BILL_AMT1 <= 0`), `payment_ratio`, `mean_payment_ratio_6m`.
- **Delinquency history:** `pay_0_clamped`, `pay_2_clamped`–`pay_6_clamped` (`MAX(0, PAY_k)`), `max_months_late`, `count_months_late_ge2`, `late_status_trend` (`PAY_0 - PAY_6`).
- **Bill volatility:** `bill_range` (6-month `MAX - MIN`) and `bill_mean_abs_change` (average month-over-month absolute change). Standard SQLite lacks `STDDEV`, so these two SQL-native measures are used instead.
- **Audit-only demographics:** `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` are retained in the view solely for the post-hoc fairness audit and are asserted excluded before training. `limit_per_age` was removed in Phase 1.5 to prevent indirect age leakage.

## Model Comparison (Held-Out Test Set, `n = 6,000`)

Stratified 80/20 split (`24,000` train / `6,000` test, `random_state=42`). `StandardScaler` is fit strictly inside each sklearn `Pipeline` on training data only.

| Model | ROC-AUC | PR-AUC | Precision (0.50) | Recall (0.50) | F1 (0.50) | Brier Score | Worst Decile Error |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `logistic_regression` | 0.7520 | 0.5230 | 0.6518 | 0.3414 | 0.4481 | 0.1395 | 0.0381 (decile 6) |
| `hist_gradient_boosting` (selected) | **0.7781** | **0.5512** | **0.6563** | **0.3655** | **0.4695** | **0.1351** | **0.0183** (decile 8) |

`hist_gradient_boosting` won by **+0.0282 PR-AUC** and is saved to `models/model.joblib`.

## Decision Layer (Hypothetical Expected-Loss Scenario)

Threshold selection uses **5-fold out-of-fold (OOF) predictions strictly on the training set** (`StratifiedKFold`, `shuffle=True`, `random_state=42`). Selected thresholds are evaluated **once** on the held-out test set. All NT$ figures are **illustrative scenario outputs** under these stated assumptions — **not real bank savings**:

- Exposure at default = `LIMIT_BAL` (NT$)
- Loss-given-default (`LGD`) = `60%`
- Intervention cost per flagged client = `2%` of `LIMIT_BAL`
- Prevention rate among flagged would-be defaults = `50%`

### Unconstrained Optimum (Assumes Unlimited Intervention Capacity)
- **OOF-chosen threshold:** `0.07` (aligns with theoretical break-even `0.02 / (0.60 × 0.50) = 0.0667`).
- **Held-out test outcome vs naive `0.50`:** hypothetical saving of **NT$ 3,699/client** (`NT$ 22,192,750` total on 6,000 test clients), flagging **~82.5%** of clients. Because this assumes unlimited intervention capacity, it is operationally unrealistic.
- **OOF sensitivity range:** `0.05` (LGD `80%` or prevention `75%`) to `0.14` (prevention `25%`), with LGD `40%` → `0.10`.

### Capacity-Constrained View (Held-Out Test Set, OOF Quantile Thresholds)

| Capacity | OOF Threshold | Test Flagged | Precision | Recall | Loss / Client (NT$) | vs Naive `0.50` / Client (Total NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Top 5% | `0.6886` | 326 (5.4%) | 0.712 | 0.175 | 17,205 | -1,282 (-7,693,600) |
| Top 10% | `0.5597` | 640 (10.7%) | 0.681 | 0.329 | 16,099 | -176 (-1,055,800) |
| Top 20% | `0.3384` | 1,199 (20.0%) | 0.562 | 0.508 | 14,796 | +1,127 (+6,761,400) |
| Top 30% | `0.2283` | 1,807 (30.1%) | 0.458 | 0.624 | 14,088 | +1,835 (+11,012,800) |

See [reports/decision_summary.md](reports/decision_summary.md) for full tables and charts.

## Fairness Findings (Post-Hoc, Audit-Only Demographics)

Evaluated on the held-out test set at threshold `0.07` (where **flagged** = selected for intervention, **not** declined):

- **Largest flag-rate gap (`n >= 50`):** `education` — High School (`88.5%` flagged, `11.5%` not flagged, `n=1,014`) vs Graduate School (`77.1%` flagged, `22.9%` not flagged, `n=2,130`), an **11.4 pp** spread (FPR `85.5%` vs `73.0%`).
- `marriage`: Others (`91.2%`, `n=68`) vs Single (`82.0%`, `n=3,158`), **9.1 pp**.
- `age_band`: 60+ (`88.2%`, `n=76`) vs 30–39 (`79.3%`, `n=2,198`), **8.9 pp**.
- `sex`: Male (`82.8%`) vs Female (`82.2%`), **0.7 pp**.

Full breakdown: [reports/fairness.csv](reports/fairness.csv).

## Limitations

- Trained on **2005 Taiwan credit-card data** — not UK data and not representative of current macroeconomic or regulatory environments.
- **Portfolio/educational use only** — never for real lending or credit-underwriting decisions.
- Excluding demographic columns does not prevent indirect disparity: `LIMIT_BAL`, billing, and repayment signals correlate with protected attributes and historical credit access.
- Several demographic subgroups (`EDUCATION` unknown/others, `MARRIAGE` unknown/others, `AGE` 60+) have small test counts, making their metrics noisy.
- NT$ expected-loss outputs depend strictly on illustrative assumptions and are not real bank savings.

## How to Run Locally

```powershell
# 1. Create and activate virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Reproduce the pipeline in order
python src/load_data.py        # Download UCI dataset, save clients.csv & load SQLite
python src/build_features.py   # Run sql/features.sql and export features.csv
python src/train.py            # Train models, evaluate, calibrate, save model.joblib
python src/decision.py         # OOF threshold + capacity analysis + charts
python src/fairness.py         # Post-hoc fairness audit on test set

# 4. Run tests
pytest -v

# 5. Launch the Streamlit dashboard
streamlit run app.py
```

## Screenshots

*Placeholder — add screenshots of the three Streamlit views (`Score a client`, `Threshold explorer`, `Model card`) and key report charts here.*

## Repository Structure

```text
credit-risk-engine/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── credit.db                  (gitignored)
│   ├── processed/                 (gitignored CSVs)
│   └── raw/                       (gitignored download)
├── models/
│   └── model.joblib
├── reports/
│   ├── calibration.csv
│   ├── calibration_deciles.png
│   ├── capacity_analysis.csv
│   ├── decision_meta.json
│   ├── decision_summary.md
│   ├── fairness.csv
│   ├── metrics.json
│   ├── model_card.md
│   ├── threshold_analysis.csv
│   └── threshold_expected_loss.png
├── sql/
│   └── features.sql
├── src/
│   ├── build_features.py
│   ├── decision.py
│   ├── fairness.py
│   ├── load_data.py
│   └── train.py
└── tests/
    ├── test_data.py
    ├── test_decision.py
    └── test_model.py
```
