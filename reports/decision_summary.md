# Expected-Loss Decision Summary (Phase 3)

## Methodology (No Test-Set Leakage)
- Threshold selection uses **5-fold out-of-fold (OOF) predictions strictly on the training set** (`24,000` clients, `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `clone(winning_pipeline)`).
- The OOF-chosen threshold (`0.07`) is then evaluated **once** on the held-out test set (`6,000` clients) against the naive `0.50` threshold.

## Stated Assumptions (Portfolio Scenario — Not Calibrated to Real Lending)
- **Exposure at default (EAD):** client credit limit (`LIMIT_BAL`, NT$).
- **Loss-given-default (LGD):** `60%` (base assumption).
- **Intervention cost:** `2%` of `LIMIT_BAL` per flagged client.
- **Intervention effectiveness (prevention rate):** prevents `50%` of would-be defaults among flagged clients.

## Base-Case Results

| Split | Threshold | Flagged | Defaults Caught | False Positives | Loss w/o Int. (NT$) | Loss w/ Int. (NT$) | Saving vs No Int. (NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OOF (train) | `0.07` (chosen) | 20,139 | 5,121 | 15,018 | 408,504,000 | 277,653,440 | 130,850,560 |
| OOF (train) | `0.50` (naive) | 2,814 | 1,909 | 905 | 408,504,000 | 357,783,720 | 50,720,280 |
| Test (held-out) | `0.07` (chosen) | 4,947 | 1,274 | 3,673 | 109,540,608 | 73,345,858 | 36,194,750 (33.0%) |
| Test (held-out) | `0.50` (naive) | 739 | 485 | 254 | 109,540,608 | 95,538,608 | 14,002,000 |

- **OOF saving vs naive `0.50`:** `NT$ 80,130,280`
- **Held-out test saving vs naive `0.50`:** `NT$ 22,192,750`

## OOF Sensitivity Analysis

| Scenario | LGD | Prevention Rate | OOF Optimum Threshold | OOF Flagged | OOF Saving vs No Int. (NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base | 60% | 50% | `0.07` | 20,139 | 130,850,560 |
| Low LGD | 40% | 50% | `0.10` | 17,068 | 69,975,360 |
| High LGD | 80% | 50% | `0.05` | 22,293 | 194,539,960 |
| Low prevention | 60% | 25% | `0.14` | 13,004 | 42,594,960 |
| High prevention | 60% | 75% | `0.05` | 22,293 | 227,525,460 |

## Charts
- `reports/threshold_expected_loss.png` — OOF threshold vs expected loss curve.
- `reports/calibration_deciles.png` — decile calibration curve for both Phase 2 models.

## Fairness Audit & Limitations
- Post-hoc audit evaluated on the held-out test set (`6,000` clients) at the OOF-chosen threshold `0.07` using audit-only columns (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`). Models were **not** retrained with demographics.
- **Largest flag-rate gap (groups with n >= 50):** `education` — High School (88.5%) vs Graduate School (77.1%) (**11.4%** spread).
- Full per-group breakdown (ROC-AUC, flag/approval rate, FPR, FNR) is saved in `reports/fairness.csv`.
- **Honest limitations:** Excluding demographic columns does **not** guarantee fairness, because non-demographic inputs (especially `LIMIT_BAL`, bill amounts, and repayment history) correlate with protected attributes and historical credit access. Several subgroups (`EDUCATION` unknown/others, `MARRIAGE` unknown/others, `AGE` 60+) have small test counts, making their ROC-AUC, FPR, and FNR estimates noisy. Finally, this is a 2005 Taiwan dataset — disparities and base rates will not generalize directly to UK or modern lending portfolios, and this model must not be used for real credit decisions without legal, regulatory, and fairness remediation.
