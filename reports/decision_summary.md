# Expected-Loss Decision Summary (Phase 3.5)

## Methodology (No Test-Set Leakage)
- Threshold selection uses **5-fold out-of-fold (OOF) predictions strictly on the training set** (`24,000` clients, `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `clone(winning_pipeline)`).
- Selected thresholds are evaluated **once** on the held-out test set (`6,000` clients) against the naive `0.50` threshold.
- **Terminology:** "flagged" means **selected for proactive intervention** (e.g., outreach, payment-plan offer, or limit review) — **not** declined or rejected. "Not flagged" means no intervention triggered.

## Stated Hypothetical Assumptions (Not Real Bank Figures)
All NT$ figures below are illustrative scenario outputs derived from these assumptions on the 2005 Taiwan dataset, **not real bank savings**:
- **Exposure at default (EAD):** client credit limit (`LIMIT_BAL`, NT$).
- **Loss-given-default (LGD):** `60%` (base assumption).
- **Intervention cost:** `2%` of `LIMIT_BAL` per flagged client.
- **Prevention rate:** intervention prevents `50%` of would-be defaults among flagged clients.

## Unconstrained Optimum (Assumes Unlimited Intervention Capacity)
Because the hypothetical intervention cost (`2%`) is small relative to preventable loss per default (`60% × 50% = 30%`), the unconstrained optimum falls at `0.07` (break-even `0.02 / 0.30 = 0.0667`), flagging **`82.5%`** of test clients. **This assumes unlimited intervention capacity and is operationally unrealistic for a real collections team.**

| Split | Threshold | Flagged (share) | Defaults Caught | False Positives | Loss / Client (NT$) | Total Loss (NT$) | Saving vs No Int. / Client (NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OOF (train) | `0.07` (unconstrained) | 20,139 (83.9%) | 5,121 | 15,018 | 11,569 | 277,653,440 | 5,452 |
| OOF (train) | `0.50` (naive) | 2,814 (11.7%) | 1,909 | 905 | 14,908 | 357,783,720 | 2,113 |
| Test (held-out) | `0.07` (unconstrained) | 4,947 (82.5%) | 1,274 | 3,673 | 12,224 | 73,345,858 | 6,032 |
| Test (held-out) | `0.50` (naive) | 739 (12.3%) | 485 | 254 | 15,923 | 95,538,608 | 2,334 |

- **OOF hypothetical saving vs naive `0.50`:** `NT$ 3,339` per client (`NT$ 80,130,280` total on 24,000 train clients).
- **Held-out test hypothetical saving vs naive `0.50`:** `NT$ 3,699` per client (`NT$ 22,192,750` total on 6,000 test clients).

## Capacity-Constrained View (Held-Out Test Set, Thresholds from OOF)
Each threshold is the corresponding upper quantile of training OOF predicted probabilities, evaluated once on the held-out test set under the same hypothetical assumptions (`LGD=60%`, `cost=2%`, `prevention=50%`).

| Capacity | OOF Threshold | Test Flagged | Precision | Recall | Loss / Client (NT$) | Total Loss (NT$) | vs Naive `0.50` / Client (Total NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top 5% | `0.6886` | 326 (5.4%) | 0.712 | 0.175 | 17,205 | 103,232,208 | -1,282 (-7,693,600) |
| Top 10% | `0.5597` | 640 (10.7%) | 0.681 | 0.329 | 16,099 | 96,594,408 | -176 (-1,055,800) |
| Top 20% | `0.3384` | 1,199 (20.0%) | 0.562 | 0.508 | 14,796 | 88,777,208 | +1,127 (+6,761,400) |
| Top 30% | `0.2283` | 1,807 (30.1%) | 0.458 | 0.624 | 14,088 | 84,525,808 | +1,835 (+11,012,800) |

## OOF Sensitivity Analysis (Unconstrained)

| Scenario | LGD | Prevention Rate | OOF Optimum | OOF Flagged | Saving vs No Int. / Client (NT$) | Saving vs No Int. Total (NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 60% | 50% | `0.07` | 20,139 | 5,452 | 130,850,560 |
| Low LGD | 40% | 50% | `0.10` | 17,068 | 2,916 | 69,975,360 |
| High LGD | 80% | 50% | `0.05` | 22,293 | 8,106 | 194,539,960 |
| Low prevention | 60% | 25% | `0.14` | 13,004 | 1,775 | 42,594,960 |
| High prevention | 60% | 75% | `0.05` | 22,293 | 9,480 | 227,525,460 |

## Charts
- `reports/threshold_expected_loss.png` — OOF threshold vs hypothetical expected loss per client.
- `reports/calibration_deciles.png` — decile calibration curve for both Phase 2 models.

## Fairness Audit & Limitations
- Post-hoc audit evaluated on the held-out test set (`6,000` clients) at the OOF-chosen threshold `0.07` using audit-only columns (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`). Models were **not** retrained with demographics.
- **Largest flag-rate gap (groups with n >= 50):** `education` — High School (88.5%) vs Graduate School (77.1%) (**11.4%** spread).
- Full per-group breakdown (ROC-AUC, flag/not-flagged rate, FPR, FNR) is saved in `reports/fairness.csv`. Flagged means selected for intervention, **not** declined or rejected.
- **Honest limitations:** Excluding demographic columns does **not** guarantee fairness, because non-demographic inputs (especially `LIMIT_BAL`, bill amounts, and repayment history) correlate with protected attributes and historical credit access. Several subgroups (`EDUCATION` unknown/others, `MARRIAGE` unknown/others, `AGE` 60+) have small test counts, making their ROC-AUC, FPR, and FNR estimates noisy. Finally, this is a 2005 Taiwan dataset — disparities and base rates will not generalize directly to UK or modern lending portfolios, and this model must not be used for real credit decisions without legal, regulatory, and fairness remediation.
