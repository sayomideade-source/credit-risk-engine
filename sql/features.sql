-- Phase 1.5 SQL feature layer for credit-risk-engine.
-- All feature engineering is performed in SQLite SQL against table `clients`.
--
-- Note on feature hygiene:
-- `limit_per_age` was removed because it derived from AGE (audit-only demographic).
--
-- Note on bill volatility:
-- Standard SQLite does not provide a built-in STDDEV function (nor a row-wise
-- standard deviation across columns). Bill volatility is therefore represented
-- by `bill_range` (6-month max minus min) and `bill_mean_abs_change` (average
-- month-over-month absolute bill change across the 5 consecutive transitions).
--
-- Note on payment ratio divide-by-zero / non-positive bills:
-- When a month's bill amount is <= 0, that month's payment ratio is set to 0.0
-- to avoid division by zero and sign inversion on credit balances.
-- `bill_nonpositive` flags BILL_AMT1 <= 0 so the guard value is distinguishable.
--
-- Note on math functions:
-- SQLite 3.45.3 provides built-in LOG10(); used with LIMIT_BAL > 0 guard.

DROP VIEW IF EXISTS client_features;

CREATE VIEW client_features AS
SELECT
    -- Identifier
    ID,

    -- Engineered model features (6-month history: *_1/*_0 = Sep 2005 latest, *_6 = Apr 2005 earliest)
    LIMIT_BAL,
    CASE
        WHEN LIMIT_BAL > 0 THEN LOG10(CAST(LIMIT_BAL AS REAL))
        ELSE 0.0
    END AS log10_limit_bal,

    BILL_AMT1,
    PAY_AMT1,

    (BILL_AMT1 + BILL_AMT2 + BILL_AMT3 + BILL_AMT4 + BILL_AMT5 + BILL_AMT6) / 6.0 AS mean_bill_6m,
    (PAY_AMT1 + PAY_AMT2 + PAY_AMT3 + PAY_AMT4 + PAY_AMT5 + PAY_AMT6) / 6.0 AS mean_payment_6m,

    COALESCE(CAST(BILL_AMT1 AS REAL) / NULLIF(LIMIT_BAL, 0), 0.0) AS credit_utilisation,
    COALESCE(
        (
            CAST(BILL_AMT1 AS REAL) + BILL_AMT2 + BILL_AMT3 +
            BILL_AMT4 + BILL_AMT5 + BILL_AMT6
        ) / (6.0 * NULLIF(LIMIT_BAL, 0)),
        0.0
    ) AS mean_utilisation_6m,

    CASE WHEN BILL_AMT1 <= 0 THEN 1 ELSE 0 END AS bill_nonpositive,

    CASE
        WHEN BILL_AMT1 > 0 THEN CAST(PAY_AMT1 AS REAL) / BILL_AMT1
        ELSE 0.0
    END AS payment_ratio,

    (
        CASE WHEN BILL_AMT1 > 0 THEN CAST(PAY_AMT1 AS REAL) / BILL_AMT1 ELSE 0.0 END +
        CASE WHEN BILL_AMT2 > 0 THEN CAST(PAY_AMT2 AS REAL) / BILL_AMT2 ELSE 0.0 END +
        CASE WHEN BILL_AMT3 > 0 THEN CAST(PAY_AMT3 AS REAL) / BILL_AMT3 ELSE 0.0 END +
        CASE WHEN BILL_AMT4 > 0 THEN CAST(PAY_AMT4 AS REAL) / BILL_AMT4 ELSE 0.0 END +
        CASE WHEN BILL_AMT5 > 0 THEN CAST(PAY_AMT5 AS REAL) / BILL_AMT5 ELSE 0.0 END +
        CASE WHEN BILL_AMT6 > 0 THEN CAST(PAY_AMT6 AS REAL) / BILL_AMT6 ELSE 0.0 END
    ) / 6.0 AS mean_payment_ratio_6m,

    MAX(0, PAY_0) AS pay_0_clamped,
    MAX(0, PAY_2) AS pay_2_clamped,
    MAX(0, PAY_3) AS pay_3_clamped,
    MAX(0, PAY_4) AS pay_4_clamped,
    MAX(0, PAY_5) AS pay_5_clamped,
    MAX(0, PAY_6) AS pay_6_clamped,

    MAX(0, PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6) AS max_months_late,

    (
        CASE WHEN PAY_0 >= 2 THEN 1 ELSE 0 END +
        CASE WHEN PAY_2 >= 2 THEN 1 ELSE 0 END +
        CASE WHEN PAY_3 >= 2 THEN 1 ELSE 0 END +
        CASE WHEN PAY_4 >= 2 THEN 1 ELSE 0 END +
        CASE WHEN PAY_5 >= 2 THEN 1 ELSE 0 END +
        CASE WHEN PAY_6 >= 2 THEN 1 ELSE 0 END
    ) AS count_months_late_ge2,

    (PAY_0 - PAY_6) AS late_status_trend,

    (
        MAX(BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6) -
        MIN(BILL_AMT1, BILL_AMT2, BILL_AMT3, BILL_AMT4, BILL_AMT5, BILL_AMT6)
    ) AS bill_range,

    (
        ABS(BILL_AMT1 - BILL_AMT2) +
        ABS(BILL_AMT2 - BILL_AMT3) +
        ABS(BILL_AMT3 - BILL_AMT4) +
        ABS(BILL_AMT4 - BILL_AMT5) +
        ABS(BILL_AMT5 - BILL_AMT6)
    ) / 5.0 AS bill_mean_abs_change,

    -- AUDIT-ONLY DEMOGRAPHIC COLUMNS (for later fairness audit ONLY — NEVER model inputs)
    SEX,
    EDUCATION,
    MARRIAGE,
    AGE,

    -- Target variable
    default_next_month
FROM clients;
