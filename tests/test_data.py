"""Phase 1 data pipeline and SQL feature layer checks."""

from pathlib import Path
import sqlite3

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CLIENTS_CSV = ROOT / "data" / "processed" / "clients.csv"
FEATURES_CSV = ROOT / "data" / "processed" / "features.csv"
DB_PATH = ROOT / "data" / "credit.db"

EXPECTED_ROWS = 30000
EXPECTED_FEATURES = [
    "ID",
    "LIMIT_BAL",
    "log10_limit_bal",
    "BILL_AMT1",
    "PAY_AMT1",
    "mean_bill_6m",
    "mean_payment_6m",
    "credit_utilisation",
    "mean_utilisation_6m",
    "bill_nonpositive",
    "payment_ratio",
    "mean_payment_ratio_6m",
    "pay_0_clamped",
    "pay_2_clamped",
    "pay_3_clamped",
    "pay_4_clamped",
    "pay_5_clamped",
    "pay_6_clamped",
    "max_months_late",
    "count_months_late_ge2",
    "late_status_trend",
    "bill_range",
    "bill_mean_abs_change",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "default_next_month",
]


def test_clients_csv_shape_and_target_rate() -> None:
    df = pd.read_csv(CLIENTS_CSV)
    assert len(df) == EXPECTED_ROWS
    assert "default_next_month" in df.columns
    rate = df["default_next_month"].mean()
    assert 0.21 <= rate <= 0.23, f"Target rate {rate:.4f} outside [0.21, 0.23]"


def test_sqlite_table_row_count() -> None:
    assert DB_PATH.exists()
    with sqlite3.connect(DB_PATH) as conn:
        count = conn.execute("SELECT COUNT(*) FROM clients").fetchone()[0]
        view_count = conn.execute("SELECT COUNT(*) FROM client_features").fetchone()[0]
    assert count == EXPECTED_ROWS
    assert view_count == EXPECTED_ROWS


def test_features_no_nulls_and_schema() -> None:
    df = pd.read_csv(FEATURES_CSV)
    assert len(df) == EXPECTED_ROWS
    assert list(df.columns) == EXPECTED_FEATURES
    assert int(df.isna().sum().sum()) == 0


def test_credit_utilisation_sane_bounds() -> None:
    df = pd.read_csv(FEATURES_CSV)
    util = df["credit_utilisation"]
    assert util.notna().all()
    assert util.min() >= -5.0, f"Unexpectedly low credit_utilisation min: {util.min()}"
    assert util.max() <= 10.0, f"Unexpectedly high credit_utilisation max: {util.max()}"
