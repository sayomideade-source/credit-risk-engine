"""Download, clean, validate, and load the UCI Credit Card Default dataset."""

from pathlib import Path
import sqlite3
import urllib.request
import zipfile

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ZIP_PATH = RAW_DIR / "default_of_credit_card_clients.zip"
CSV_PATH = PROCESSED_DIR / "clients.csv"
DB_PATH = ROOT / "data" / "credit.db"

EXPECTED_ROWS = 30000
MIN_DEFAULT_RATE = 0.21
MAX_DEFAULT_RATE = 0.23
TARGET_RAW_COL = "default payment next month"
TARGET_COL = "default_next_month"


def download_and_extract() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not ZIP_PATH.exists():
        print(f"Downloading {DATA_URL} ...")
        urllib.request.urlretrieve(DATA_URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(RAW_DIR)
        xls_members = [m for m in zf.namelist() if m.lower().endswith((".xls", ".xlsx"))]
    if not xls_members:
        raise FileNotFoundError(f"No .xls/.xlsx file found inside {ZIP_PATH}")
    return RAW_DIR / xls_members[0]


def load_and_clean(xls_path: Path) -> pd.DataFrame:
    # The UCI .xls has two header rows: row 0 has X1..X23/Y, row 1 has actual names.
    df = pd.read_excel(xls_path, header=1)
    df.columns = [str(c).strip() for c in df.columns]

    if TARGET_RAW_COL not in df.columns:
        raise ValueError(
            f"Expected target column '{TARGET_RAW_COL}' not found. "
            f"Columns present: {list(df.columns)}"
        )

    df = df.rename(columns={TARGET_RAW_COL: TARGET_COL})

    # Normalize repayment status column PAY_0 -> PAY_1 for clarity if present?
    # Keep original column names (e.g., PAY_0) untouched to avoid silent schema drift.
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="raise").astype(int)

    return df


def validate(df: pd.DataFrame) -> float:
    n_rows = len(df)
    if n_rows != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {n_rows}")

    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column '{TARGET_COL}'")

    default_rate = float(df[TARGET_COL].mean())
    if not (MIN_DEFAULT_RATE <= default_rate <= MAX_DEFAULT_RATE):
        raise ValueError(
            f"Default rate {default_rate:.4%} outside expected range "
            f"[{MIN_DEFAULT_RATE:.0%}, {MAX_DEFAULT_RATE:.0%}]"
        )
    return default_rate


def save_outputs(df: pd.DataFrame) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        df.to_sql("clients", conn, if_exists="replace", index=False)


def main() -> None:
    xls_path = download_and_extract()
    print(f"Using Excel file: {xls_path.name}")
    df = load_and_clean(xls_path)
    default_rate = validate(df)
    save_outputs(df)

    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print(f"Rows: {len(df)}")
    print(f"Default rate: {default_rate:.4%} ({df[TARGET_COL].sum()} / {len(df)})")
    print(f"Saved CSV: {CSV_PATH}")
    print(f"Loaded SQLite: {DB_PATH} (table: clients)")


if __name__ == "__main__":
    main()
