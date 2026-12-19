"""Execute sql/features.sql against SQLite and export data/processed/features.csv."""

from pathlib import Path
import sqlite3

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "credit.db"
SQL_PATH = ROOT / "sql" / "features.sql"
OUT_PATH = ROOT / "data" / "processed" / "features.csv"


def main() -> None:
    if not DB_PATH.exists():
        raise FileNotFoundError(f"SQLite database not found: {DB_PATH}. Run src/load_data.py first.")
    sql = SQL_PATH.read_text(encoding="utf-8")

    with sqlite3.connect(DB_PATH) as conn:
        conn.executescript(sql)
        df = pd.read_sql_query("SELECT * FROM client_features", conn)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)

    print(f"Exported: {OUT_PATH}")
    print(f"Row count: {len(df)}")
    print("Null counts per column:")
    print(df.isna().sum().to_string())
    print("\nSample rows (5):")
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
