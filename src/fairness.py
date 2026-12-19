"""Post-hoc fairness audit on audit-only demographics (held-out test set)."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from train import FEATURES_CSV, MODEL_PATH, RANDOM_STATE, TARGET_COL, TEST_SIZE, select_model_features

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
DECISION_META_JSON = REPORTS_DIR / "decision_meta.json"
DECISION_SUMMARY_MD = REPORTS_DIR / "decision_summary.md"
FAIRNESS_CSV = REPORTS_DIR / "fairness.csv"

SEX_LABELS = {1: "Male", 2: "Female"}
EDUCATION_LABELS = {
    0: "Unknown (0)",
    1: "Graduate School",
    2: "University",
    3: "High School",
    4: "Others",
    5: "Unknown (5)",
    6: "Unknown (6)",
}
MARRIAGE_LABELS = {0: "Unknown (0)", 1: "Married", 2: "Single", 3: "Others"}


def age_band(age: int) -> str:
    if age < 30:
        return "20-29"
    if age < 40:
        return "30-39"
    if age < 50:
        return "40-49"
    if age < 60:
        return "50-59"
    return "60+"


def group_metrics(df: pd.DataFrame, group_col: str, threshold: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for group_val, g in df.groupby(group_col, observed=False):
        y_true = g["y_true"].to_numpy()
        y_prob = g["y_prob"].to_numpy()
        y_flag = (y_prob >= threshold).astype(int)

        auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else np.nan

        negatives = int(np.sum(y_true == 0))
        positives = int(np.sum(y_true == 1))
        fp = int(np.sum((y_flag == 1) & (y_true == 0)))
        fn = int(np.sum((y_flag == 0) & (y_true == 1)))

        fpr = float(fp / negatives) if negatives > 0 else np.nan
        fnr = float(fn / positives) if positives > 0 else np.nan
        flag_rate = float(y_flag.mean())

        rows.append(
            {
                "group_col": group_col,
                "group_value": str(group_val),
                "count": int(len(g)),
                "default_rate": float(y_true.mean()),
                "roc_auc": auc,
                "flag_rate": flag_rate,
                "not_flagged_rate": float(1.0 - flag_rate),
                "fpr": fpr,
                "fnr": fnr,
            }
        )
    return rows


def append_fairness_limitations(fairness_df: pd.DataFrame, threshold: float) -> None:
    if not DECISION_SUMMARY_MD.exists():
        return
    content = DECISION_SUMMARY_MD.read_text(encoding="utf-8")
    marker = "## Fairness Audit & Limitations"
    if marker in content:
        content = content.split(marker)[0].rstrip() + "\n"

    # Summarize largest flag-rate gap among groups with n >= 50
    reliable = fairness_df.loc[fairness_df["count"] >= 50]
    best_gap = ("", 0.0, "", "")
    for col, g in reliable.groupby("group_col"):
        hi = g.loc[g["flag_rate"].idxmax()]
        lo = g.loc[g["flag_rate"].idxmin()]
        gap = float(hi["flag_rate"] - lo["flag_rate"])
        if gap > best_gap[1]:
            best_gap = (col, gap, f"{hi['group_value']} ({hi['flag_rate']:.1%})", f"{lo['group_value']} ({lo['flag_rate']:.1%})")

    section = f"""
{marker}
- Post-hoc audit evaluated on the held-out test set (`6,000` clients) at the OOF-chosen threshold `{threshold:.2f}` using audit-only columns (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`). Models were **not** retrained with demographics.
- **Largest flag-rate gap (groups with n >= 50):** `{best_gap[0]}` — {best_gap[2]} vs {best_gap[3]} (**{best_gap[1]:.1%}** spread).
- Full per-group breakdown (ROC-AUC, flag/not-flagged rate, FPR, FNR) is saved in `reports/fairness.csv`. Flagged means selected for intervention, **not** declined or rejected.
- **Honest limitations:** Excluding demographic columns does **not** guarantee fairness, because non-demographic inputs (especially `LIMIT_BAL`, bill amounts, and repayment history) correlate with protected attributes and historical credit access. Several subgroups (`EDUCATION` unknown/others, `MARRIAGE` unknown/others, `AGE` 60+) have small test counts, making their ROC-AUC, FPR, and FNR estimates noisy. Finally, this is a 2005 Taiwan dataset — disparities and base rates will not generalize directly to UK or modern lending portfolios, and this model must not be used for real credit decisions without legal, regulatory, and fairness remediation.
"""
    DECISION_SUMMARY_MD.write_text(content + "\n" + section.lstrip("\n"), encoding="utf-8")


def main() -> None:
    if not DECISION_META_JSON.exists():
        raise FileNotFoundError(f"{DECISION_META_JSON} missing. Run src/decision.py first.")
    meta = json.loads(DECISION_META_JSON.read_text(encoding="utf-8"))
    threshold = float(meta["chosen_threshold"])

    df = pd.read_csv(FEATURES_CSV)
    features = select_model_features(df)

    _, X_test, _, y_test, _, demo_test = train_test_split(
        df[features],
        df[TARGET_COL].astype(int),
        df[["SEX", "EDUCATION", "MARRIAGE", "AGE"]],
        test_size=TEST_SIZE,
        stratify=df[TARGET_COL].astype(int),
        random_state=RANDOM_STATE,
    )

    model = joblib.load(MODEL_PATH)
    y_prob = model.predict_proba(X_test)[:, 1]

    audit_df = demo_test.copy()
    audit_df["sex"] = audit_df["SEX"].map(SEX_LABELS).fillna(audit_df["SEX"].astype(str))
    audit_df["education"] = audit_df["EDUCATION"].map(EDUCATION_LABELS).fillna(audit_df["EDUCATION"].astype(str))
    audit_df["marriage"] = audit_df["MARRIAGE"].map(MARRIAGE_LABELS).fillna(audit_df["MARRIAGE"].astype(str))
    audit_df["age_band"] = audit_df["AGE"].astype(int).map(age_band)
    audit_df["y_true"] = y_test.to_numpy()
    audit_df["y_prob"] = y_prob

    rows: list[dict[str, object]] = []
    for col in ("sex", "education", "marriage", "age_band"):
        rows.extend(group_metrics(audit_df, col, threshold))

    fairness_df = pd.DataFrame(rows)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fairness_df.to_csv(FAIRNESS_CSV, index=False)
    append_fairness_limitations(fairness_df, threshold)

    print(f"Fairness audit at threshold {threshold:.2f} (saved to {FAIRNESS_CSV}):")
    print(fairness_df.to_string(index=False))


if __name__ == "__main__":
    main()
