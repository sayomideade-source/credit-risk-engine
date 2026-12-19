"""Expected-loss threshold optimization (OOF on training set only) and charts."""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from train import FEATURES_CSV, MODEL_PATH, RANDOM_STATE, TARGET_COL, TEST_SIZE, select_model_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
CALIBRATION_PATH = REPORTS_DIR / "calibration.csv"
THRESHOLD_CSV = REPORTS_DIR / "threshold_analysis.csv"
DECISION_SUMMARY_MD = REPORTS_DIR / "decision_summary.md"
DECISION_META_JSON = REPORTS_DIR / "decision_meta.json"
THRESHOLD_PNG = REPORTS_DIR / "threshold_expected_loss.png"
CALIBRATION_PNG = REPORTS_DIR / "calibration_deciles.png"

# Stated business assumptions (Taiwan 2005 currency units, i.e., NT$)
BASE_LGD = 0.60
INTERVENTION_COST_RATE = 0.02
BASE_PREVENTION_RATE = 0.50
THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.80
THRESHOLD_STEP = 0.01
NAIVE_THRESHOLD = 0.50

SENSITIVITY_LGD = [0.40, 0.80]
SENSITIVITY_PREV = [0.25, 0.75]


def threshold_grid() -> np.ndarray:
    """Return thresholds from 0.05 to 0.80 inclusive, step 0.01."""
    return np.round(np.arange(THRESHOLD_MIN, THRESHOLD_MAX + THRESHOLD_STEP / 2, THRESHOLD_STEP), 2)


def evaluate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    exposure: np.ndarray,
    threshold: float,
    lgd: float = BASE_LGD,
    cost_rate: float = INTERVENTION_COST_RATE,
    prevention_rate: float = BASE_PREVENTION_RATE,
) -> dict[str, float | int]:
    """Compute portfolio loss metrics for one decision threshold."""
    flagged = y_prob >= threshold
    y_bool = y_true == 1

    defaults_caught = int(np.sum(flagged & y_bool))
    false_positives = int(np.sum(flagged & ~y_bool))
    flagged_count = int(np.sum(flagged))

    loss_no_intervention = float(np.sum(y_true * lgd * exposure))
    intervention_cost = float(np.sum(flagged * cost_rate * exposure))
    residual_default_loss = float(
        np.sum(y_true * (1.0 - flagged.astype(float) * prevention_rate) * lgd * exposure)
    )
    loss_with_intervention = intervention_cost + residual_default_loss

    return {
        "threshold": float(threshold),
        "flagged_count": flagged_count,
        "defaults_caught": defaults_caught,
        "false_positives": false_positives,
        "loss_without_intervention": loss_no_intervention,
        "loss_with_intervention": loss_with_intervention,
        "saving_vs_no_intervention": loss_no_intervention - loss_with_intervention,
    }


def select_optimal_threshold_oof(
    y_train_oof: np.ndarray,
    oof_probs: np.ndarray,
    exposure_train: np.ndarray,
    lgd: float = BASE_LGD,
    cost_rate: float = INTERVENTION_COST_RATE,
    prevention_rate: float = BASE_PREVENTION_RATE,
) -> tuple[float, pd.DataFrame]:
    """Choose threshold minimizing expected loss strictly on training OOF predictions."""
    rows = [
        evaluate_threshold(
            y_true=y_train_oof,
            y_prob=oof_probs,
            exposure=exposure_train,
            threshold=float(t),
            lgd=lgd,
            cost_rate=cost_rate,
            prevention_rate=prevention_rate,
        )
        for t in threshold_grid()
    ]
    curve_df = pd.DataFrame(rows)
    best_idx = curve_df["loss_with_intervention"].idxmin()
    chosen_threshold = float(curve_df.loc[best_idx, "threshold"])
    return chosen_threshold, curve_df


def plot_threshold_curve(curve_df: pd.DataFrame, chosen_threshold: float) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    loss_m = curve_df["loss_with_intervention"] / 1e6
    baseline_m = curve_df["loss_without_intervention"].iloc[0] / 1e6

    ax.plot(curve_df["threshold"], loss_m, color="#1f4e79", linewidth=2.2, label="OOF Loss w/ Intervention")
    ax.axhline(baseline_m, color="#7f7f7f", linestyle="--", linewidth=1.4, label="No Intervention Baseline")

    chosen_row = curve_df.loc[curve_df["threshold"] == chosen_threshold].iloc[0]
    naive_row = curve_df.loc[curve_df["threshold"] == NAIVE_THRESHOLD].iloc[0]

    ax.scatter(
        [chosen_threshold],
        [chosen_row["loss_with_intervention"] / 1e6],
        color="#2ca02c",
        s=75,
        zorder=5,
        label=f"OOF Chosen ({chosen_threshold:.2f})",
    )
    ax.axvline(chosen_threshold, color="#2ca02c", linestyle=":", linewidth=1.2, alpha=0.8)

    ax.scatter(
        [NAIVE_THRESHOLD],
        [naive_row["loss_with_intervention"] / 1e6],
        color="#d62728",
        s=75,
        zorder=5,
        label=f"Naive ({NAIVE_THRESHOLD:.2f})",
    )
    ax.axvline(NAIVE_THRESHOLD, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.8)

    ax.set_title("OOF Expected Loss vs Intervention Threshold (Training Set Only)")
    ax.set_xlabel("Probability Threshold")
    ax.set_ylabel("Total Expected Loss (millions, NT$)")
    ax.legend(frameon=True, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(THRESHOLD_PNG, dpi=150)
    plt.close(fig)


def plot_calibration_deciles() -> None:
    cal_df = pd.read_csv(CALIBRATION_PATH)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot([0, 1], [0, 1], color="#7f7f7f", linestyle="--", linewidth=1.3, label="Perfect Calibration")

    styles = {
        "logistic_regression": ("#ff7f0e", "s", "Logistic Regression"),
        "hist_gradient_boosting": ("#1f4e79", "o", "HistGradientBoosting"),
    }
    for model_name, (color, marker, label) in styles.items():
        sub = cal_df.loc[cal_df["model"] == model_name].sort_values("decile")
        ax.plot(
            sub["mean_predicted_prob"],
            sub["actual_default_rate"],
            color=color,
            marker=marker,
            linewidth=2.0,
            markersize=6,
            label=label,
        )

    ax.set_title("Calibration by Probability Decile (Held-Out Test Set)")
    ax.set_xlabel("Mean Predicted Default Probability")
    ax.set_ylabel("Actual Default Rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=True, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CALIBRATION_PNG, dpi=150)
    plt.close(fig)


def write_summary_md(
    chosen_threshold: float,
    oof_chosen: dict[str, float | int],
    oof_naive: dict[str, float | int],
    test_chosen: dict[str, float | int],
    test_naive: dict[str, float | int],
    sensitivity_rows: list[dict[str, float | int]],
) -> None:
    oof_saving_vs_naive = float(oof_naive["loss_with_intervention"]) - float(oof_chosen["loss_with_intervention"])
    test_saving_vs_naive = float(test_naive["loss_with_intervention"]) - float(test_chosen["loss_with_intervention"])
    test_pct_vs_no_int = (
        float(test_chosen["saving_vs_no_intervention"]) / float(test_chosen["loss_without_intervention"]) * 100
    )

    sens_lines = "\n".join(
        f"| {r['scenario']} | {r['lgd']:.0%} | {r['prevention_rate']:.0%} | "
        f"`{r['oof_threshold']:.2f}` | {r['oof_flagged']:,} | "
        f"{r['oof_saving_vs_no_int']:,.0f} |"
        for r in sensitivity_rows
    )

    md = f"""# Expected-Loss Decision Summary (Phase 3)

## Methodology (No Test-Set Leakage)
- Threshold selection uses **5-fold out-of-fold (OOF) predictions strictly on the training set** (`24,000` clients, `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `clone(winning_pipeline)`).
- The OOF-chosen threshold (`{chosen_threshold:.2f}`) is then evaluated **once** on the held-out test set (`6,000` clients) against the naive `0.50` threshold.

## Stated Assumptions (Portfolio Scenario — Not Calibrated to Real Lending)
- **Exposure at default (EAD):** client credit limit (`LIMIT_BAL`, NT$).
- **Loss-given-default (LGD):** `{BASE_LGD:.0%}` (base assumption).
- **Intervention cost:** `{INTERVENTION_COST_RATE:.0%}` of `LIMIT_BAL` per flagged client.
- **Intervention effectiveness (prevention rate):** prevents `{BASE_PREVENTION_RATE:.0%}` of would-be defaults among flagged clients.

## Base-Case Results

| Split | Threshold | Flagged | Defaults Caught | False Positives | Loss w/o Int. (NT$) | Loss w/ Int. (NT$) | Saving vs No Int. (NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OOF (train) | `{chosen_threshold:.2f}` (chosen) | {oof_chosen['flagged_count']:,} | {oof_chosen['defaults_caught']:,} | {oof_chosen['false_positives']:,} | {oof_chosen['loss_without_intervention']:,.0f} | {oof_chosen['loss_with_intervention']:,.0f} | {oof_chosen['saving_vs_no_intervention']:,.0f} |
| OOF (train) | `0.50` (naive) | {oof_naive['flagged_count']:,} | {oof_naive['defaults_caught']:,} | {oof_naive['false_positives']:,} | {oof_naive['loss_without_intervention']:,.0f} | {oof_naive['loss_with_intervention']:,.0f} | {oof_naive['saving_vs_no_intervention']:,.0f} |
| Test (held-out) | `{chosen_threshold:.2f}` (chosen) | {test_chosen['flagged_count']:,} | {test_chosen['defaults_caught']:,} | {test_chosen['false_positives']:,} | {test_chosen['loss_without_intervention']:,.0f} | {test_chosen['loss_with_intervention']:,.0f} | {test_chosen['saving_vs_no_intervention']:,.0f} ({test_pct_vs_no_int:.1f}%) |
| Test (held-out) | `0.50` (naive) | {test_naive['flagged_count']:,} | {test_naive['defaults_caught']:,} | {test_naive['false_positives']:,} | {test_naive['loss_without_intervention']:,.0f} | {test_naive['loss_with_intervention']:,.0f} | {test_naive['saving_vs_no_intervention']:,.0f} |

- **OOF saving vs naive `0.50`:** `NT$ {oof_saving_vs_naive:,.0f}`
- **Held-out test saving vs naive `0.50`:** `NT$ {test_saving_vs_naive:,.0f}`

## OOF Sensitivity Analysis

| Scenario | LGD | Prevention Rate | OOF Optimum Threshold | OOF Flagged | OOF Saving vs No Int. (NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
{sens_lines}

## Charts
- `reports/threshold_expected_loss.png` — OOF threshold vs expected loss curve.
- `reports/calibration_deciles.png` — decile calibration curve for both Phase 2 models.
"""
    DECISION_SUMMARY_MD.write_text(md, encoding="utf-8")


def main() -> None:
    df = pd.read_csv(FEATURES_CSV)
    features = select_model_features(df)

    X = df[features]
    y = df[TARGET_COL].astype(int)
    exposure = df["LIMIT_BAL"].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test, exp_train, exp_test = train_test_split(
        X,
        y,
        exposure,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    fitted_model = joblib.load(MODEL_PATH)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = cross_val_predict(
        clone(fitted_model),
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    y_train_arr = y_train.to_numpy()
    chosen_threshold, curve_df = select_optimal_threshold_oof(
        y_train_oof=y_train_arr,
        oof_probs=oof_probs,
        exposure_train=exp_train,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    curve_df.to_csv(THRESHOLD_CSV, index=False)

    oof_chosen = evaluate_threshold(y_train_arr, oof_probs, exp_train, chosen_threshold)
    oof_naive = evaluate_threshold(y_train_arr, oof_probs, exp_train, NAIVE_THRESHOLD)

    # Evaluate OOF-chosen threshold ONCE on the held-out test set
    test_probs = fitted_model.predict_proba(X_test)[:, 1]
    y_test_arr = y_test.to_numpy()
    test_chosen = evaluate_threshold(y_test_arr, test_probs, exp_test, chosen_threshold)
    test_naive = evaluate_threshold(y_test_arr, test_probs, exp_test, NAIVE_THRESHOLD)

    sensitivity_specs = [
        ("Base", BASE_LGD, BASE_PREVENTION_RATE),
        ("Low LGD", SENSITIVITY_LGD[0], BASE_PREVENTION_RATE),
        ("High LGD", SENSITIVITY_LGD[1], BASE_PREVENTION_RATE),
        ("Low prevention", BASE_LGD, SENSITIVITY_PREV[0]),
        ("High prevention", BASE_LGD, SENSITIVITY_PREV[1]),
    ]
    sensitivity_rows = []
    for scenario, lgd, prev in sensitivity_specs:
        opt_t, opt_df = select_optimal_threshold_oof(
            y_train_oof=y_train_arr,
            oof_probs=oof_probs,
            exposure_train=exp_train,
            lgd=lgd,
            prevention_rate=prev,
        )
        row = opt_df.loc[opt_df["threshold"] == opt_t].iloc[0]
        sensitivity_rows.append(
            {
                "scenario": scenario,
                "lgd": lgd,
                "prevention_rate": prev,
                "oof_threshold": opt_t,
                "oof_flagged": int(row["flagged_count"]),
                "oof_saving_vs_no_int": float(row["saving_vs_no_intervention"]),
            }
        )

    write_summary_md(
        chosen_threshold=chosen_threshold,
        oof_chosen=oof_chosen,
        oof_naive=oof_naive,
        test_chosen=test_chosen,
        test_naive=test_naive,
        sensitivity_rows=sensitivity_rows,
    )
    plot_threshold_curve(curve_df, chosen_threshold)
    plot_calibration_deciles()

    meta = {
        "chosen_threshold": chosen_threshold,
        "naive_threshold": NAIVE_THRESHOLD,
        "assumptions": {
            "exposure": "LIMIT_BAL",
            "lgd": BASE_LGD,
            "intervention_cost_rate": INTERVENTION_COST_RATE,
            "prevention_rate": BASE_PREVENTION_RATE,
        },
        "oof_chosen": oof_chosen,
        "oof_naive": oof_naive,
        "test_chosen": test_chosen,
        "test_naive": test_naive,
        "sensitivity": sensitivity_rows,
    }
    DECISION_META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    test_saving_vs_naive = float(test_naive["loss_with_intervention"]) - float(test_chosen["loss_with_intervention"])
    print(f"OOF-chosen threshold (train 5-fold CV): {chosen_threshold:.2f}")
    print(f"OOF loss at chosen: {oof_chosen['loss_with_intervention']:,.0f} vs naive 0.50: {oof_naive['loss_with_intervention']:,.0f}")
    print(f"Test loss at chosen: {test_chosen['loss_with_intervention']:,.0f} vs naive 0.50: {test_naive['loss_with_intervention']:,.0f}")
    print(f"Test saving vs naive 0.50: NT$ {test_saving_vs_naive:,.0f}")
    print("Sensitivity (OOF optimum):")
    for r in sensitivity_rows:
        print(f"  {r['scenario']:<16} LGD={r['lgd']:.0%} prev={r['prevention_rate']:.0%} -> threshold={r['oof_threshold']:.2f}")


if __name__ == "__main__":
    main()
