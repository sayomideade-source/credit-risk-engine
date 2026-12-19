"""Expected-loss threshold optimization (OOF on training set only) and charts."""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from train import FEATURES_CSV, MODEL_PATH, RANDOM_STATE, TARGET_COL, TEST_SIZE, select_model_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"
CALIBRATION_PATH = REPORTS_DIR / "calibration.csv"
THRESHOLD_CSV = REPORTS_DIR / "threshold_analysis.csv"
CAPACITY_CSV = REPORTS_DIR / "capacity_analysis.csv"
DECISION_SUMMARY_MD = REPORTS_DIR / "decision_summary.md"
DECISION_META_JSON = REPORTS_DIR / "decision_meta.json"
THRESHOLD_PNG = REPORTS_DIR / "threshold_expected_loss.png"
CALIBRATION_PNG = REPORTS_DIR / "calibration_deciles.png"

# Stated hypothetical scenario assumptions (Taiwan 2005 currency units, NT$)
BASE_LGD = 0.60
INTERVENTION_COST_RATE = 0.02
BASE_PREVENTION_RATE = 0.50
THRESHOLD_MIN = 0.05
THRESHOLD_MAX = 0.80
THRESHOLD_STEP = 0.01
NAIVE_THRESHOLD = 0.50
CAPACITIES = [0.05, 0.10, 0.20, 0.30]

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
    """Compute portfolio and per-client hypothetical loss metrics for one threshold."""
    n = len(y_true)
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
    saving_vs_no_int = loss_no_intervention - loss_with_intervention

    return {
        "threshold": float(threshold),
        "flagged_count": flagged_count,
        "flagged_pct": float(flagged_count / n) if n else 0.0,
        "defaults_caught": defaults_caught,
        "false_positives": false_positives,
        "loss_without_intervention": loss_no_intervention,
        "loss_with_intervention": loss_with_intervention,
        "loss_with_intervention_per_client": loss_with_intervention / n if n else 0.0,
        "saving_vs_no_intervention": saving_vs_no_int,
        "saving_vs_no_intervention_per_client": saving_vs_no_int / n if n else 0.0,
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


def evaluate_capacities(
    oof_probs: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    exposure_test: np.ndarray,
    test_naive_loss: float,
) -> pd.DataFrame:
    """Choose top-k% capacity thresholds on OOF train probs; evaluate once on test."""
    n_test = len(y_test)
    rows: list[dict[str, float | int]] = []
    for cap in CAPACITIES:
        oof_thr = float(np.quantile(oof_probs, 1.0 - cap))
        res = evaluate_threshold(y_test, test_probs, exposure_test, oof_thr)
        y_flag = (test_probs >= oof_thr).astype(int)
        saving_vs_naive = test_naive_loss - float(res["loss_with_intervention"])
        rows.append(
            {
                "capacity_pct": int(round(cap * 100)),
                "oof_threshold": round(oof_thr, 4),
                "test_flagged_count": int(res["flagged_count"]),
                "test_flagged_pct": float(res["flagged_pct"]),
                "precision": float(precision_score(y_test, y_flag, zero_division=0)),
                "recall": float(recall_score(y_test, y_flag, zero_division=0)),
                "loss_with_intervention": float(res["loss_with_intervention"]),
                "loss_per_client": float(res["loss_with_intervention_per_client"]),
                "saving_vs_naive_05_total": saving_vs_naive,
                "saving_vs_naive_05_per_client": saving_vs_naive / n_test if n_test else 0.0,
            }
        )
    return pd.DataFrame(rows)


def plot_threshold_curve(curve_df: pd.DataFrame, chosen_threshold: float) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    loss_per_client = curve_df["loss_with_intervention_per_client"]
    baseline_per_client = curve_df["loss_without_intervention"].iloc[0] / (
        curve_df["flagged_count"].iloc[0] / curve_df["flagged_pct"].iloc[0]
    )

    ax.plot(curve_df["threshold"], loss_per_client, color="#1f4e79", linewidth=2.2, label="OOF Loss w/ Intervention")
    ax.axhline(baseline_per_client, color="#7f7f7f", linestyle="--", linewidth=1.4, label="No Intervention Baseline")

    chosen_row = curve_df.loc[curve_df["threshold"] == chosen_threshold].iloc[0]
    naive_row = curve_df.loc[curve_df["threshold"] == NAIVE_THRESHOLD].iloc[0]

    ax.scatter(
        [chosen_threshold],
        [chosen_row["loss_with_intervention_per_client"]],
        color="#2ca02c",
        s=75,
        zorder=5,
        label=f"OOF Chosen ({chosen_threshold:.2f}, unconstrained)",
    )
    ax.axvline(chosen_threshold, color="#2ca02c", linestyle=":", linewidth=1.2, alpha=0.8)

    ax.scatter(
        [NAIVE_THRESHOLD],
        [naive_row["loss_with_intervention_per_client"]],
        color="#d62728",
        s=75,
        zorder=5,
        label=f"Naive ({NAIVE_THRESHOLD:.2f})",
    )
    ax.axvline(NAIVE_THRESHOLD, color="#d62728", linestyle=":", linewidth=1.2, alpha=0.8)

    ax.set_title("OOF Expected Loss per Client vs Intervention Threshold (Train Only)")
    ax.set_xlabel("Probability Threshold (flagged = selected for intervention)")
    ax.set_ylabel("Hypothetical Expected Loss per Client (NT$)")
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
    capacity_df: pd.DataFrame,
) -> None:
    n_test = 6000
    oof_saving_vs_naive = float(oof_naive["loss_with_intervention"]) - float(oof_chosen["loss_with_intervention"])
    test_saving_vs_naive = float(test_naive["loss_with_intervention"]) - float(test_chosen["loss_with_intervention"])
    test_saving_vs_naive_pc = test_saving_vs_naive / n_test

    sens_lines = "\n".join(
        f"| {r['scenario']} | {r['lgd']:.0%} | {r['prevention_rate']:.0%} | "
        f"`{r['oof_threshold']:.2f}` | {r['oof_flagged']:,} | "
        f"{r['oof_saving_vs_no_int_per_client']:,.0f} | {r['oof_saving_vs_no_int']:,.0f} |"
        for r in sensitivity_rows
    )

    cap_lines = "\n".join(
        f"| Top {int(r['capacity_pct'])}% | `{r['oof_threshold']:.4f}` | "
        f"{int(r['test_flagged_count']):,} ({r['test_flagged_pct']:.1%}) | "
        f"{r['precision']:.3f} | {r['recall']:.3f} | "
        f"{r['loss_per_client']:,.0f} | {r['loss_with_intervention']:,.0f} | "
        f"{r['saving_vs_naive_05_per_client']:+,.0f} ({r['saving_vs_naive_05_total']:+,.0f}) |"
        for _, r in capacity_df.iterrows()
    )

    md = f"""# Expected-Loss Decision Summary (Phase 3.5)

## Methodology (No Test-Set Leakage)
- Threshold selection uses **5-fold out-of-fold (OOF) predictions strictly on the training set** (`24,000` clients, `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `clone(winning_pipeline)`).
- Selected thresholds are evaluated **once** on the held-out test set (`6,000` clients) against the naive `0.50` threshold.
- **Terminology:** "flagged" means **selected for proactive intervention** (e.g., outreach, payment-plan offer, or limit review) — **not** declined or rejected. "Not flagged" means no intervention triggered.

## Stated Hypothetical Assumptions (Not Real Bank Figures)
All NT$ figures below are illustrative scenario outputs derived from these assumptions on the 2005 Taiwan dataset, **not real bank savings**:
- **Exposure at default (EAD):** client credit limit (`LIMIT_BAL`, NT$).
- **Loss-given-default (LGD):** `{BASE_LGD:.0%}` (base assumption).
- **Intervention cost:** `{INTERVENTION_COST_RATE:.0%}` of `LIMIT_BAL` per flagged client.
- **Prevention rate:** intervention prevents `{BASE_PREVENTION_RATE:.0%}` of would-be defaults among flagged clients.

## Unconstrained Optimum (Assumes Unlimited Intervention Capacity)
Because the hypothetical intervention cost (`2%`) is small relative to preventable loss per default (`60% × 50% = 30%`), the unconstrained optimum falls at `{chosen_threshold:.2f}` (break-even `0.02 / 0.30 = 0.0667`), flagging **`{test_chosen['flagged_pct']:.1%}`** of test clients. **This assumes unlimited intervention capacity and is operationally unrealistic for a real collections team.**

| Split | Threshold | Flagged (share) | Defaults Caught | False Positives | Loss / Client (NT$) | Total Loss (NT$) | Saving vs No Int. / Client (NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OOF (train) | `{chosen_threshold:.2f}` (unconstrained) | {oof_chosen['flagged_count']:,} ({oof_chosen['flagged_pct']:.1%}) | {oof_chosen['defaults_caught']:,} | {oof_chosen['false_positives']:,} | {oof_chosen['loss_with_intervention_per_client']:,.0f} | {oof_chosen['loss_with_intervention']:,.0f} | {oof_chosen['saving_vs_no_intervention_per_client']:,.0f} |
| OOF (train) | `0.50` (naive) | {oof_naive['flagged_count']:,} ({oof_naive['flagged_pct']:.1%}) | {oof_naive['defaults_caught']:,} | {oof_naive['false_positives']:,} | {oof_naive['loss_with_intervention_per_client']:,.0f} | {oof_naive['loss_with_intervention']:,.0f} | {oof_naive['saving_vs_no_intervention_per_client']:,.0f} |
| Test (held-out) | `{chosen_threshold:.2f}` (unconstrained) | {test_chosen['flagged_count']:,} ({test_chosen['flagged_pct']:.1%}) | {test_chosen['defaults_caught']:,} | {test_chosen['false_positives']:,} | {test_chosen['loss_with_intervention_per_client']:,.0f} | {test_chosen['loss_with_intervention']:,.0f} | {test_chosen['saving_vs_no_intervention_per_client']:,.0f} |
| Test (held-out) | `0.50` (naive) | {test_naive['flagged_count']:,} ({test_naive['flagged_pct']:.1%}) | {test_naive['defaults_caught']:,} | {test_naive['false_positives']:,} | {test_naive['loss_with_intervention_per_client']:,.0f} | {test_naive['loss_with_intervention']:,.0f} | {test_naive['saving_vs_no_intervention_per_client']:,.0f} |

- **OOF hypothetical saving vs naive `0.50`:** `NT$ {oof_saving_vs_naive / 24000:,.0f}` per client (`NT$ {oof_saving_vs_naive:,.0f}` total on 24,000 train clients).
- **Held-out test hypothetical saving vs naive `0.50`:** `NT$ {test_saving_vs_naive_pc:,.0f}` per client (`NT$ {test_saving_vs_naive:,.0f}` total on 6,000 test clients).

## Capacity-Constrained View (Held-Out Test Set, Thresholds from OOF)
Each threshold is the corresponding upper quantile of training OOF predicted probabilities, evaluated once on the held-out test set under the same hypothetical assumptions (`LGD=60%`, `cost=2%`, `prevention=50%`).

| Capacity | OOF Threshold | Test Flagged | Precision | Recall | Loss / Client (NT$) | Total Loss (NT$) | vs Naive `0.50` / Client (Total NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{cap_lines}

## OOF Sensitivity Analysis (Unconstrained)

| Scenario | LGD | Prevention Rate | OOF Optimum | OOF Flagged | Saving vs No Int. / Client (NT$) | Saving vs No Int. Total (NT$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{sens_lines}

## Charts
- `reports/threshold_expected_loss.png` — OOF threshold vs hypothetical expected loss per client.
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

    # Evaluate OOF-chosen thresholds ONCE on the held-out test set
    test_probs = fitted_model.predict_proba(X_test)[:, 1]
    y_test_arr = y_test.to_numpy()
    test_chosen = evaluate_threshold(y_test_arr, test_probs, exp_test, chosen_threshold)
    test_naive = evaluate_threshold(y_test_arr, test_probs, exp_test, NAIVE_THRESHOLD)

    capacity_df = evaluate_capacities(
        oof_probs=oof_probs,
        y_test=y_test_arr,
        test_probs=test_probs,
        exposure_test=exp_test,
        test_naive_loss=float(test_naive["loss_with_intervention"]),
    )
    capacity_df.to_csv(CAPACITY_CSV, index=False)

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
                "oof_saving_vs_no_int_per_client": float(row["saving_vs_no_intervention_per_client"]),
            }
        )

    write_summary_md(
        chosen_threshold=chosen_threshold,
        oof_chosen=oof_chosen,
        oof_naive=oof_naive,
        test_chosen=test_chosen,
        test_naive=test_naive,
        sensitivity_rows=sensitivity_rows,
        capacity_df=capacity_df,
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
            "note": "Hypothetical NT$ scenario on 2005 Taiwan data — not real bank savings.",
        },
        "oof_chosen": oof_chosen,
        "oof_naive": oof_naive,
        "test_chosen": test_chosen,
        "test_naive": test_naive,
        "capacity_analysis": capacity_df.to_dict(orient="records"),
        "sensitivity": sensitivity_rows,
    }
    DECISION_META_JSON.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    test_saving_vs_naive = float(test_naive["loss_with_intervention"]) - float(test_chosen["loss_with_intervention"])
    print(f"OOF-chosen threshold (unconstrained, train 5-fold CV): {chosen_threshold:.2f}")
    print(
        f"Test hypothetical saving vs naive 0.50: NT$ {test_saving_vs_naive / len(y_test_arr):,.0f}/client "
        f"(NT$ {test_saving_vs_naive:,.0f} total)"
    )
    print("\nCapacity-constrained view (held-out test set):")
    print(capacity_df.to_string(index=False))


if __name__ == "__main__":
    main()
