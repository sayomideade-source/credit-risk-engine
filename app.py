"""Streamlit dashboard for credit-risk-engine (Phase 4)."""

import json
import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
THRESHOLD_CSV = ROOT / "reports" / "threshold_analysis.csv"
CAPACITY_CSV = ROOT / "reports" / "capacity_analysis.csv"
DECISION_META_JSON = ROOT / "reports" / "decision_meta.json"
FAIRNESS_CSV = ROOT / "reports" / "fairness.csv"
THRESHOLD_PNG = ROOT / "reports" / "threshold_expected_loss.png"
CALIBRATION_PNG = ROOT / "reports" / "calibration_deciles.png"

PAY_STATUS_OPTIONS = {
    "No consumption / unused (-2)": -2,
    "Paid in full on time (-1)": -1,
    "Revolving / paid minimum (0)": 0,
    "1 month late (1)": 1,
    "2 months late (2)": 2,
    "3 months late (3)": 3,
    "4 months late (4)": 4,
    "5 months late (5)": 5,
    "6+ months late (6)": 6,
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_artifacts():
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    meta = json.loads(DECISION_META_JSON.read_text(encoding="utf-8"))
    threshold_df = pd.read_csv(THRESHOLD_CSV)
    capacity_df = pd.read_csv(CAPACITY_CSV)
    fairness_df = pd.read_csv(FAIRNESS_CSV)
    return metrics, meta, threshold_df, capacity_df, fairness_df


def build_feature_row(
    limit_bal: float,
    bills: list[float],
    payments: list[float],
    pay_statuses: list[int],
    feature_order: list[str],
) -> pd.DataFrame:
    """Compute the exact 22 SQL-equivalent features for one client."""
    bill1 = bills[0]
    pay1 = payments[0]
    mean_bill = sum(bills) / 6.0
    mean_pay = sum(payments) / 6.0
    util1 = bill1 / limit_bal if limit_bal != 0 else 0.0
    mean_util = (sum(bills) / (6.0 * limit_bal)) if limit_bal != 0 else 0.0
    bill_nonpositive = 1 if bill1 <= 0 else 0

    def safe_ratio(pay_amt: float, bill_amt: float) -> float:
        return pay_amt / bill_amt if bill_amt > 0 else 0.0

    pay_ratio1 = safe_ratio(pay1, bill1)
    mean_pay_ratio = sum(safe_ratio(p, b) for p, b in zip(payments, bills)) / 6.0

    clamped = [max(0, s) for s in pay_statuses]
    max_late = max([0, *pay_statuses])
    count_late_ge2 = sum(1 for s in pay_statuses if s >= 2)
    trend = pay_statuses[0] - pay_statuses[-1]
    bill_range = max(bills) - min(bills)
    bill_mac = sum(abs(bills[i] - bills[i + 1]) for i in range(5)) / 5.0

    values = {
        "LIMIT_BAL": float(limit_bal),
        "log10_limit_bal": math.log10(limit_bal) if limit_bal > 0 else 0.0,
        "BILL_AMT1": float(bill1),
        "PAY_AMT1": float(pay1),
        "mean_bill_6m": float(mean_bill),
        "mean_payment_6m": float(mean_pay),
        "credit_utilisation": float(util1),
        "mean_utilisation_6m": float(mean_util),
        "bill_nonpositive": int(bill_nonpositive),
        "payment_ratio": float(pay_ratio1),
        "mean_payment_ratio_6m": float(mean_pay_ratio),
        "pay_0_clamped": int(clamped[0]),
        "pay_2_clamped": int(clamped[1]),
        "pay_3_clamped": int(clamped[2]),
        "pay_4_clamped": int(clamped[3]),
        "pay_5_clamped": int(clamped[4]),
        "pay_6_clamped": int(clamped[5]),
        "max_months_late": int(max_late),
        "count_months_late_ge2": int(count_late_ge2),
        "late_status_trend": int(trend),
        "bill_range": float(bill_range),
        "bill_mean_abs_change": float(bill_mac),
    }
    return pd.DataFrame([[values[c] for c in feature_order]], columns=feature_order)


def risk_band(prob: float) -> str:
    if prob < 0.10:
        return "Low risk"
    if prob < 0.25:
        return "Moderate risk"
    if prob < 0.50:
        return "Elevated risk"
    return "High risk"


def render_score_view(model, metrics: dict, meta: dict, capacity_df: pd.DataFrame) -> None:
    st.header("Score a client")
    st.write(
        "Enter a client's credit limit, latest bill, latest payment, and 6-month repayment status "
        "to estimate next-month default probability. **Flagged means selected for proactive intervention** "
        "(such as a check-in or payment plan), not declined or rejected."
    )

    threshold_options = {
        f"Unconstrained OOF optimum ({meta['chosen_threshold']:.2f} — flags ~82% of clients)": float(
            meta["chosen_threshold"]
        ),
        "Naive baseline (0.50)": float(meta["naive_threshold"]),
    }
    for _, r in capacity_df.iterrows():
        cap = int(r["capacity_pct"])
        thr = float(r["oof_threshold"])
        threshold_options[f"Top {cap}% capacity ({thr:.4f})"] = thr

    selected_label = st.selectbox("Intervention threshold", list(threshold_options.keys()), index=0)
    active_threshold = threshold_options[selected_label]

    col1, col2, col3 = st.columns(3)
    with col1:
        limit_bal = st.number_input("Credit limit (NT$)", min_value=1000, max_value=1_000_000, value=100_000, step=10_000)
    with col2:
        bill1 = st.number_input("Latest bill amount (NT$)", min_value=-200_000, max_value=1_000_000, value=45_000, step=5_000)
    with col3:
        pay1 = st.number_input("Latest payment made (NT$)", min_value=0, max_value=1_000_000, value=2_000, step=1_000)

    st.subheader("Repayment history (last 6 months)")
    st.caption("Sep is the most recent month; Apr is 6 months ago.")
    labels = list(PAY_STATUS_OPTIONS.keys())
    month_names = ["Sep (latest)", "Aug", "Jul", "Jun", "May", "Apr (earliest)"]
    cols = st.columns(3)
    pay_statuses: list[int] = []
    for i, m in enumerate(month_names):
        with cols[i % 3]:
            choice = st.selectbox(m, labels, index=2, key=f"pay_{i}")
            pay_statuses.append(PAY_STATUS_OPTIONS[choice])

    with st.expander("Optional: override earlier 5 months of bills & payments"):
        st.caption("By default, earlier months are assumed equal to the latest bill/payment entered above.")
        bills = [float(bill1)]
        payments = [float(pay1)]
        b_cols = st.columns(5)
        p_cols = st.columns(5)
        earlier = ["Aug", "Jul", "Jun", "May", "Apr"]
        for i, m in enumerate(earlier):
            with b_cols[i]:
                bills.append(
                    float(st.number_input(f"{m} bill", value=float(bill1), step=1000.0, key=f"bill_{i}"))
                )
            with p_cols[i]:
                payments.append(
                    float(st.number_input(f"{m} pay", min_value=0.0, value=float(pay1), step=500.0, key=f"pamt_{i}"))
                )

    row_df = build_feature_row(limit_bal, bills, payments, pay_statuses, metrics["features"])
    prob = float(model.predict_proba(row_df)[0, 1])
    flagged = prob >= active_threshold

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated default probability", f"{prob:.1%}")
    m2.metric("Risk band", risk_band(prob))
    m3.metric(
        "Intervention decision",
        "Flagged for intervention" if flagged else "Not flagged",
        delta=f"Threshold: {active_threshold:.4f}",
        delta_color="off",
    )

    st.caption(
        "Note: Demographic columns (sex, education, marriage, age) are never used as model inputs. "
        "Estimates come from a 2005 Taiwan portfolio dataset and are for educational demonstration only."
    )


def render_threshold_view(meta: dict, threshold_df: pd.DataFrame, capacity_df: pd.DataFrame) -> None:
    st.header("Threshold explorer")
    st.write(
        "Move the slider to see how changing the probability cutoff affects how many clients are "
        "**flagged for intervention** (not declined), how many future defaults are caught, and the "
        "hypothetical expected loss on the **training out-of-fold (OOF) predictions**."
    )

    st.info(
        "**Hypothetical scenario assumptions (not real bank figures):** exposure = credit limit (`LIMIT_BAL`, NT$), "
        "loss if a client defaults = **60%** of limit, intervention cost = **2%** of limit per flagged client, "
        "and intervention prevents **50%** of would-be defaults among flagged clients. "
        f"The unconstrained OOF optimum (**{meta['chosen_threshold']:.2f}**) flags ~82% of clients because it "
        "assumes **unlimited intervention capacity**, which is unrealistic for most teams."
    )

    thr = st.slider(
        "Intervention probability threshold",
        min_value=float(threshold_df["threshold"].min()),
        max_value=float(threshold_df["threshold"].max()),
        value=float(meta["chosen_threshold"]),
        step=0.01,
    )
    row = threshold_df.loc[(threshold_df["threshold"] - thr).abs().idxmin()]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Flagged clients (OOF)", f"{int(row['flagged_count']):,}", f"{row['flagged_pct']:.1%} of portfolio")
    c2.metric("Defaults caught", f"{int(row['defaults_caught']):,}")
    c3.metric("Expected loss / client", f"NT$ {row['loss_with_intervention_per_client']:,.0f}")
    c4.metric("Total expected loss", f"NT$ {row['loss_with_intervention']:,.0f}")

    st.caption(
        f"At threshold {row['threshold']:.2f}: false positives = {int(row['false_positives']):,}; "
        f"hypothetical saving vs no intervention = NT$ {row['saving_vs_no_intervention_per_client']:,.0f}/client "
        f"(NT$ {row['saving_vs_no_intervention']:,.0f} total on 24,000 OOF training clients)."
    )

    if THRESHOLD_PNG.exists():
        st.image(str(THRESHOLD_PNG), caption="OOF hypothetical expected loss per client across thresholds (training set only).")

    st.subheader("Realistic capacity-constrained options (held-out test set)")
    st.write("Thresholds below were chosen from training OOF quantiles and evaluated once on the 6,000-client test set.")
    display_cap = capacity_df.copy()
    display_cap["capacity_pct"] = display_cap["capacity_pct"].map(lambda v: f"Top {int(v)}%")
    display_cap["test_flagged_pct"] = display_cap["test_flagged_pct"].map(lambda v: f"{v:.1%}")
    st.dataframe(display_cap, width="stretch", hide_index=True)


def render_model_card_view(metrics: dict, fairness_df: pd.DataFrame) -> None:
    st.header("Model card")
    st.write(
        "Comparison of the two candidate models evaluated on the held-out 6,000-client test set "
        "(stratified 80/20 split, `random_state=42`). Higher ROC-AUC, PR-AUC, precision, recall, "
        "and F1 are better; lower Brier score (probability error) is better."
    )

    rows = []
    for name, m in metrics["models"].items():
        rows.append(
            {
                "Model": name,
                "ROC-AUC": round(m["roc_auc"], 4),
                "PR-AUC": round(m["pr_auc"], 4),
                "Precision (at 0.50)": round(m["precision"], 4),
                "Recall (at 0.50)": round(m["recall"], 4),
                "F1 (at 0.50)": round(m["f1"], 4),
                "Brier score": round(m["brier_score"], 4),
                "Selected": "Yes" if name == metrics["winner"] else "No",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Probability calibration")
    st.write("Points closer to the dashed diagonal mean predicted probabilities match observed default rates more closely.")
    if CALIBRATION_PNG.exists():
        st.image(str(CALIBRATION_PNG), caption="Predicted vs actual default rate by probability decile (test set).")

    st.subheader("Fairness audit (post-hoc, audit-only demographics)")
    st.write(
        "Sex, education, marriage, and age were **excluded** from model training and used strictly "
        "to audit outcomes on the held-out test set at the Phase 3 threshold (`0.07`). "
        "Flagged means selected for intervention, **not** declined or rejected."
    )
    st.dataframe(fairness_df, width="stretch", hide_index=True)

    st.subheader("Limitations")
    st.markdown(
        "- **Historical geography:** trained on 2005 Taiwan credit-card data (UCI dataset 350, Yeh 2009, CC BY 4.0) — not UK data and not representative of current lending conditions.\n"
        "- **Not for real lending decisions:** portfolio/educational project only.\n"
        "- **Fairness caveat:** removing demographic columns does not eliminate disparate impact, because credit limits, bills, and repayment history can correlate with protected attributes. Small subgroups have noisy estimates.\n"
        "- **Hypothetical economics:** NT$ expected-loss figures depend on illustrative assumptions (`LGD=60%`, `cost=2%`, `prevention=50%`) and are not real bank savings."
    )


def main() -> None:
    st.set_page_config(page_title="Credit Risk Engine", layout="wide")
    st.title("Credit Risk Engine")
    st.caption("Portfolio project: next-month default prediction, expected-loss decisioning, and fairness audit.")

    model = load_model()
    metrics, meta, threshold_df, capacity_df, fairness_df = load_artifacts()

    view = st.sidebar.radio(
        "View",
        ["Score a client", "Threshold explorer", "Model card"],
    )

    if view == "Score a client":
        render_score_view(model, metrics, meta, capacity_df)
    elif view == "Threshold explorer":
        render_threshold_view(meta, threshold_df, capacity_df)
    else:
        render_model_card_view(metrics, fairness_df)


if __name__ == "__main__":
    main()
