"""Train baseline and gradient boosting credit-risk models with calibration."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
FEATURES_CSV = ROOT / "data" / "processed" / "features.csv"
REPORTS_DIR = ROOT / "reports"
MODELS_DIR = ROOT / "models"
METRICS_PATH = REPORTS_DIR / "metrics.json"
CALIBRATION_PATH = REPORTS_DIR / "calibration.csv"
MODEL_PATH = MODELS_DIR / "model.joblib"
MODEL_CARD_PATH = REPORTS_DIR / "model_card.md"

TARGET_COL = "default_next_month"
AUDIT_DEMOGRAPHICS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]
EXCLUDED_COLS = ["ID", *AUDIT_DEMOGRAPHICS, TARGET_COL]
FORBIDDEN_SUBSTRINGS = ("age", "sex", "education", "marriage")
RANDOM_STATE = 42
TEST_SIZE = 0.2


def select_model_features(df: pd.DataFrame) -> list[str]:
    """Return non-demographic feature column names with strict exclusion assertions."""
    feature_cols = [c for c in df.columns if c not in EXCLUDED_COLS]

    for col in EXCLUDED_COLS:
        assert col not in feature_cols, f"Excluded column '{col}' leaked into features!"

    for col in feature_cols:
        lower = col.lower()
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad not in lower, (
                f"Feature '{col}' contains forbidden demographic substring '{bad}'!"
            )

    return feature_cols


def build_pipelines() -> dict[str, Pipeline]:
    """Construct sklearn Pipelines with scaling fit strictly inside each pipeline."""
    return {
        "logistic_regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        min_samples_leaf=50,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(y_true: pd.Series, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }


def compute_calibration_deciles(
    model_name: str, y_true: pd.Series, y_prob: np.ndarray
) -> pd.DataFrame:
    cal_df = pd.DataFrame({"y_true": y_true.to_numpy(), "y_prob": y_prob})
    cal_df["decile"] = pd.qcut(cal_df["y_prob"], q=10, labels=False, duplicates="drop") + 1
    grouped = (
        cal_df.groupby("decile", as_index=False)
        .agg(
            count=("y_true", "size"),
            mean_predicted_prob=("y_prob", "mean"),
            actual_default_rate=("y_true", "mean"),
        )
    )
    grouped.insert(0, "model", model_name)
    grouped["abs_error"] = (grouped["mean_predicted_prob"] - grouped["actual_default_rate"]).abs()
    return grouped


def write_model_card(
    winner_name: str,
    features: list[str],
    n_train: int,
    n_test: int,
    metrics: dict[str, dict[str, float]],
    calibration_df: pd.DataFrame,
) -> None:
    winner_metrics = metrics[winner_name]
    rows = "\n".join(
        f"| `{name}` | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['precision']:.4f} | "
        f"{m['recall']:.4f} | {m['f1']:.4f} | {m['brier_score']:.4f} |"
        for name, m in metrics.items()
    )
    worst_decile = calibration_df.loc[
        calibration_df["model"] == winner_name, "abs_error"
    ].max()
    feature_list = "\n".join(f"- `{f}`" for f in features)

    card = f"""# Model Card — credit-risk-engine (Phase 2)

## Selected Model
- **Winner (by PR-AUC):** `{winner_name}`
- **Artifact:** `models/model.joblib`
- **PR-AUC:** {winner_metrics['pr_auc']:.4f}
- **ROC-AUC:** {winner_metrics['roc_auc']:.4f}
- **Brier Score:** {winner_metrics['brier_score']:.4f}
- **Worst decile calibration error:** {worst_decile:.4f}

## Split & Reproducibility
- Stratified 80/20 train/test split (`random_state={RANDOM_STATE}`)
- Train rows: {n_train}
- Test rows: {n_test}
- Target: `{TARGET_COL}` (binary)
- Scaling (`StandardScaler`) fit strictly inside each sklearn `Pipeline` on training data only.

## Features Used ({len(features)})
{feature_list}

## Excluded Audit-Only / Identifier Columns
- `ID`
- `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` (asserted excluded before training; also verified no feature name contains `age`, `sex`, `education`, or `marriage`).

## Held-Out Test Metrics (threshold = 0.50)

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Brier Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{rows}

## Limitations
- Trained on **2005 Taiwan credit-card data** (UCI dataset 350, Yeh 2009, CC BY 4.0).
- **Not UK data** and not calibrated to current macroeconomic, regulatory, or portfolio conditions.
- **Portfolio/educational use only — NOT for real lending or credit-underwriting decisions.**
- Threshold `0.50` is reported strictly for baseline comparison; expected-loss threshold optimization belongs to a later phase.
"""
    MODEL_CARD_PATH.write_text(card, encoding="utf-8")


def main() -> None:
    if not FEATURES_CSV.exists():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURES_CSV}. Run src/build_features.py first."
        )

    df = pd.read_csv(FEATURES_CSV)
    features = select_model_features(df)

    X = df[features]
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    pipelines = build_pipelines()
    metrics: dict[str, dict[str, float]] = {}
    calibration_frames: list[pd.DataFrame] = []
    fitted_models: dict[str, Pipeline] = {}

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        metrics[name] = evaluate_model(y_test, y_prob)
        calibration_frames.append(compute_calibration_deciles(name, y_test, y_prob))
        fitted_models[name] = pipe

    winner_name = max(metrics, key=lambda k: metrics[k]["pr_auc"])
    calibration_df = pd.concat(calibration_frames, ignore_index=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "split": {
            "strategy": "stratified_80_20",
            "random_state": RANDOM_STATE,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
        },
        "threshold": 0.5,
        "features": features,
        "excluded_columns": EXCLUDED_COLS,
        "winner": winner_name,
        "selection_metric": "pr_auc",
        "models": metrics,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    calibration_df.to_csv(CALIBRATION_PATH, index=False)
    joblib.dump(fitted_models[winner_name], MODEL_PATH)
    write_model_card(
        winner_name=winner_name,
        features=features,
        n_train=len(X_train),
        n_test=len(X_test),
        metrics=metrics,
        calibration_df=calibration_df,
    )

    print(f"Features ({len(features)}): {features}")
    print(f"Train/Test split: {len(X_train)} / {len(X_test)} (stratified, random_state={RANDOM_STATE})\n")

    header = f"{'Model':<24} {'ROC-AUC':>8} {'PR-AUC':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'Brier':>8}"
    print(header)
    print("-" * len(header))
    for name, m in metrics.items():
        print(
            f"{name:<24} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f} {m['brier_score']:>8.4f}"
        )

    print(f"\nWinner (by PR-AUC): {winner_name}")
    print("\nWorst decile calibration abs_error:")
    for name in metrics:
        sub = calibration_df.loc[calibration_df["model"] == name]
        worst_row = sub.loc[sub["abs_error"].idxmax()]
        print(
            f"  {name}: decile {int(worst_row['decile'])} "
            f"(pred={worst_row['mean_predicted_prob']:.4f}, "
            f"actual={worst_row['actual_default_rate']:.4f}, "
            f"abs_err={worst_row['abs_error']:.4f})"
        )

    print(f"\nSaved metrics: {METRICS_PATH}")
    print(f"Saved calibration: {CALIBRATION_PATH}")
    print(f"Saved winning model: {MODEL_PATH}")
    print(f"Saved model card: {MODEL_CARD_PATH}")


if __name__ == "__main__":
    main()
