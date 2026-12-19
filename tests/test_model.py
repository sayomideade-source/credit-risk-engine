"""Phase 2 model pipeline, exclusion, and metrics checks."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURES_CSV = ROOT / "data" / "processed" / "features.csv"
METRICS_PATH = ROOT / "reports" / "metrics.json"
CALIBRATION_PATH = ROOT / "reports" / "calibration.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
MODEL_CARD_PATH = ROOT / "reports" / "model_card.md"

FORBIDDEN_EXACT = {"ID", "SEX", "EDUCATION", "MARRIAGE", "AGE", "default_next_month"}
FORBIDDEN_SUBSTRINGS = ("age", "sex", "education", "marriage")


def test_metrics_file_exists_with_both_models() -> None:
    assert METRICS_PATH.exists(), "reports/metrics.json missing"
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert "models" in data
    assert "logistic_regression" in data["models"]
    assert "hist_gradient_boosting" in data["models"]
    for model_name in ("logistic_regression", "hist_gradient_boosting"):
        m = data["models"][model_name]
        for key in ("roc_auc", "pr_auc", "precision", "recall", "f1", "brier_score"):
            assert key in m and isinstance(m[key], float)


def test_demographics_excluded_from_model_inputs() -> None:
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    features = data["features"]
    assert len(features) > 0
    for col in features:
        assert col not in FORBIDDEN_EXACT, f"Forbidden column '{col}' in features"
        lower = col.lower()
        for bad in FORBIDDEN_SUBSTRINGS:
            assert bad not in lower, f"Forbidden substring '{bad}' in feature '{col}'"

    model = joblib.load(MODEL_PATH)
    if hasattr(model, "feature_names_in_"):
        fitted_features = list(model.feature_names_in_)
        assert fitted_features == features
        for col in fitted_features:
            assert col not in FORBIDDEN_EXACT


def test_pipeline_predicts_valid_probabilities() -> None:
    assert MODEL_PATH.exists(), "models/model.joblib missing"
    data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    features = data["features"]
    df = pd.read_csv(FEATURES_CSV).head(100)
    model = joblib.load(MODEL_PATH)
    probs = model.predict_proba(df[features])[:, 1]
    assert probs.shape == (len(df),)
    assert np.isfinite(probs).all()
    assert (probs >= 0.0).all() and (probs <= 1.0).all()


def test_calibration_and_model_card_exist() -> None:
    assert CALIBRATION_PATH.exists(), "reports/calibration.csv missing"
    assert MODEL_CARD_PATH.exists(), "reports/model_card.md missing"
    cal = pd.read_csv(CALIBRATION_PATH)
    assert set(cal["model"].unique()) == {"logistic_regression", "hist_gradient_boosting"}
    assert int(cal.isna().sum().sum()) == 0
