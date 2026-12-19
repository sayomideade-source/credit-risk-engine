"""Phase 3 expected-loss threshold and leakage-prevention checks."""

import ast
import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import decision  # noqa: E402
THRESHOLD_CSV = ROOT / "reports" / "threshold_analysis.csv"
DECISION_META_JSON = ROOT / "reports" / "decision_meta.json"
FAIRNESS_CSV = ROOT / "reports" / "fairness.csv"
THRESHOLD_PNG = ROOT / "reports" / "threshold_expected_loss.png"
CALIBRATION_PNG = ROOT / "reports" / "calibration_deciles.png"


def test_threshold_grid_complete() -> None:
    df = pd.read_csv(THRESHOLD_CSV)
    expected = np.round(np.arange(0.05, 0.805, 0.01), 2)
    assert len(df) == len(expected)
    assert np.allclose(df["threshold"].to_numpy(), expected)
    assert int(df.isna().sum().sum()) == 0


def test_chosen_threshold_within_grid_and_beats_naive_on_oof() -> None:
    meta = json.loads(DECISION_META_JSON.read_text(encoding="utf-8"))
    chosen = float(meta["chosen_threshold"])
    assert 0.05 <= chosen <= 0.80

    curve = pd.read_csv(THRESHOLD_CSV)
    chosen_loss = float(curve.loc[curve["threshold"] == chosen, "loss_with_intervention"].iloc[0])
    naive_loss = float(curve.loc[curve["threshold"] == 0.50, "loss_with_intervention"].iloc[0])
    assert chosen_loss <= naive_loss


def test_threshold_selection_uses_training_oof_only() -> None:
    sig = inspect.signature(decision.select_optimal_threshold_oof)
    param_names = list(sig.parameters.keys())
    for name in param_names:
        assert "test" not in name.lower(), f"Test parameter '{name}' found in threshold selector!"

    source = inspect.getsource(decision.main)
    tree = ast.parse(source)
    calls: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.setdefault(node.func.id, []).append(ast.unparse(node))

    assert "cross_val_predict" in calls, "Expected cross_val_predict call in decision.main"
    for cv_call in calls["cross_val_predict"]:
        assert "X_train" in cv_call and "y_train" in cv_call
        assert "X_test" not in cv_call and "y_test" not in cv_call

    assert "select_optimal_threshold_oof" in calls
    for select_call in calls["select_optimal_threshold_oof"]:
        assert "y_train" in select_call and "oof_probs" in select_call
        assert "test" not in select_call.lower()


def test_artifacts_created() -> None:
    assert FAIRNESS_CSV.exists()
    assert THRESHOLD_PNG.exists()
    assert CALIBRATION_PNG.exists()
