"""Synthetic safety/atomic-ledger tests. Zero model fits and no real data."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from experiment_control import PreflightError, grid_product, preflight, require_partition
from fit_ledger import FitLedger, fit_key


def write_synthetic_config_tree(root):
    """Model-count fixtures, NOT copies of source data or real-trained artifacts."""
    config = root / "configs"
    config.mkdir()
    groups = [
        [("logistic_regression", 9), ("gaussian_nb", 3), ("knn", 6), ("dummy_classifier", 1)],
        [("decision_tree", 16), ("random_forest", 8), ("adaboost", 4), ("gradient_boosting", 8)],
        [("ordinary_least_squares", 1), ("ridge", 5), ("lasso", 5), ("dummy_regressor", 1)],
        [("mlp_regressor", 72)],
    ]
    for batch_index, group in enumerate(groups, 1):
        models = {}
        for name, n in group:
            k = 1 if name.startswith("dummy_") else 6
            m = {"grid": {"axis": list(range(n))}, "configurations": n, "cv_fits": n*k*10}
            if name == "mlp_regressor":
                m["grid"] = {"architecture": [1,2,3], "activation": [1,2,3,4]}
                m["optimizer_grids"] = {"AdamW": {"grid": {"n": list(range(4))}},
                                        "LBFGS": {"grid": {"n": [1,2]}}}
            models[name] = m
        (config / f"search_spaces_batch{batch_index}.json").write_text(json.dumps({"models": models}))
    (config / "fit_budget.json").write_text(json.dumps({"forecast": {
        "conditional_total_with_g111": 8398, "hard_fit_cap": 9000,
        "unique_model_fits_executed": 0}}))
    (config / "g114_technical_readiness_proposal.json").write_text(json.dumps({
        "status": "student-approved synthetic fixture", "student_approved": {
            "adapter": "custom_sklearn_BaseEstimator_RegressorMixin",
            "cpu_only": True, "cpu_threads": 4, "strict_determinism": True,
            "max_workers": 2, "first_pilot": "synthetic_unit_tests_no_real_fit",
            "failure_policy": "stop_and_review", "seed": 42,
            "dtype": "float64", "silu_init": "xavier_uniform_gain_1",
            "test_access_authorized": False, "full_grid_execution_authorized": False}}))
    (config / "robustness.json").write_text(json.dumps({
        "models": list(range(8)), "scenarios": {
            "levels": {"noise": list(range(7)), "missing": list(range(7)),
                       "outlier": list(range(6))}}}))
    (config / "g113_experiment_controls_proposal.json").write_text(json.dumps({
        "student_approved": {"leakage": {
            "qsar_classification_leakage_companion": False}}}))
    return root


def test_valid_synthetic_config(tmp_path):
    root = write_synthetic_config_tree(tmp_path)
    assert preflight(root)["grid_cv_fits"] == 8240
    assert preflight(root)["projected_fits"] == 8398


def test_unapproved_test_gate_refused(tmp_path):
    root = write_synthetic_config_tree(tmp_path)
    path = root / "configs/g114_technical_readiness_proposal.json"
    config = json.loads(path.read_text())
    config["student_approved"]["test_access_authorized"] = True
    path.write_text(json.dumps(config))
    with pytest.raises(PreflightError, match="Test access"):
        preflight(root)


def test_tampered_grid_refused(tmp_path):
    root = write_synthetic_config_tree(tmp_path)
    path = root / "configs/search_spaces_batch2.json"
    config = json.loads(path.read_text())
    config["models"]["decision_tree"]["grid"]["axis"].pop()
    path.write_text(json.dumps(config))
    with pytest.raises(PreflightError, match="Grid count mismatch"):
        preflight(root)


def test_grid_cartesian_and_empty_axis():
    assert grid_product({"a": [1, 2], "b": [0, 1, 2]}) == 6
    assert grid_product({}) == 1
    with pytest.raises(PreflightError):
        grid_product({"a": []})


def test_test_partition_locked():
    with pytest.raises(PreflightError):
        require_partition("test")
    with pytest.raises(PreflightError):
        fit_key(dataset="synthetic", model="synthetic", scaler="identity",
                candidate={}, fold=0, partition="test")


def test_fit_key_order_independent():
    a = fit_key(dataset="synthetic", model="m", scaler="z", candidate={"a": 1, "b": 2}, fold=0)
    b = fit_key(dataset="synthetic", model="m", scaler="z", candidate={"b": 2, "a": 1}, fold=0)
    assert a == b
    assert a != fit_key(dataset="synthetic", model="m", scaler="z", candidate={"a": 1, "b": 2}, fold=1)


def test_atomic_reservation_and_cap(tmp_path):
    ledger = FitLedger(tmp_path / "ledger.json", cap=2)
    k1 = fit_key(dataset="synthetic", model="m", scaler="z", candidate={}, fold=0)
    k2 = fit_key(dataset="synthetic", model="m", scaler="z", candidate={}, fold=1)
    k3 = fit_key(dataset="synthetic", model="m", scaler="z", candidate={}, fold=2)
    assert ledger.reserve(k1) == 1
    ledger.finish(k1, success=True)
    assert ledger.reserve(k2) == 2
    ledger.finish(k2, success=True)
    with pytest.raises(PreflightError, match="cap"):
        ledger.reserve(k3)
    assert ledger.summary() == {"cap": 2, "attempts": 2, "completed": 2, "failed": 0, "active": 0}
    assert json.loads((tmp_path / "ledger.json").read_text())["attempts"][0]["key"] == k1


def test_stop_on_failure_and_no_repeat(tmp_path):
    ledger = FitLedger(tmp_path / "ledger.json", cap=3)
    k1 = fit_key(dataset="synthetic", model="m", scaler="z", candidate={}, fold=0)
    k2 = fit_key(dataset="synthetic", model="m", scaler="z", candidate={}, fold=1)
    ledger.reserve(k1)
    with pytest.raises(PreflightError, match="Duplicate"):
        ledger.reserve(k1)
    ledger.finish(k1, success=False, error="synthetic exception")
    with pytest.raises(PreflightError, match="stop and review"):
        ledger.reserve(k2)
    assert ledger.summary()["failed"] == 1


def test_two_workers_cannot_reserve_same_key(tmp_path):
    ledger = FitLedger(tmp_path / "ledger.json", cap=4)
    k = fit_key(dataset="synthetic", model="m", scaler="z", candidate={"lr": 0.01}, fold=0)

    def attempt(_):
        try:
            return ledger.reserve(k)
        except PreflightError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, range(2)))
    assert sorted(x for x in results if x is not None) == [1]
    assert ledger.summary()["attempts"] == 1
