"""Fail closed, configuration only preflight for CENG463 midterm.

This module reads approved JSON configuration files, not dataset rows or models.
"""
from __future__ import annotations

import json
from math import prod
from pathlib import Path


class PreflightError(RuntimeError):
    """An approved configuration or safety invariant was not satisfied."""


def read_json(root: Path, relative: str) -> dict:
    path = (Path(root) / relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise PreflightError("Configuration path escapes project root")
    if not path.is_file():
        raise PreflightError(f"Required configuration unavailable: {relative}")
    return json.loads(path.read_text(encoding="utf-8"))


def demand(condition: bool, message: str) -> None:
    if not condition:
        raise PreflightError(message)


def require_partition(partition: str) -> None:
    """This stage cannot read or fit on test data, even when asked explicitly."""
    if partition not in {"train", "validation"}:
        raise PreflightError("Test access is locked until separate written authorization")


def grid_product(grid: dict) -> int:
    demand(isinstance(grid, dict), "Grid must be an object")
    for values in grid.values():
        demand(isinstance(values, list) and bool(values), "Grid axis must be a nonempty list")
    return prod(map(len, grid.values()))


def preflight(root: Path) -> dict:
    root = Path(root)
    budget = read_json(root, "configs/fit_budget.json")
    cfg = read_json(root, "configs/g114_technical_readiness_proposal.json")
    approved = cfg.get("student_approved", {})
    demand(cfg.get("status", "").startswith("student-approved"), "G1.14 has not been approved")
    demand(approved.get("adapter") == "custom_sklearn_BaseEstimator_RegressorMixin", "Wrapper approval mismatch")
    demand(approved.get("cpu_only") is True and approved.get("cpu_threads") == 4, "CPU policy mismatch")
    demand(approved.get("strict_determinism") is True and approved.get("max_workers") == 2, "Determinism/worker mismatch")
    demand(approved.get("first_pilot") == "synthetic_unit_tests_no_real_fit", "Real data pilot not authorized")
    demand(approved.get("failure_policy") == "stop_and_review", "Unexpected failure handling mismatch")
    demand(approved.get("seed") == 42 and approved.get("dtype") == "float64", "Seed/MLP dtype mismatch")
    demand(approved.get("silu_init") == "xavier_uniform_gain_1", "SiLU initialization mismatch")
    demand(approved.get("test_access_authorized") is False, "Test access must remain locked")
    demand(approved.get("full_grid_execution_authorized") is False, "Full grid execution not authorized")

    model_expected = {"logistic_regression": 9, "gaussian_nb": 3, "knn": 6,
                      "dummy_classifier": 1, "decision_tree": 16, "random_forest": 8,
                      "adaboost": 4, "gradient_boosting": 8, "ordinary_least_squares": 1,
                      "ridge": 5, "lasso": 5, "dummy_regressor": 1, "mlp_regressor": 72}
    seen = {}
    for number in range(1, 5):
        batch = read_json(root, f"configs/search_spaces_batch{number}.json")
        for name, m in batch["models"].items():
            demand(name in model_expected and name not in seen, f"Unexpected or duplicate model: {name}")
            if name == "mlp_regressor":
                common = grid_product(m["grid"])
                count = common * sum(grid_product(v["grid"]) for v in m["optimizer_grids"].values())
            else:
                count = grid_product(m["grid"])
            demand(count == m["configurations"] == model_expected[name], f"Grid count mismatch: {name}")
            scalers = 1 if name.startswith("dummy_") else 6
            demand(m["cv_fits"] == count * scalers * 10, f"CV fit count mismatch: {name}")
            seen[name] = m["cv_fits"]
    demand(set(seen) == set(model_expected), "Not all required model families present")
    demand(sum(seen.values()) == 8240, "Search grid fit total mismatch")
    demand(sum(seen[m] for m in model_expected if m in {
        "logistic_regression", "gaussian_nb", "knn", "dummy_classifier", "decision_tree",
        "random_forest", "adaboost", "gradient_boosting"}) == 3250,
        "Classification count mismatch")
    forecast = budget["forecast"]
    demand(forecast["conditional_total_with_g111"] == 8398, "Budget forecast mismatch")
    demand(forecast["hard_fit_cap"] == 9000, "Fit cap mismatch")
    demand(forecast["unique_model_fits_executed"] == 0, "Real model runs are not expected in this stage")
    robust = read_json(root, "configs/robustness.json")
    levels = robust["scenarios"]["levels"]
    demand(prod(len(v) for v in levels.values()) == 294, "Robustness factorial mismatch")
    demand(len(robust["models"]) == 8, "Robustness model family mismatch")
    g13 = read_json(root, "configs/g113_experiment_controls_proposal.json")["student_approved"]
    demand(g13["leakage"]["qsar_classification_leakage_companion"] is False, "Unapproved QSAR leakage companion")
    require_partition("train")
    require_partition("validation")
    return {"status": "PASS", "checked_model_families": len(seen),
            "grid_cv_fits": sum(seen.values()), "projected_fits": 8398,
            "fit_cap": 9000, "executed_real_fits": 0,
            "robustness_scenarios": 294, "test_access": "LOCKED"}
