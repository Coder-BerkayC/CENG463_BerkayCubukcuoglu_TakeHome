"""Synthetic-only integration tests; all real-data paths are excluded."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cv_engine import evaluate_fold, folds
from experiment_control import PreflightError
from fit_ledger import FitLedger
from model_factory import candidate_plan, make_pipeline, make_scaler, specs, REGRESSION, SCALERS

PLAN = candidate_plan(ROOT)
SPECS = specs(ROOT)
PILOT = [next(c for c in PLAN if c["model"] == name) for name in SPECS]
PILOT.append(next(c for c in PLAN if c["model"] == "mlp_regressor"
                  and c["params"]["optimizer"] == "LBFGS"))


def data(classification):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 4))
    y = np.where(x[:, 0] > np.median(x[:, 0]), "RB", "NRB") if classification else (
        2 * x[:, 0] - x[:, 1] + rng.normal(0, .1, len(x)))
    return x, y, np.arange(len(x))


def test_all_frozen_candidates_construct_and_clone():
    assert len(PLAN) == 824
    assert sum(c["dataset"] == "qsar" for c in PLAN) == 325
    assert sum(c["dataset"] == "ccpp" for c in PLAN) == 499
    assert sum(c["model"] == "mlp_regressor" for c in PLAN) == 432
    for candidate in PLAN:
        clone(make_pipeline(candidate, SPECS))


@pytest.mark.parametrize("name", SCALERS)
def test_scaler_training_only_and_constant_feature(name):
    train = np.array([[1., 5.], [3., 5.], [5., 5.]])
    validation = np.array([[1000., 5.]])
    scaler = make_scaler(name).fit(train)
    before = scaler.transform(train)
    assert np.isfinite(scaler.transform(validation)).all()
    assert np.array_equal(before, scaler.transform(train))
    if name == "standardization":
        np.testing.assert_allclose(scaler.mean_, [3., 5.])
    if name == "mean_normalization":
        np.testing.assert_allclose(scaler.mean_, [3., 5.])
        np.testing.assert_allclose(scaler.scale_, [4., 1.])
        np.testing.assert_allclose(before[:, 0], [-.5, 0, .5])


@pytest.mark.parametrize("candidate", PILOT, ids=[c["model"] + str(c["params"].get("optimizer", "")) for c in PILOT])
def test_each_family_one_synthetic_fold(candidate, tmp_path):
    x, y, ids = data(candidate["model"] not in REGRESSION)
    ledger = FitLedger(tmp_path / "ledger.json")
    ledger.assert_resume_ready()
    kwargs = dict(provenance={"fixture": "synthetic-v1"})
    result = evaluate_fold(candidate, SPECS, x, y, ids, 0, ledger, tmp_path / "cv", **kwargs)
    assert ledger.summary()["completed"] == 1
    assert len(result["predictions"]) == 4
    assert result["fit_seconds"] >= 0
    assert set(result["identity"]["train_ids"]).isdisjoint(result["identity"]["cv_ids"])
    objective = "accuracy" if candidate["model"] not in REGRESSION else "rmse"
    assert np.isfinite(result["metrics"][objective])
    # A completed fold is recovered from its checkpoint, not refitted.
    replay = evaluate_fold(candidate, SPECS, x, y, ids, 0, ledger, tmp_path / "cv", **kwargs)
    assert replay == result
    assert ledger.summary()["attempts"] == 1


def test_folds_cover_train_pool_once():
    for classification in (True, False):
        x, y, ids = data(classification)
        splits = folds(x, y, classification)
        assert sorted(np.concatenate([v for _, v in splits]).tolist()) == ids.tolist()
        assert all(set(t).isdisjoint(v) for t, v in splits)


def test_checkpoint_damage_and_test_partition_blocked(tmp_path):
    candidate = next(c for c in PLAN if c["model"] == "ridge")
    x, y, ids = data(False)
    ledger = FitLedger(tmp_path / "ledger.json")
    kwargs = dict(provenance={"fixture": "synthetic"})
    with pytest.raises(PreflightError, match="Training-only"):
        evaluate_fold(candidate, SPECS, x, y, ids, 0, ledger, tmp_path / "cv", partition="test", **kwargs)
    assert ledger.summary()["attempts"] == 0
    result = evaluate_fold(candidate, SPECS, x, y, ids, 0, ledger, tmp_path / "cv", **kwargs)
    path = tmp_path / "cv" / (result["key"] + ".json")
    damaged = json.loads(path.read_text())
    damaged["metrics"]["rmse"] += 1
    path.write_text(json.dumps(damaged))
    with pytest.raises(PreflightError, match="checksum"):
        evaluate_fold(candidate, SPECS, x, y, ids, 0, ledger, tmp_path / "cv", **kwargs)
    assert ledger.summary()["attempts"] == 1
