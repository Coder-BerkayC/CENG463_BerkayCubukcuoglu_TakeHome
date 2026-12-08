"""Synthetic controller integration; no real datasets are read."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cv_engine import evaluate_fold
from experiment_control import PreflightError
from fit_ledger import FitLedger
from grid_controller import (audit_existing, build_index, candidate_id, GridPaused,
                             rank_key, run_studies)
from model_factory import candidate_plan, specs

SPECS = specs(ROOT)
PLAN = candidate_plan(ROOT)


def fixture():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(40, 4))
    y = 2 * x[:, 0] - x[:, 1] + rng.normal(0, .1, len(x))
    pools = {"ccpp": (x, y, np.arange(len(x)))}
    provenance = {"ccpp": {"fixture": "synthetic-controller-v1"}}
    candidates = [c for c in PLAN if c["model"] == "ridge"
                  and c["scaler"] == "standardization"][:2]
    return candidates, pools, provenance


def prepare(tmp_path):
    plan, pools, provenance = fixture()
    index = build_index(plan, SPECS, pools, provenance)
    ledger = FitLedger(tmp_path / "ledger.json")
    return plan, pools, provenance, index, ledger


def seed_fit(tmp_path, plan, pools, provenance, ledger):
    return evaluate_fold(plan[0], SPECS, *pools["ccpp"], 0, ledger,
                         tmp_path / "folds", provenance=provenance["ccpp"])


def test_pilot_identity_and_reconciliation(tmp_path):
    plan, pools, provenance, index, ledger = prepare(tmp_path)
    result = seed_fit(tmp_path, plan, pools, provenance, ledger)
    key = index[candidate_id(plan[0]), 0]
    assert result["key"] == key
    assert audit_existing(tmp_path, index, required_keys=[key]) == {key}


@pytest.mark.parametrize("damage", ["missing", "tampered", "missing_required"])
def test_audit_fails_closed(tmp_path, damage):
    plan, pools, provenance, index, ledger = prepare(tmp_path)
    result = seed_fit(tmp_path, plan, pools, provenance, ledger)
    key = result["key"]
    path = tmp_path / "folds" / (key + ".json")
    required = [key]
    if damage == "missing":
        path.unlink()
    elif damage == "tampered":
        value = json.loads(path.read_text())
        value["metrics"]["rmse"] += 1
        path.write_text(json.dumps(value))
    else:
        required = [index[candidate_id(plan[1]), 0]]
    with pytest.raises(PreflightError):
        audit_existing(tmp_path, index, required_keys=required)
    assert ledger.summary()["attempts"] == 1


def test_optuna_two_processes_and_resume(tmp_path):
    plan, pools, provenance, index, ledger = prepare(tmp_path)
    pilot = seed_fit(tmp_path, plan, pools, provenance, ledger)["key"]
    completed = audit_existing(tmp_path, index, required_keys=[pilot])
    kwargs = dict(workers=2, pilot_seconds={}, emit=lambda _: None)
    paused = False
    def stop_after_batch(line):
        nonlocal paused
        if line.startswith("GRID_PROGRESS "):
            paused = True
    with pytest.raises(GridPaused):
        run_studies(plan, SPECS, pools, provenance, tmp_path, index, completed,
                    workers=2, pilot_seconds={}, emit=stop_after_batch,
                    should_stop=lambda: paused)
    completed = audit_existing(tmp_path, index, required_keys=[pilot])
    assert len(completed) == 3
    first = run_studies(plan, SPECS, pools, provenance, tmp_path, index, completed, **kwargs)
    assert first["candidate_count"] == 2
    assert first["completed_cv_fits"] == 20
    assert ledger.summary()["completed"] == 20
    assert ledger.summary()["attempts"] == 20
    completed = audit_existing(tmp_path, index, required_keys=[pilot])
    second = run_studies(plan, SPECS, pools, provenance, tmp_path, index, completed, **kwargs)
    assert first == second
    assert ledger.summary()["attempts"] == 20


def test_cooperative_pause_and_ranking(tmp_path):
    plan, pools, provenance, index, ledger = prepare(tmp_path)
    with pytest.raises(GridPaused):
        run_studies(plan, SPECS, pools, provenance, tmp_path, index, set(),
                    workers=2, pilot_seconds={}, should_stop=lambda: True, emit=lambda _: None)
    assert ledger.summary()["attempts"] == 0
    assert rank_key({"objective": "accuracy", "mean": .9, "sd": .2, "candidate_id": "a"}) < rank_key(
        {"objective": "accuracy", "mean": .8, "sd": .1, "candidate_id": "b"})
    assert rank_key({"objective": "rmse", "mean": 1., "sd": .1, "candidate_id": "a"}) < rank_key(
        {"objective": "rmse", "mean": 1., "sd": .2, "candidate_id": "b"})
