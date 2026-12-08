"""Synthetic checks for the exact approved 45 recipes and shared ledger."""
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.base import clone
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cv_engine import evaluate_fold, digest
from fit_ledger import FitLedger
from grid_controller import audit_existing, build_index, run_studies
from model_factory import candidate_plan, specs
from refinement_factory import (ClassCorrelationFilter, SafeYeoJohnson,
                                refinement_plan, make_refinement_pipeline)
from refinement_engine import evaluate_refinement_fold

SPECS = specs(ROOT)


def sample():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(60, 41))
    x[:, 1] = x[:, 0]
    x[:, 2] = 2.0
    y = np.where(x[:, 0] > np.median(x[:, 0]), "RB", "NRB")
    return x, y, np.arange(len(y))


def test_refinement_exact_plan_and_baseline_disjoint():
    plan = refinement_plan(ROOT)
    assert len(plan) == 45
    assert len({digest(c) for c in plan}) == 45
    assert not {digest(c) for c in plan} & {digest(c) for c in candidate_plan(ROOT)}


def test_every_recipe_constructs_and_fits_synthetic():
    x, y, _ = sample()
    with threadpool_limits(limits=4):
        for c in refinement_plan(ROOT):
            pipe = clone(make_refinement_pipeline(c, SPECS))
            pipe.fit(x[:50], y[:50])
            assert np.isfinite(pipe.predict_proba(x[50:])).all(), c
            if c.get("preprocessing", {}).get("kind") == "polynomial":
                assert pipe.named_steps["poly"].n_output_features_ == 902


def test_training_only_transforms_and_constant_columns():
    x, y, _ = sample()
    tr, va = x[:50], x[50:].copy()
    va[:, 2] = 10000
    power = SafeYeoJohnson().fit(tr)
    assert not power.keep_[2]
    assert np.all(power.transform(va)[:, 2] == 0)
    assert np.isfinite(power.transform(va)).all()
    filt = ClassCorrelationFilter(.85).fit(tr, y[:50])
    assert 0 in filt.keep_ and 1 not in filt.keep_
    before = filt.keep_.copy()
    filt.transform(va)
    np.testing.assert_array_equal(before, filt.keep_)


def test_refinement_identity_replay(tmp_path):
    x, y, ids = sample()
    c = next(c for c in refinement_plan(ROOT) if c.get("preprocessing", {}).get("kind") == "yeo_johnson")
    pools = {"qsar": (x, y, ids)}
    prov = {"qsar": {"fixture": "refine"}}
    index = build_index([c], SPECS, pools, prov)
    ledger = FitLedger(tmp_path / "ledger.json")
    result = evaluate_refinement_fold(c, SPECS, x, y, ids, 0, ledger, tmp_path / "folds",
                                     provenance=prov["qsar"])
    assert result["key"] == index[digest(c), 0]
    assert evaluate_refinement_fold(c, SPECS, x, y, ids, 0, ledger, tmp_path / "folds",
                                    provenance=prov["qsar"]) == result
    assert ledger.summary()["attempts"] == 1


def test_parallel_refinement_preserves_baseline_namespace(tmp_path):
    x, y, ids = sample()
    pools = {"qsar": (x, y, ids)}
    base_prov = {"qsar": {"fixture": "base"}}
    new_prov = {"qsar": {"fixture": "refine"}}
    old = next(c for c in candidate_plan(ROOT) if c["model"] == "knn")
    new = next(c for c in refinement_plan(ROOT) if c["model"] == "knn")
    old_index = build_index([old], SPECS, pools, base_prov)
    new_index = build_index([new], SPECS, pools, new_prov)
    ledger = FitLedger(tmp_path / "ledger.json")
    base_key = evaluate_fold(old, SPECS, x, y, ids, 0, ledger, tmp_path / "folds",
                             provenance=base_prov["qsar"])["key"]
    sentinel = tmp_path / "grid_summary.json"
    sentinel.write_text('{"baseline":true}')
    result = run_studies([new], SPECS, pools, new_prov, tmp_path, new_index, set(),
                         workers=2, pilot_seconds={}, emit=lambda _: None,
                         evaluator=evaluate_refinement_fold, output_dir=tmp_path/"refinement")
    assert result["completed_cv_fits"] == 10
    assert json.loads(sentinel.read_text()) == {"baseline": True}
    assert len(audit_existing(tmp_path, {**old_index, **new_index}, [base_key])) == 11
    assert ledger.summary()["attempts"] == 11
    assert (tmp_path/"refinement/grid_summary.json").is_file()
