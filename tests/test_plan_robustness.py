"""Pure fixture tests for scenario enumeration, no real model fitting."""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plan_robustness import enumerate_scenarios, verify_catalog


def test_full_factorial_manifest():
    cfg = json.loads((ROOT / "configs/robustness.json").read_text())
    rows = list(enumerate_scenarios(cfg))
    assert len(rows) == 294
    assert Counter(r["interaction_order"] for r in rows) == {0: 1, 1: 17, 2: 96, 3: 180}
    assert rows[0]["group"] == "clean"
    assert rows[-1]["group"] == "noise+missing+outlier"
    assert rows[-1]["noise_sigma"] == 1
    assert rows[-1]["missing_pct"] == 50
    assert rows[-1]["outlier_sigma"] == 10
    assert verify_catalog(cfg, ROOT / "configs/robustness_scenario_manifest.csv")


def test_one_model_per_scenario_key():
    cfg = json.loads((ROOT / "configs/robustness.json").read_text())
    ids = [x["scenario_id"] for x in enumerate_scenarios(cfg)]
    assert len(ids) == len(set(ids))
    keys = [(m, sid) for m in cfg["models"] for sid in ids]
    assert len(keys) == 2352
    assert len(set(keys)) == len(keys)
