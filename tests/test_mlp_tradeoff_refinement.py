"""Synthetic scope and scoring checks; no validation or test rows."""
import json
from pathlib import Path
import sys

import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_mlp_tradeoff_refinement import entries_from,tradeoff,PLAN
from mlp_sensitivity_engine import load_sensitivity_plan
from mlp_tradeoff_engine import model_path
from mlp_sensitivity_engine import model_path as historical_path


def test_tradeoff_exact_scope():
    cfg=json.loads(PLAN.read_text())
    _,old=load_sensitivity_plan(ROOT)
    entries=entries_from(cfg,old)
    assert list(entries)==[f"TRADE_{i:02d}" for i in range(1,8)]
    assert [v["refit"]["sensitivity"]["value"] for v in entries.values()]==[
        .00005,.000075,.000125,.00015,.125,.15,.175]
    for stages in entries.values():
        for stage,c in stages.items():
            assert c["epoch_stage"]==stage
            assert c["params"]["hidden_architectures"]==[96,48]
            assert c["params"]["lr"]==.003 and c["params"]["batch_size"]==64
            assert c["params"]["weight_decay"]==0
            q=c["sensitivity"]
            assert q["fraction"]==1 and q["outer_seed"]==q["inner_seed"]==42
            assert (q["l2_lambda"]==0)!=(q["dropout"]==0)


def test_tradeoff_equal_weights_and_fixed_bounds():
    rule=json.loads(PLAN.read_text())["protocol"]["tradeoff"]
    a,b=rule["bounds"]["rmse"]; c,d=rule["bounds"]["gap"]
    assert tradeoff(a,c,rule)==pytest.approx((0,0,0))
    assert tradeoff(b,d,rule)==pytest.approx((1,1,1))
    assert tradeoff(b,c,rule)[2]==pytest.approx(tradeoff(a,d,rule)[2])
    assert tradeoff((a+b)/2,(c+d)/2,rule)==pytest.approx((.5,.5,.5))
    assert tradeoff(a-(b-a),c,rule)[0]==pytest.approx(-1)


def test_tradeoff_artifact_namespace(tmp_path):
    folds=tmp_path/"folds"
    assert model_path(folds,"key")!=historical_path(folds,"key")
    assert model_path(folds,"key").parent.parent.name=="mlp_tradeoff_refinement"
