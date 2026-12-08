"""Synthetic-only tests for the QSAR one-shot test interface."""
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_qsar_final_test import feature_only,target_only,report_rows,render,seal,save_npz,NAMES,EXPECTED
from run_q2_evidence import curves
from run_mlp_lbfgs_smoothmax_full import sha


def test_feature_target_separation(tmp_path):
    features=[f"x{i}" for i in range(41)]
    ids=np.arange(4)
    frame=pd.DataFrame(np.arange(164).reshape(4,41),columns=features)
    frame.insert(0,"source_row_id",ids)
    frame["class"]=["NRB","RB","NRB","RB"]
    path=tmp_path/"synthetic.csv";frame.to_csv(path,index=False)
    X,observed=feature_only(path,features,set(ids))
    assert X.shape==(4,41) and np.array_equal(X,frame[features].to_numpy())
    assert np.array_equal(observed,ids)
    assert np.array_equal(target_only(path,observed),frame["class"].to_numpy())
    with pytest.raises(Exception):
        feature_only(path,features,{1,2,3,4})
    with pytest.raises(Exception):
        target_only(path,observed[::-1])


def test_exclusive_marker_and_sealed_predictions(tmp_path):
    marker=tmp_path/"access.json"
    seal(marker,{"status":"started"})
    with pytest.raises(FileExistsError):
        seal(marker,{"status":"overwrite"})
    assert '"started"' in marker.read_text()
    path=tmp_path/"predictions.npz"
    p=np.array(["NRB","RB"])
    h=save_npz(path,predictions=p)
    assert sha(path)==h
    with pytest.raises(FileExistsError):
        save_npz(path,predictions=p[::-1])
    with np.load(path,allow_pickle=False) as f:
        assert np.array_equal(f["predictions"],p)


def test_frozen_reporting_and_svg(tmp_path):
    y=np.array(["NRB","RB","NRB","RB"])
    outputs={m:(y.copy(),np.array([.1,.9,.2,.8])) for m in NAMES}
    cfg={"selected_model":"gradient_boosting",
         "models":[{"name":m,"candidate_id":m,"eligible":m!="dummy_classifier"} for m in NAMES]}
    val={m:{"accuracy":.75,"macro_f1":.7} for m in NAMES}
    rows=report_rows(y,outputs,cfg,val)
    assert len(rows)==8 and all(r["macro_f1"]==1 for r in rows)
    assert [r["model"] for r in rows if r["selected_before_test"]]==["gradient_boosting"]
    assert not rows[0]["eligible_before_test"]
    rr=[{k:v for k,v in r.items() if k!="threshold"} for r in curves(y,outputs)]
    render(tmp_path,rows,rr,.5)
    assert {p.name for p in tmp_path.glob("*.svg")}=={p for p in EXPECTED if p.endswith(".svg")}
    assert all(ET.parse(p).getroot().tag=="{http://www.w3.org/2000/svg}svg" for p in tmp_path.glob("*.svg"))
