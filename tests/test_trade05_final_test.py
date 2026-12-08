"""Synthetic-only tests for final-test feature/target separation and one-shot guard."""
import csv
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_trade05_final_test import feature_only,target_only,predict_panel,seal,save_npz,density


def test_features_exclude_target_and_target_alignment(tmp_path):
    p=tmp_path/"synthetic.csv"
    p.write_text("source_row_id,AT,V,AP,RH,PE\n10,1,2,3,4,500\n20,5,6,7,8,510\n")
    X,ids=feature_only(p,["AT","V","AP","RH"],{10,20})
    assert X.shape==(2,4) and X.tolist()==[[1,2,3,4],[5,6,7,8]]
    def fake(snapshot,features,specs):
        assert features.shape==(2,4)
        return features[:,0]+snapshot
    preds=predict_panel([1,2],X,{},predict=fake)
    assert preds.tolist()==[[2,6],[3,7]]
    assert target_only(p,ids).tolist()==[500,510]
    with pytest.raises(ValueError):
        target_only(p,ids[::-1])


def test_exclusive_access_marker_and_prediction_seal(tmp_path):
    p=tmp_path/"access.json"
    seal(p,{"status":"STARTED"})
    with pytest.raises(FileExistsError):
        seal(p,{"status":"RETRY"})
    assert "STARTED" in p.read_text()
    q=tmp_path/"predictions.npz"
    h=save_npz(q,predictions=np.array([[1.,2.]]))
    assert len(h)==64
    with pytest.raises(FileExistsError):
        save_npz(q,predictions=np.array([[3.,4.]]))


def test_density_only_aggregate_counts(tmp_path):
    a=np.array([451.23,453.27,459.33])
    p=a+np.array([1.,-2.,3.])
    density(tmp_path/"p.svg",tmp_path/"p.csv","Synthetic",a,p)
    rows=list(csv.DictReader((tmp_path/"p.csv").read_text().splitlines()))
    assert sum(int(r["count"]) for r in rows)==3
    assert set(rows[0])=={"x_left","x_right","y_bottom","y_top","count"}
    assert min(float(r["x_left"]) for r in rows)<a.min()
