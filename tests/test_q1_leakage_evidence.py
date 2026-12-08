"""Synthetic-only Q1 tests; never read a real test partition."""
import sys
from pathlib import Path
import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_q1_leakage_evidence import fit_arm,protocol

def test_valid_matches_train_only_pipeline():
    rng=np.random.default_rng(42);X=rng.normal(size=(50,4));y=X[:,0]**2+X[:,1];V=rng.normal(size=(10,4))+3
    actual=fit_arm(X,y,V,invalid=False)
    expected=Pipeline([("scale",StandardScaler()),("poly",PolynomialFeatures(2,include_bias=False)),
                       ("expanded_scale",StandardScaler()),("model",Ridge(alpha=1))]).fit(X,y)
    np.testing.assert_allclose(actual.predict(V),expected.predict(V),rtol=1e-12,atol=1e-12)
    np.testing.assert_allclose(actual.named_steps["scale"].mean_,X.mean(axis=0))

def test_invalid_only_first_scaler_has_validation_access():
    rng=np.random.default_rng(42);X=rng.normal(size=(50,4));y=X[:,0]+X[:,1];V=rng.normal(size=(10,4))+3
    a=fit_arm(X,y,V,invalid=False);b=fit_arm(X,y,V,invalid=True)
    assert int(a.named_steps["scale"].n_samples_seen_)==50
    assert int(b.named_steps["scale"].n_samples_seen_)==60
    assert int(b.named_steps["expanded_scale"].n_samples_seen_)==50
    np.testing.assert_allclose(b.named_steps["scale"].mean_,np.concatenate([X,V]).mean(axis=0))
    assert not np.allclose(a.named_steps["scale"].mean_,b.named_steps["scale"].mean_)
    assert b.named_steps["model"].alpha==a.named_steps["model"].alpha==1

def test_protocol_labels_invalid_and_test_exclusion(tmp_path):
    path=tmp_path/"protocol.svg";protocol(path);s=path.read_text()
    assert "INVALID" in s and "Excluded from Q1 experiment" in s and "excluded from model selection" in s
