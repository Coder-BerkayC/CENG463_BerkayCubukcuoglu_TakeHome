"""Synthetic-only checks for validation inference helpers; no real partitions."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_mlp_holdout_inference import summarize, density_svg, IDS, require


def test_holdout_metrics_scale():
    actual=np.array([440.,450.,460.])
    predicted=actual+np.array([1.,-2.,3.])
    m=summarize(actual,predicted,10.)
    assert m["mse"]==pytest.approx(14/3)
    assert m["rmse"]==pytest.approx(np.sqrt(14/3))
    assert m["mae"]==pytest.approx(2.)
    assert m["normalized_mse"]==pytest.approx(14/300)
    assert m["mean_signed_error"]==pytest.approx(2/3)


def test_holdout_invalid_arrays():
    for a,p,s in [([1,2],[1],1),([1,2],[1,2],0),([1,2],[1,np.nan],1)]:
        with pytest.raises(ValueError):
            summarize(a,p,s)


def test_holdout_plot_and_scope(tmp_path):
    import xml.etree.ElementTree as ET
    actual=np.array([440.,450.,460.])
    preds=np.tile(actual+np.array([1.,-2.,3.]),(10,1))
    p=tmp_path/"figure.svg"
    density_svg(p,"SENS_03",actual,preds,(430,470),(-4,4))
    assert ET.parse(p).getroot().tag.endswith("svg")
    assert len(IDS)==len(set(IDS))==9
    assert {"SENS_03","SENS_11","SENS_16"}.issubset(IDS)
    with pytest.raises(ValueError):
        require(False,"synthetic guard")


def test_holdout_csv_uses_lf(tmp_path):
    from run_mlp_holdout_inference import write_csv
    p = tmp_path / "evidence.csv"
    write_csv(p, [{"recipe": "SENS_19", "rmse": 4.0}])
    assert p.read_bytes() == b"recipe,rmse\nSENS_19,4.0\n"
