"""Synthetic checks for privacy-safe prediction and original epoch plots."""
import sys
from pathlib import Path
import csv
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from run_trade05_selected_report import density_plot,loss_plot

def test_density_bins_count_and_no_row_ids(tmp_path):
    a=np.array([450.,451.,452.,453.])
    p=a+np.array([1.,-1.,0.,2.])
    density_plot(tmp_path/"plot.svg",tmp_path/"bins.csv","Example",a,p)
    rows=list(csv.DictReader((tmp_path/"bins.csv").read_text().splitlines()))
    assert sum(int(r["count"]) for r in rows)==4
    assert set(rows[0])=={"x_left","x_right","y_bottom","y_top","count"}
    density_plot(tmp_path/"res.svg",tmp_path/"res.csv","Example residual",p,p-a,True)
    assert sum(int(r["count"]) for r in csv.DictReader((tmp_path/"res.csv").read_text().splitlines()))==4

def test_actual_adamw_epoch_plot(tmp_path):
    rows=[{"stage":"outer_refit","fold":f,"epoch":e,"train_mse":20/e,"monitor_mse":None}
          for f in range(10) for e in range(1,4)]
    p=tmp_path/"loss.svg";loss_plot(p,rows,"outer_refit")
    s=p.read_text()
    assert "Actual AdamW epoch" in s and s.count("<polyline")==10
