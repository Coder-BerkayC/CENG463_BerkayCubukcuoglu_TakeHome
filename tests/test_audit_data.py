import importlib.util
from pathlib import Path
import pandas as pd

spec = importlib.util.spec_from_file_location("audit_data", Path(__file__).resolve().parents[1] / "scripts" / "audit_data.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

def test_classification_duplicate_groups():
    df = pd.DataFrame({"x":[1,1,1,2,None], "class":["RB","RB","NRB","NRB","RB"]})
    s, f = mod.audit(df, ["x"], "class")
    assert s["rows"] == 5
    assert s["exact_duplicate_extra_rows"] == 1
    assert s["rows_in_duplicate_feature_groups"] == 3
    assert s["feature_groups_with_multiple_target_values"] == 1
    assert s["class_counts"] == {"RB":3,"NRB":2}
    assert f.loc[0,"missing"] == 1

def test_regression_flags_no_mutation():
    df = pd.DataFrame({"RH":[99.0,100.16,None], "PE":[440,445,450]})
    before = df.copy(deep=True)
    s, f = mod.audit(df, ["RH"], "PE")
    assert s["RH_outside_0_100_count"] == 1
    assert s["target_missing"] == 0
    pd.testing.assert_frame_equal(df, before)
