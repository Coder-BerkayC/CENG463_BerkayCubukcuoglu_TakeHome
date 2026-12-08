import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_data import clean_frame


def test_qsar_first_duplicate_preserved():
    raw = pd.DataFrame({"x": [1, 1, 2], "class": ["RB", "RB", "NRB"]})
    original = raw.copy(deep=True)
    clean, summary = clean_frame(raw, "qsar")
    assert clean.source_row_id.tolist() == [0, 2]
    assert summary["duplicate_rows_removed"] == 1
    assert summary["class_counts"] == {"RB": 1, "NRB": 1}
    pd.testing.assert_frame_equal(raw, original)


def test_ccpp_overlapping_exclusions_and_inclusive_bounds():
    raw = pd.DataFrame({"RH": [0, 100, 100.1, 100.1, -0.1, 50], "PE": [1, 2, 3, 3, 4, 5]})
    clean, summary = clean_frame(raw, "ccpp")
    assert clean.source_row_id.tolist() == [0, 1, 5]
    assert summary["duplicate_rows_removed"] == 1
    assert summary["rh_flagged_before_deduplication"] == 3
    assert summary["rh_rows_removed_after_deduplication"] == 2
    assert summary["overlap"] == 1
    assert summary["remaining_rows"] == 3
