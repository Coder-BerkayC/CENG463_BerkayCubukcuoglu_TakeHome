import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from split_data import allocate, partition, sampling_audit


def test_planned_sizes():
    assert allocate(1052) == {"train": 736, "validation": 158, "test": 158}
    assert allocate(9472) == {"train": 6630, "validation": 1421, "test": 1421}


def test_stratification_and_reproducibility():
    labels = ["NRB"] * 698 + ["RB"] * 354
    data = pd.DataFrame({"source_row_id": range(len(labels)), "class": labels})
    first = partition(data, 42, True)
    second = partition(data, 42, True)
    sets = []
    for key, part in first.items():
        assert part.source_row_id.tolist() == second[key].source_row_id.tolist()
        sets.append(set(part.source_row_id))
    assert len(set.union(*sets)) == len(data)
    assert sum(map(len, sets)) == len(data)
    for part in sampling_audit(data, first).values():
        assert all(v["abs_deviation_pp"] < 1 for v in part.values())


def test_regression_no_stratification():
    data = pd.DataFrame({"source_row_id": range(100), "PE": range(100)})
    parts = partition(data, 42)
    assert {k: len(v) for k, v in parts.items()} == allocate(100)
    assert len(set().union(*(set(p.source_row_id) for p in parts.values()))) == 100
