"""Synthetic tests of explicit cap removal without deleting history."""
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment_control import PreflightError
from fit_ledger import FitLedger, fit_key


def key(i):
    return fit_key(dataset="synthetic", model="m", scaler="z", candidate={}, fold=i)


def test_remove_cap_retains_attempts_and_allows_more_fits(tmp_path):
    path = tmp_path / "ledger.json"
    legacy = FitLedger(path, cap=2)
    for i in range(2):
        legacy.reserve(key(i))
        legacy.finish(key(i), success=True)
    before = json.loads(path.read_text())
    with pytest.raises(PreflightError, match="cap"):
        legacy.reserve(key(2))
    legacy.remove_cap(expected_keys={key(0), key(1)})
    after = json.loads(path.read_text())
    assert after == {**before, "cap": None}
    with pytest.raises(PreflightError, match="cap mismatch"):
        legacy.summary()
    unlimited = FitLedger(path, cap=None)
    for i in range(2, 5):
        assert unlimited.reserve(key(i)) == i + 1
        unlimited.finish(key(i), success=True)
    assert unlimited.summary() == {"cap": None, "attempts": 5, "completed": 5,
                                  "failed": 0, "active": 0}
    with pytest.raises(PreflightError, match="Duplicate"):
        unlimited.reserve(key(0))


@pytest.mark.parametrize("state", ["active", "failed", "wrong_keys"])
def test_remove_cap_fails_closed(tmp_path, state):
    path = tmp_path / "ledger.json"
    ledger = FitLedger(path, cap=2)
    ledger.reserve(key(0))
    if state != "active":
        ledger.finish(key(0), success=state != "failed")
    before = path.read_bytes()
    with pytest.raises(PreflightError, match="not fully reconciled"):
        ledger.remove_cap(expected_keys={key(1) if state == "wrong_keys" else key(0)})
    assert path.read_bytes() == before


def test_unlimited_still_enforces_workers_and_train_only(tmp_path):
    ledger = FitLedger(tmp_path / "ledger.json", cap=None)
    ledger.reserve(key(0))
    ledger.reserve(key(1))
    with pytest.raises(PreflightError, match="Two-worker"):
        ledger.reserve(key(2))
    with pytest.raises(PreflightError, match="Test access"):
        ledger.reserve(key(3), partition="test")
    ledger.finish(key(0), success=False)
    with pytest.raises(PreflightError, match="stop and review"):
        ledger.reserve(key(2))
