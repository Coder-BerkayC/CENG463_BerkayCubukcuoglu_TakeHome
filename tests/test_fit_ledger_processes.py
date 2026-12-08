"""Linux process-level ledger tests: temporary synthetic IDs, no model/data fits."""
import multiprocessing as mp
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiment_control import PreflightError
from fit_ledger import FitLedger, fit_key


def key(fold):
    return fit_key(dataset="synthetic", model="fixture", scaler="identity",
                   candidate={}, fold=fold)


def reserve_worker(path, fit_id, start, queue):
    ledger = FitLedger(path, cap=4)
    if not start.wait(15):
        raise RuntimeError("start event timeout")
    try:
        queue.put(("reserved", ledger.reserve(fit_id)))
    except PreflightError as exc:
        queue.put(("refused", str(exc)))


def crash_after_reserve(path, fit_id):
    FitLedger(path, cap=4).reserve(fit_id)
    os._exit(17)


def crash_before_replace(path, fit_id):
    import fit_ledger
    def interrupted_replace(*args):
        os._exit(18)
    fit_ledger.os.replace = interrupted_replace
    FitLedger(path, cap=4).reserve(fit_id)


def join_all(processes):
    for proc in processes:
        proc.join(15)
    for proc in processes:
        if proc.is_alive():
            proc.terminate()
            proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join(5)


@pytest.mark.parametrize("same_key", [True, False])
def test_two_spawned_workers(tmp_path, same_key):
    ctx = mp.get_context("spawn")
    path = tmp_path / "ledger.json"
    start, queue = ctx.Event(), ctx.Queue()
    keys = [key(0), key(0 if same_key else 1)]
    processes = [ctx.Process(target=reserve_worker, args=(path, k, start, queue))
                 for k in keys]
    try:
        for proc in processes:
            proc.start()
        start.set()
        results = [queue.get(timeout=20) for _ in processes]
    finally:
        join_all(processes)
        queue.close()
        queue.join_thread()
    assert all(proc.exitcode == 0 for proc in processes)
    accepted = sorted(value for status, value in results if status == "reserved")
    refused = [value for status, value in results if status == "refused"]
    ledger = FitLedger(path, cap=4)
    assert accepted == ([1] if same_key else [1, 2])
    assert len(refused) == int(same_key)
    if same_key:
        assert "Duplicate" in refused[0]
    else:
        with pytest.raises(PreflightError, match="Two-worker"):
            ledger.reserve(key(2))
    for k in set(keys):
        ledger.finish(k, success=True)
    ledger.assert_resume_ready()
    assert ledger.summary()["completed"] == len(set(keys))
    with pytest.raises(PreflightError, match="Duplicate"):
        ledger.reserve(key(0))


def test_crash_after_reservation_is_fail_closed(tmp_path):
    ctx = mp.get_context("spawn")
    path = tmp_path / "ledger.json"
    proc = ctx.Process(target=crash_after_reserve, args=(path, key(0)))
    proc.start()
    join_all([proc])
    assert proc.exitcode == 17
    ledger = FitLedger(path, cap=4)
    assert ledger.summary()["active"] == 1
    with pytest.raises(PreflightError, match="stop and review"):
        ledger.assert_resume_ready()
    with pytest.raises(PreflightError, match="shutdown"):
        ledger.mark_interrupted(all_workers_stopped=False, reason="fixture")
    assert ledger.mark_interrupted(all_workers_stopped=True,
                                   reason="confirmed child exit") == 1
    assert ledger.summary() == dict(cap=4, attempts=1, completed=0, failed=1, active=0)
    with pytest.raises(PreflightError, match="stop and review"):
        ledger.reserve(key(1))
    with pytest.raises(PreflightError, match="stop and review"):
        ledger.assert_resume_ready()


def test_interrupted_atomic_write_preserves_last_commit(tmp_path):
    path = tmp_path / "ledger.json"
    ledger = FitLedger(path, cap=4)
    ledger.reserve(key(0))
    ledger.finish(key(0), success=True)
    before = path.read_bytes()
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=crash_before_replace, args=(path, key(1)))
    proc.start()
    join_all([proc])
    assert proc.exitcode == 18
    assert path.read_bytes() == before
    # The uncommitted temporary file is not authoritative and no reservation
    # returned to the crashed worker, so no fit could have started.
    ledger.assert_resume_ready()
    assert ledger.reserve(key(1)) == 2
    ledger.finish(key(1), success=True)
    assert ledger.summary()["completed"] == 2


def test_resume_keeps_budget_and_rejects_completed_key(tmp_path):
    path = tmp_path / "ledger.json"
    initial = FitLedger(path, cap=2)
    initial.reserve(key(0))
    initial.finish(key(0), success=True)
    resumed = FitLedger(path, cap=2)
    resumed.assert_resume_ready()
    with pytest.raises(PreflightError, match="Duplicate"):
        resumed.reserve(key(0))
    assert resumed.reserve(key(1)) == 2
    resumed.finish(key(1), success=True)
    with pytest.raises(PreflightError, match="cap"):
        resumed.reserve(key(2))
