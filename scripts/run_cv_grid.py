"""Explicitly approved real main-grid CV; 8240 folds, no external holdout."""
import argparse
import fcntl
import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cv_engine import canonical, digest
from experiment_control import preflight, PreflightError
from fit_ledger import FitLedger
from grid_controller import (audit_existing, build_index, bucket, GridPaused,
                             run_studies, save_or_verify)
from model_factory import candidate_plan, specs
from run_cv_pilot import load_train, sha

PILOT_LOG = "logs/cv_pilot_20261125T092636Z.txt"
PILOT_COMMIT = "48e7f3cd5762fb9c5db7e600db1cbddab02f7859"
MIN_SYNTHETIC_PASSES = 73


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def check_gate(name):
    if not re.fullmatch(r"g2_local_\d{8}T\d{6}Z\.txt", name):
        raise PreflightError("Expected published G2 log filename")
    rel = "logs/" + name
    text = (ROOT / rel).read_text()
    # Git pathspec from repo root, not the project's relative directory.
    prefix = git("rev-parse", "--show-prefix").strip()
    if git("show", "HEAD:" + prefix + rel) != text:
        raise PreflightError("G2 log differs from tracked evidence")
    source = re.search(r"^source=([0-9a-f]{40})$", text, re.M)
    passed = re.search(r"(\d+) passed(?:,| in )", text)
    if (not source or not passed or int(passed[1]) < MIN_SYNTHETIC_PASSES
            or not all(f"{stage}_EXIT=0" in text for stage in ("environment", "config", "tests"))
            or "RUN_STATUS=0" not in text):
        raise PreflightError("Full-grid synthetic gate not passed")
    git("merge-base", "--is-ancestor", source[1], "HEAD")
    subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", source[1], "HEAD",
                    "--", "src", "configs", "tests", "scripts"], check=True)
    preflight(ROOT)


def pilot_evidence():
    prefix = git("rev-parse", "--show-prefix").strip()
    text = (ROOT / PILOT_LOG).read_text()
    if git("show", PILOT_COMMIT + ":" + prefix + PILOT_LOG) != text:
        raise PreflightError("Published pilot evidence changed")
    rows = [json.loads(line) for line in text.splitlines() if line.startswith('{"key":')]
    keys = {r["key"] for r in rows}
    tail = [json.loads(line.split("=", 1)[1]) for line in text.splitlines()
            if line.startswith("LEDGER_AFTER=")]
    if (len(rows) != 14 or len(keys) != 14 or tail != [
            {"cap": 9000, "attempts": 14, "completed": 14, "failed": 0, "active": 0}]
            or "RUN_STATUS=0" not in text):
        raise PreflightError("Published pilot count mismatch")
    times = {(r["model"], r["params"].get("optimizer", "")): r["wall_seconds"] for r in rows}
    return keys, times


def current_provenance():
    packages = {p: md.version(p) for p in ("numpy", "pandas", "scipy",
                "scikit-learn", "torch", "optuna", "threadpoolctl")}
    import torch
    if torch.version.cuda is not None:
        raise PreflightError("CPU-only torch required")
    files = ["src/model_factory.py", "src/cv_engine.py", "src/torch_mlp_adapter.py",
             "configs/split.json", "configs/evaluation_metrics.json"] + [
             f"configs/search_spaces_batch{i}.json" for i in range(1, 5)]
    version = {f: sha(ROOT / f) for f in files}
    loaded = {d: load_train(d) for d in ("qsar", "ccpp")}
    pools = {d: v[:3] for d, v in loaded.items()}
    provenance = {d: {"data": v[3], "code_config_hashes": version,
                       "packages": packages, "python": sys.version}
                  for d, v in loaded.items()}
    return pools, provenance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorize-grid", action="store_true")
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if not args.authorize_grid:
        parser.error("Explicit student main-grid authorization required")
    check_gate(args.evidence)
    keys, times = pilot_evidence()
    work = ROOT / "scratch" / "real_cv"
    if not (work / "pilot_manifest.json").is_file() or not (work / "ledger.json").is_file():
        raise PreflightError("Original local pilot artifacts required; never start a new ledger")
    if shutil.disk_usage(work).free < 2 * 1024 ** 3:
        raise PreflightError("At least 2 GiB free disk required")
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True
        print("STOP requested; finish currently active fold batch, then checkpoint", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    def should_stop():
        return stop_requested or (work / "STOP").exists()

    with (work / "controller.lock").open("a+b") as control:
        fcntl.flock(control.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (work / "workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            pools, provenance = current_provenance()
            plan, model_specs = candidate_plan(ROOT), specs(ROOT)
            if len(plan) != 824:
                raise PreflightError("Expected 824 candidates")
            pilot = json.loads((work / "pilot_manifest.json").read_text())
            expected_pilot = {"candidates": pilot["candidates"],
                "code_config_hashes": provenance["qsar"]["code_config_hashes"],
                "packages": provenance["qsar"]["packages"], "python": sys.version,
                "data": {d: p["data"] for d, p in provenance.items()}}
            if pilot != expected_pilot or len(pilot["candidates"]) != 14:
                raise PreflightError("Current environment differs from pilot; stop instead of refitting")
            index = build_index(plan, model_specs, pools, provenance)
            expected_pilot_keys = {index[digest(c), 0] for c in pilot["candidates"]}
            if expected_pilot_keys != keys:
                raise PreflightError("Published pilot keys do not match local frozen plan")
            completed = audit_existing(work, index, required_keys=keys)
            save_or_verify(work / "grid_manifest.json", {
                "protocol": 1, "scope": "main_grid_training_cv_only",
                "candidate_plan_sha256": digest(plan), "provenance": provenance,
                "required_pilot_keys": sorted(keys), "grid_fits": 8240, "fit_cap": 9000})
        print("GRID_START " + canonical({"workers": args.workers,
              "threads_per_fit": 4, "completed": len(completed), "total": 8240,
              "remaining": 8240 - len(completed), "pilot_reused": len(keys),
              "test_access": "LOCKED"}), flush=True)
        try:
            result = run_studies(plan, model_specs, pools, provenance, work, index,
                completed, workers=args.workers, pilot_seconds=times,
                should_stop=should_stop, emit=lambda line: print(line, flush=True))
        except GridPaused:
            done = audit_existing(work, index, required_keys=keys)
            print("GRID_LEDGER " + canonical(FitLedger(work / "ledger.json").summary()), flush=True)
            print(f"GRID_PAUSED {len(done)}/8240; FINAL TEST LOCKED", flush=True)
            return
        done = audit_existing(work, index, required_keys=keys)
        if len(done) != 8240 or result["candidate_count"] != 824:
            raise PreflightError("Final grid reconciliation failed")
        print("GRID_LEDGER " + canonical(FitLedger(work / "ledger.json").summary()), flush=True)
        print("GRID_CV_BEST " + canonical(result["per_family_cv_best"]), flush=True)
        print("GRID_MAIN_CV_PASS; 8240/8240; FINAL TEST LOCKED", flush=True)


if __name__ == "__main__":
    main()
