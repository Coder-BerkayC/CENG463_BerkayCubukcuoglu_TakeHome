"""Run the approved 450-fit classification refinement without touching the test set."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shutil
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cv_engine import canonical, digest
from experiment_control import PreflightError
from fit_ledger import FitLedger
from grid_controller import (aggregate_candidate, audit_existing, build_index,
                             GridPaused, rank_key, run_studies, save_or_verify)
from model_factory import candidate_plan, specs
from refinement_engine import evaluate_refinement_fold
from refinement_factory import refinement_plan
from run_cv_grid import check_gate, current_provenance, git, pilot_evidence
from run_cv_pilot import sha

BASE_COMMIT = "ee35be35862d9a327922a7ff031e1bdcaf6d7780"
BASE_LOG = "logs/cv_grid_20261125T093720Z.txt"
MIN_PASSES = 78


def summarize(candidate, results):
    summary = aggregate_candidate(candidate, results)
    summary["generalization_gap"] = (summary["train_scalar_metrics"]["accuracy"]["mean"]
                                      - summary["mean"])
    summary["warning_counts"] = {}
    for result in results:
        for message in result["warnings"]:
            counts = summary["warning_counts"]
            counts[message] = counts.get(message, 0) + 1
    for part in ("train_metrics", "metrics"):
        summary[part + "_per_class"] = {
            metric: {label: sum(r[part][metric][label] for r in results) / len(results)
                     for label in ("NRB", "RB")}
            for metric in ("per_class_precision", "per_class_recall", "per_class_f1")}
    return summary


def baseline_evidence():
    prefix = git("rev-parse", "--show-prefix").strip()
    log = (ROOT / BASE_LOG).read_text()
    if git("show", BASE_COMMIT + ":" + prefix + BASE_LOG) != log:
        raise PreflightError("Published baseline evidence changed")
    rows = [json.loads(line[len("GRID_CANDIDATE "):]) for line in log.splitlines()
            if line.startswith("GRID_CANDIDATE ")]
    keys = {key for row in rows for key in row["fold_keys"]}
    if len(rows) != 824 or len({r["candidate_id"] for r in rows}) != 824 or len(keys) != 8240:
        raise PreflightError("Incomplete baseline evidence")
    if "GRID_MAIN_CV_PASS; 8240/8240; FINAL TEST LOCKED" not in log or "RUN_STATUS=0" not in log:
        raise PreflightError("Baseline did not complete")
    return rows, keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorize-refinement", action="store_true")
    parser.add_argument("--evidence", required=True)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    if not args.authorize_refinement:
        parser.error("Explicit refinement authorization required")
    check_gate(args.evidence)
    text = (ROOT / "logs" / args.evidence).read_text()
    passed = re.search(r"(\d+) passed(?:,| in )", text)
    if not passed or int(passed[1]) < MIN_PASSES:
        raise PreflightError("New refinement tests not passed")
    baseline_rows, baseline_keys = baseline_evidence()
    work = ROOT / "scratch/real_cv"
    out = work / "refinement_round1"
    if not (work / "grid_summary.json").is_file() or not (work / "ledger.json").is_file():
        raise PreflightError("Original completed grid artifacts required")
    if shutil.disk_usage(work).free < 2 * 1024 ** 3:
        raise PreflightError("At least 2 GiB free disk required")
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True
        print("STOP requested; finish active folds then checkpoint", flush=True)

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    with (work / "controller.lock").open("a+b") as control:
        fcntl.flock(control.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (work / "workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            print("REFINEMENT_PREFLIGHT verifying existing baseline and ledger", flush=True)
            pools, base_prov = current_provenance()
            old_plan, model_specs = candidate_plan(ROOT), specs(ROOT)
            base_index = build_index(old_plan, model_specs, pools, base_prov)
            if set(base_index.values()) != baseline_keys:
                raise PreflightError("Baseline fit identities differ from published evidence")
            local_summary = json.loads((work / "grid_summary.json").read_text())
            if sorted(local_summary["candidates"], key=lambda r:r["candidate_id"]) != sorted(
                    baseline_rows, key=lambda r:r["candidate_id"]):
                raise PreflightError("Local baseline summary differs from published evidence")
            plan = refinement_plan(ROOT)
            new_prov = {"qsar": {**base_prov["qsar"], "phase": "refinement_round1",
                        "refinement_hashes": {f: sha(ROOT / f) for f in (
                            "src/refinement_factory.py", "src/refinement_engine.py",
                            "configs/refinement_round1_proposal.json")}}}
            qpool = {"qsar": pools["qsar"]}
            index = build_index(plan, model_specs, qpool, new_prov)
            if len(index) != 450 or set(index.values()) & baseline_keys:
                raise PreflightError("Unexpected refinement count or baseline overlap")
            union = {**base_index, **index}
            if len(union) != 8690:
                raise PreflightError("Duplicate candidate identity")
            done = audit_existing(work, union, required_keys=baseline_keys)
            completed = done & set(index.values())
            save_or_verify(out / "manifest.json", {
                "phase": "refinement_round1", "baseline_commit": BASE_COMMIT,
                "candidate_plan_sha256": digest(plan), "provenance": new_prov,
                "baseline_fits": 8240, "additional_fits": 450, "fit_cap": 9000})
        print("REFINEMENT_START " + canonical({"baseline":8240,"completed":len(completed),
              "total":450,"remaining":450-len(completed),"workers":args.workers,
              "test_access":"LOCKED"}), flush=True)
        _, times = pilot_evidence()
        try:
            result = run_studies(plan, model_specs, qpool, new_prov, work, index,
                                 completed, workers=args.workers, pilot_seconds=times,
                                 should_stop=lambda: stop or (work / "STOP").exists(),
                                 emit=lambda line: print(line, flush=True),
                                 evaluator=evaluate_refinement_fold, output_dir=out,
                                 summarizer=summarize)
        except GridPaused:
            done = audit_existing(work, union, required_keys=baseline_keys)
            print("REFINEMENT_LEDGER " + canonical(FitLedger(work/"ledger.json").summary()),flush=True)
            print(f"REFINEMENT_PAUSED {len(done)-8240}/450; FINAL TEST LOCKED",flush=True)
            return
        done = audit_existing(work, union, required_keys=baseline_keys)
        if len(done) != 8690 or result["candidate_count"] != 45:
            raise PreflightError("Incomplete refinement")
        all_rows = baseline_rows + result["candidates"]
        comparisons = {}
        for family in sorted({c["model"] for c in plan}):
            old = min((r for r in baseline_rows if r["candidate"]["model"] == family),key=rank_key)
            new = min((r for r in result["candidates"] if r["candidate"]["model"] == family),key=rank_key)
            best = min((r for r in all_rows if r["candidate"]["model"] == family),key=rank_key)
            comparisons[family] = {"baseline":old,"refinement_best":new,"cv_rule_best":best,
                "accuracy_delta":new["mean"]-old["mean"],
                "baseline_gap":old["train_scalar_metrics"]["accuracy"]["mean"]-old["mean"],
                "refinement_gap":new["generalization_gap"]}
        save_or_verify(out/"comparison.json", comparisons)
        print("REFINEMENT_COMPARISON " + canonical(comparisons),flush=True)
        print("REFINEMENT_LEDGER " + canonical(FitLedger(work/"ledger.json").summary()),flush=True)
        print("REFINEMENT_PASS; 450/450; TOTAL 8690; FINAL TEST LOCKED",flush=True)


if __name__ == "__main__":
    main()
