"""Authorized round 2, no cumulative cap, no holdout access."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shutil
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cv_engine import canonical,digest
from experiment_control import PreflightError
from fit_ledger import FitLedger
from grid_controller import audit_existing,build_index,GridPaused,save_or_verify,rank_key
from model_factory import candidate_plan,specs
from refinement_factory import refinement_plan
from round2_factory import load_round2
from round2_controller import run_round2,family_comparisons
from run_cv_grid import check_gate,current_provenance,git
from run_cv_refinement import baseline_evidence
from run_cv_pilot import sha

ROUND1_COMMIT = "a6476457c4306a3b7cd16d2fbe5ad7f7201b00cf"
ROUND1_LOG = "logs/cv_refinement_20261126T095603Z.txt"
MIN_PASSES = 92


def round1_evidence():
    prefix = git("rev-parse","--show-prefix").strip()
    log = (ROOT/ROUND1_LOG).read_text()
    if git("show",ROUND1_COMMIT+":"+prefix+ROUND1_LOG) != log:
        raise PreflightError("Published round-1 evidence changed")
    rows = [json.loads(line[len("GRID_CANDIDATE "):]) for line in log.splitlines()
            if line.startswith("GRID_CANDIDATE ")]
    keys = {key for row in rows for key in row["fold_keys"]}
    if (len(rows)!=45 or len({r["candidate_id"] for r in rows})!=45 or len(keys)!=450
            or "REFINEMENT_PASS; 450/450; TOTAL 8690; FINAL TEST LOCKED" not in log
            or "RUN_STATUS=0" not in log):
        raise PreflightError("Incomplete round-1 evidence")
    return rows,keys


def check_local_summary(path, rows):
    data = json.loads(path.read_text())
    if sorted(data["candidates"],key=lambda r:r["candidate_id"]) != sorted(
            rows,key=lambda r:r["candidate_id"]):
        raise PreflightError("Local prior summary differs from published evidence")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--authorize-round2",action="store_true")
    parser.add_argument("--evidence",required=True)
    parser.add_argument("--workers",type=int,choices=(1,2),default=2)
    args=parser.parse_args()
    if not args.authorize_round2:
        parser.error("Explicit round-2 launch authorization required")
    check_gate(args.evidence)
    text=(ROOT/"logs"/args.evidence).read_text()
    passed=re.search(r"(\d+) passed(?:,| in )",text)
    if not passed or int(passed[1])<MIN_PASSES:
        raise PreflightError("Round-2 synthetic gate not passed")
    budget=json.loads((ROOT/"configs/fit_budget.json").read_text())["active_budget"]
    if budget["approved_hard_cap"] is not None:
        raise PreflightError("Uncapped policy not authorized")
    baseline_rows,baseline_keys=baseline_evidence()
    r1_rows,r1_keys=round1_evidence()
    required=baseline_keys|r1_keys
    if len(required)!=8690:
        raise PreflightError("Overlapping or incomplete prior keys")
    previous=baseline_rows+r1_rows
    prior={family:min((r for r in previous if r["candidate"]["model"]==family),key=rank_key)
           for family in {r["candidate"]["model"] for r in previous}}
    work=ROOT/"scratch/real_cv"
    out=work/"refinement_round2"
    if not (work/"ledger.json").is_file() or not (work/"refinement_round1/grid_summary.json").is_file():
        raise PreflightError("Original 8690-fit workspace required")
    if shutil.disk_usage(work).free<2*1024**3:
        raise PreflightError("At least 2 GiB free disk required")
    stop=False

    def request_stop(signum,frame):
        nonlocal stop
        stop=True
        print("STOP requested; finish active fold batch",flush=True)

    signal.signal(signal.SIGINT,request_stop)
    signal.signal(signal.SIGTERM,request_stop)
    with (work/"controller.lock").open("a+b") as control:
        fcntl.flock(control.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (work/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            print("ROUND2_PREFLIGHT reconstructing prior and new fit identities",flush=True)
            pools,base_prov=current_provenance()
            model_specs=specs(ROOT)
            base_index=build_index(candidate_plan(ROOT),model_specs,pools,base_prov)
            if set(base_index.values())!=baseline_keys:
                raise PreflightError("Baseline key mismatch")
            check_local_summary(work/"grid_summary.json",baseline_rows)
            r1_prov={"qsar":{**base_prov["qsar"],"phase":"refinement_round1",
                "refinement_hashes":{f:sha(ROOT/f) for f in (
                    "src/refinement_factory.py","src/refinement_engine.py",
                    "configs/refinement_round1_proposal.json")}}}
            r1_index=build_index(refinement_plan(ROOT),model_specs,{"qsar":pools["qsar"]},r1_prov)
            if set(r1_index.values())!=r1_keys:
                raise PreflightError("Round-1 key mismatch")
            check_local_summary(work/"refinement_round1/grid_summary.json",r1_rows)
            cfg,entries=load_round2(ROOT)
            archive=json.loads((ROOT/cfg["baseline"]).read_text())["selected"]
            if any(archive[k]["candidate_id"]!=v["candidate_id"] for k,v in prior.items()):
                raise PreflightError("Round-1 anchor differs from published ranking")
            hashes={f:sha(ROOT/f) for f in ("src/round2_factory.py","src/round2_engine.py",
                "src/round2_controller.py","configs/refinement_round2_proposal.json",
                "src/refinement_factory.py")}
            prov={d:{**p,"phase":"refinement_round2","refinement_hashes":hashes}
                  for d,p in base_prov.items()}
            index=build_index(list(entries.values()),model_specs,pools,prov)
            union={**base_index,**r1_index,**index}
            if len(index)!=1030 or len(union)!=9720 or len(set(union.values()))!=9720:
                raise PreflightError("Unexpected round-2 index count or overlap")
            legacy=json.loads((work/"ledger.json").read_text())["cap"]
            if legacy==9000:
                print("ROUND2_PREFLIGHT auditing 8690 prior checkpoints before cap removal",flush=True)
                audited=audit_existing(work,{**base_index,**r1_index},required_keys=required,cap=9000)
                if audited!=required:
                    raise PreflightError("Legacy ledger must contain exactly the published prior keys")
                before=json.loads((work/"ledger.json").read_text())
                FitLedger(work/"ledger.json",cap=9000).remove_cap(expected_keys=required)
                after=json.loads((work/"ledger.json").read_text())
                if after!={**before,"cap":None}:
                    raise PreflightError("Ledger migration changed historical attempts")
                print("ROUND2_LEDGER_MIGRATED "+canonical({"old_cap":9000,"new_cap":None,
                      "preserved_attempts":8690}),flush=True)
            elif legacy is not None:
                raise PreflightError("Unexpected local cap; manual review required")
            done=audit_existing(work,union,required_keys=required,cap=None)
            completed=done-required
            save_or_verify(out/"manifest.json",{
                "phase":"refinement_round2","baseline_commit":ROUND1_COMMIT,
                "candidate_plan_sha256":digest(list(entries.values())),"provenance":prov,
                "previous_keys_sha256":digest(sorted(required)),"previous_fits":8690,
                "max_new_fits":1030,"cumulative_cap":None})
        print("ROUND2_START "+canonical({"previous":8690,"completed":len(completed),
              "max_new_fits":1030,"workers":args.workers,"test_access":"LOCKED"}),flush=True)
        try:
            result=run_round2(cfg,entries,model_specs,pools,prov,work,index,completed,prior,
                workers=args.workers,should_stop=lambda:stop or (work/"STOP").exists(),
                emit=lambda line:print(line,flush=True))
        except GridPaused:
            done=audit_existing(work,union,required_keys=required,cap=None)
            print("ROUND2_LEDGER "+canonical(FitLedger(work/"ledger.json",cap=None).summary()),flush=True)
            print(f"ROUND2_PAUSED {len(done)-8690}/1030 maximum; FINAL TEST LOCKED",flush=True)
            return
        done=audit_existing(work,union,required_keys=required,cap=None)
        actual=result["completed_cv_fits"]
        if len(done)!=8690+actual or actual!=10*result["candidate_count"] or (
                result["candidate_count"]+result["skipped_candidate_count"]!=103):
            raise PreflightError("Round-2 final reconciliation failed")
        comparisons=family_comparisons(previous,result["candidates"])
        save_or_verify(out/"comparison.json",comparisons)
        print("ROUND2_COMPARISON "+canonical(comparisons),flush=True)
        print("ROUND2_PATHS "+canonical(result["paths"]),flush=True)
        print("ROUND2_LEDGER "+canonical(FitLedger(work/"ledger.json",cap=None).summary()),flush=True)
        print(f"ROUND2_PASS; {actual} NEW; {result['skipped_candidate_count']} SKIPPED CANDIDATES; TOTAL {len(done)}; FINAL TEST LOCKED",flush=True)


if __name__=="__main__":
    main()
