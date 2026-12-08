"""Authorized MLP nested epoch study; no independent validation or test access."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shutil
import signal
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cv_engine import canonical,digest
from experiment_control import PreflightError
from fit_ledger import FitLedger
from grid_controller import audit_existing,build_index,GridPaused,save_or_verify,rank_key
from model_factory import candidate_plan,specs
from refinement_factory import refinement_plan
from round2_factory import load_round2
from mlp_epoch_engine import load_epoch_plan
from mlp_epoch_controller import run_epoch_study,audit_models
from run_cv_grid import check_gate,current_provenance,git
from run_cv_refinement import baseline_evidence
from run_cv_round2 import round1_evidence,check_local_summary
from run_cv_pilot import sha

R2_COMMIT="3a2596810dbaf219e33c4320642988c7528abb2c"
R2_LOG="logs/cv_round2_20261126T101932Z.txt"
MIN_PASSES=98


def round2_evidence():
    prefix=git("rev-parse","--show-prefix").strip()
    log=(ROOT/R2_LOG).read_text()
    if git("show",R2_COMMIT+":"+prefix+R2_LOG)!=log:
        raise PreflightError("Round-2 published evidence changed")
    rows=[json.loads(s[len("ROUND2_CANDIDATE "):]) for s in log.splitlines()
          if s.startswith("ROUND2_CANDIDATE ")]
    for r in rows:
        r.pop("recipe")
    keys={k for r in rows for k in r["fold_keys"]}
    if (len(rows)!=85 or len({r["candidate_id"] for r in rows})!=85 or len(keys)!=850
        or "ROUND2_PASS; 850 NEW; 18 SKIPPED CANDIDATES; TOTAL 9540; FINAL TEST LOCKED" not in log
        or "RUN_STATUS=0" not in log):
        raise PreflightError("Incomplete round-2 evidence")
    return rows,keys


def reconstruct_prior(work,pools,base_prov,model_specs):
    base,keys0=baseline_evidence()
    r1,keys1=round1_evidence()
    r2,keys2=round2_evidence()
    required=keys0|keys1|keys2
    if len(required)!=9540:
        raise PreflightError("Historical key coverage mismatch")
    index0=build_index(candidate_plan(ROOT),model_specs,pools,base_prov)
    prov1={"qsar":{**base_prov["qsar"],"phase":"refinement_round1",
                    "refinement_hashes":{f:sha(ROOT/f) for f in (
                    "src/refinement_factory.py","src/refinement_engine.py",
                    "configs/refinement_round1_proposal.json")}}}
    index1=build_index(refinement_plan(ROOT),model_specs,{"qsar":pools["qsar"]},prov1)
    _,r2_entries=load_round2(ROOT)
    hashes={f:sha(ROOT/f) for f in ("src/round2_factory.py","src/round2_engine.py",
                "src/round2_controller.py","configs/refinement_round2_proposal.json",
                "src/refinement_factory.py")}
    prov2={d:{**p,"phase":"refinement_round2","refinement_hashes":hashes}
           for d,p in base_prov.items()}
    index2=build_index(list(r2_entries.values()),model_specs,pools,prov2)
    if (set(index0.values())!=keys0 or set(index1.values())!=keys1
            or not keys2<=set(index2.values())):
        raise PreflightError("Historical provenance no longer matches")
    check_local_summary(work/"grid_summary.json",base)
    check_local_summary(work/"refinement_round1/grid_summary.json",r1)
    check_local_summary(work/"refinement_round2/grid_summary.json",r2)
    # Exclude previously skipped candidates from the eligible historical index.
    actual2={k:v for k,v in index2.items() if v in keys2}
    union={**index0,**index1,**actual2}
    if len(union)!=9540 or set(union.values())!=required:
        raise PreflightError("Historical executed-index overlap")
    return base+r1+r2,required,union


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--authorize-epoch-study",action="store_true")
    parser.add_argument("--evidence",required=True)
    parser.add_argument("--workers",type=int,choices=(1,2),default=2)
    args=parser.parse_args()
    if not args.authorize_epoch_study:
        parser.error("Explicit authorization required")
    check_gate(args.evidence)
    passed=re.search(r"(\d+) passed(?:,| in )",(ROOT/"logs"/args.evidence).read_text())
    if not passed or int(passed[1])<MIN_PASSES:
        raise PreflightError("New epoch-study synthetic gate not passed")
    work=ROOT/"scratch/real_cv"
    out=work/"mlp_early_stopping"
    if not (work/"ledger.json").is_file() or shutil.disk_usage(work).free<2*1024**3:
        raise PreflightError("Existing workspace and free disk required")
    stop=False

    def request_stop(signum,frame):
        nonlocal stop
        stop=True
        print("STOP requested; finish active fit batch",flush=True)

    signal.signal(signal.SIGINT,request_stop)
    signal.signal(signal.SIGTERM,request_stop)
    with (work/"controller.lock").open("a+b") as control:
        fcntl.flock(control.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (work/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            print("ES_PREFLIGHT reconstructing 9540 completed prior fit identities",flush=True)
            pools,base_prov=current_provenance()
            model_specs=specs(ROOT)
            prior,required,old_index=reconstruct_prior(work,pools,base_prov,model_specs)
            cfg,entries=load_epoch_plan(ROOT)
            if json.loads((ROOT/"configs/fit_budget.json").read_text())["active_budget"]["approved_hard_cap"] is not None:
                raise PreflightError("Uncapped policy required")
            hashes={f:sha(ROOT/f) for f in ("src/mlp_epoch_engine.py","src/mlp_epoch_controller.py",
                "src/round2_factory.py","src/refinement_factory.py",
                "configs/mlp_early_stopping_proposal.json")}
            prov={"ccpp":{**base_prov["ccpp"],"phase":"mlp_early_stopping",
                            "epoch_hashes":hashes}}
            cpool={"ccpp":pools["ccpp"]}
            plan=[c for stages in entries.values() for c in stages.values()]
            index=build_index(plan,model_specs,cpool,prov)
            union={**old_index,**index}
            if len(index)!=580 or len(union)!=10120 or len(set(union.values()))!=10120:
                raise PreflightError("Epoch fit identities overlap")
            done=audit_existing(work,union,required_keys=required,cap=None)
            completed=done-required
            audit_models(work,completed)
            save_or_verify(out/"manifest.json",{"phase":"mlp_early_stopping",
                "prior_commit":R2_COMMIT,"prior_keys_sha256":digest(sorted(required)),
                "plan_sha256":digest(plan),"provenance":prov,"new_fits":580})
        print("ES_START "+canonical({"previous":9540,"completed":len(completed),
                     "total":580,"workers":args.workers,"test_access":"LOCKED"}),flush=True)
        try:
            result=run_epoch_study(entries,model_specs,cpool,prov,work,index,completed,
                workers=args.workers,should_stop=lambda:stop or (work/"STOP").exists(),
                emit=lambda line:print(line,flush=True))
        except GridPaused:
            done=audit_existing(work,union,required_keys=required,cap=None)
            audit_models(work,done-required)
            print("ES_LEDGER "+canonical(FitLedger(work/"ledger.json",cap=None).summary()),flush=True)
            print(f"ES_PAUSED {len(done)-9540}/580; FINAL TEST LOCKED",flush=True)
            return
        done=audit_existing(work,union,required_keys=required,cap=None)
        audit_models(work,done-required)
        if len(done)!=10120 or result["new_fits"]!=580 or result["candidate_count"]!=29:
            raise PreflightError("Incomplete epoch study")
        historical=[r for r in prior if r["candidate"]["model"]=="mlp_regressor"]
        before=min(historical,key=rank_key)
        best=min(historical+result["candidates"],key=rank_key)
        comparison={"historical_cv_best":before,"early_stop_cv_best":result["best"],
                    "combined_cv_best":best,"selection":"provisional CV ranking; no final test freeze"}
        save_or_verify(out/"comparison.json",comparison)
        print("ES_COMPARISON "+canonical(comparison),flush=True)
        print("ES_LEDGER "+canonical(FitLedger(work/"ledger.json",cap=None).summary()),flush=True)
        print("ES_PASS; 290 MONITOR + 290 REFIT; TOTAL 10120; FINAL TEST LOCKED",flush=True)


if __name__=="__main__":
    main()
