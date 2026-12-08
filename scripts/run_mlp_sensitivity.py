"""Approved sensitivity study, immutable previous CV history, training pool only."""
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
from model_factory import specs
from mlp_epoch_engine import load_epoch_plan
from mlp_epoch_controller import audit_models as audit_epoch_models
from mlp_sensitivity_engine import load_sensitivity_plan,build_sensitivity_index
from mlp_sensitivity_controller import run_sensitivity_study,audit_models
from mlp_split_audit import split_audit
from run_cv_grid import check_gate,current_provenance,git
from run_mlp_epoch_study import reconstruct_prior
from run_cv_pilot import sha

ES_COMMIT="fc91df0056dc229d5406e421ce4824652795cbf8"
ES_LOG="logs/mlp_epoch_20261126T141326Z.txt"
MIN_PASSES=104


def epoch_evidence(work,pools,base_prov,model_specs):
    log=(ROOT/ES_LOG).read_text()
    prefix=git("rev-parse","--show-prefix").strip()
    if git("show",ES_COMMIT+":"+prefix+ES_LOG)!=log:
        raise PreflightError("Published epoch evidence changed")
    rows=[json.loads(s[len("ES_CANDIDATE "):]) for s in log.splitlines()
          if s.startswith("ES_CANDIDATE ")]
    keys={k for r in rows for k in r["fold_keys"]+r["monitor_fold_keys"]}
    if (len(rows)!=29 or len({r["recipe_id"] for r in rows})!=29 or len(keys)!=580
        or "ES_PASS; 290 MONITOR + 290 REFIT; TOTAL 10120; FINAL TEST LOCKED" not in log
        or "RUN_STATUS=0" not in log):
        raise PreflightError("Incomplete previous epoch evidence")
    _,entries=load_epoch_plan(ROOT)
    hashes={f:sha(ROOT/f) for f in ("src/mlp_epoch_engine.py","src/mlp_epoch_controller.py",
        "src/round2_factory.py","src/refinement_factory.py","configs/mlp_early_stopping_proposal.json")}
    prov={"ccpp":{**base_prov["ccpp"],"phase":"mlp_early_stopping","epoch_hashes":hashes}}
    plan=[c for s in entries.values() for c in s.values()]
    index=build_index(plan,model_specs,{"ccpp":pools["ccpp"]},prov)
    if set(index.values())!=keys:
        raise PreflightError("Previous epoch provenance mismatch")
    local=json.loads((work/"mlp_early_stopping/summary.json").read_text())
    if local["candidates"]!=rows:
        raise PreflightError("Local epoch study differs from published evidence")
    audit_epoch_models(work,keys)
    return rows,keys,index


def compare(rows,old,historical,cfg):
    anchors={r["recipe_id"]:r for r in old}
    comparisons=[]
    for r in rows:
        q=r["sensitivity"];a=anchors[q["anchor"]]
        comparisons.append({"recipe":r["recipe_id"],"anchor":q["anchor"],
            "axis":q["axis"],"value":q["value"],"cv_rmse":r["mean"],
            "train_rmse":r["train_scalar_metrics"]["rmse"]["mean"],
            "gap":r["generalization_gap"],"cv_sd":r["sd"],
            "cv_delta":r["mean"]-a["mean"],"gap_delta":r["generalization_gap"]-a["generalization_gap"],
            "paired_fold_rmse_deltas":None if q["outer_seed"]!=42 else
                [x-y for x,y in zip(r["fold_scores"],a["fold_scores"])],
            "eligible_for_original_cv_ranking":r["eligible_for_original_cv_ranking"]})
    eligible=old+[r for r in rows if r["eligible_for_original_cv_ranking"]]
    def gap(r):
        return r["generalization_gap"]
    pareto=[r["recipe_id"] for r in eligible if not any(
        v["mean"]<=r["mean"] and gap(v)<=gap(r) and
        (v["mean"]<r["mean"] or gap(v)<gap(r)) for v in eligible)]
    return {"comparisons":comparisons,"pareto_recipe_ids":pareto,
        "previous_epoch_best":min(old,key=rank_key),"eligible_epoch_best":min(eligible,key=rank_key),
        "combined_cv_best":min(eligible+[r for r in historical if r["candidate"]["model"]=="mlp_regressor"],key=rank_key),
        "reuse":{"capacity":[anchors[k] for k in re.findall(r"ES_\d{2}",cfg["reuse"]["capacity"])
            if k in anchors],
            "weight_decay_64_32":[anchors[k] for k in ("ES_12","ES_08","ES_09","ES_10","ES_11")],
            "early_stopping_source":"results/cv/mlp_epoch_study_comparison.json"},
        "selection":"Descriptive CV comparisons only. Diagnostic seed/data-volume recipes excluded from original-ranking pool. No final freeze."}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--authorize-sensitivity",action="store_true")
    p.add_argument("--evidence",required=True)
    p.add_argument("--workers",type=int,choices=(1,2),default=2)
    args=p.parse_args()
    if not args.authorize_sensitivity:
        p.error("Student authorization required")
    check_gate(args.evidence)
    passed=re.search(r"(\d+) passed(?:,| in )",(ROOT/"logs"/args.evidence).read_text())
    if not passed or int(passed[1])<MIN_PASSES:
        raise PreflightError("Sensitivity synthetic gate not passed")
    work=ROOT/"scratch/real_cv"
    out=work/"mlp_overfitting_sensitivity"
    if not (work/"ledger.json").is_file() or shutil.disk_usage(work).free<2*1024**3:
        raise PreflightError("Existing workspace and free disk required")
    stopped=False
    def stop(signum,frame):
        nonlocal stopped
        stopped=True
        print("STOP requested; finish active fit batch",flush=True)
    signal.signal(signal.SIGINT,stop)
    signal.signal(signal.SIGTERM,stop)
    with (work/"controller.lock").open("a+b") as control:
        fcntl.flock(control.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (work/"workers.lock").open("a+b") as guard:
            fcntl.flock(guard.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            print("SENS_PREFLIGHT reconstructing 10120 historical fit identities",flush=True)
            pools,base_prov=current_provenance()
            model_specs=specs(ROOT)
            historical,old_keys,old_index=reconstruct_prior(work,pools,base_prov,model_specs)
            es,es_keys,es_index=epoch_evidence(work,pools,base_prov,model_specs)
            required=old_keys|es_keys
            if len(required)!=10120:
                raise PreflightError("Historical keys overlap")
            cfg,entries=load_sensitivity_plan(ROOT)
            if json.loads((ROOT/"configs/fit_budget.json").read_text())["active_budget"]["approved_hard_cap"] is not None:
                raise PreflightError("Uncapped policy required")
            hashes={f:sha(ROOT/f) for f in ("src/mlp_sensitivity_engine.py",
                "src/mlp_sensitivity_controller.py","src/mlp_split_audit.py",
                "src/mlp_epoch_engine.py","src/mlp_epoch_controller.py","src/round2_factory.py",
                "src/refinement_factory.py","configs/mlp_overfitting_sensitivity_proposal.json")}
            prov={"ccpp":{**base_prov["ccpp"],"phase":"mlp_overfitting_sensitivity","sensitivity_hashes":hashes}}
            cpool={"ccpp":pools["ccpp"]}
            plan=[c for stages in entries.values() for c in stages.values()]
            index=build_sensitivity_index(plan,model_specs,cpool,prov)
            union={**old_index,**es_index,**index}
            if len(index)!=560 or len(union)!=10680 or len(set(union.values()))!=10680:
                raise PreflightError("Fit identities overlap")
            done=audit_existing(work,union,required_keys=required,cap=None)
            completed=done-required
            audit_models(work,completed)
            save_or_verify(out/"manifest.json",{"phase":"mlp_overfitting_sensitivity",
                "prior_commit":ES_COMMIT,"prior_keys_sha256":digest(sorted(required)),
                "plan_sha256":digest(plan),"provenance":prov,"new_fits":560})
            audit=split_audit(work,pools["ccpp"],[r for r in es if r["recipe_id"] in ("ES_06","ES_12")])
            save_or_verify(out/"split_audit.json",audit)
            print("SENS_SPLIT_AUDIT "+canonical(audit),flush=True)
        print("SENS_START "+canonical({"previous":10120,"completed":len(completed),
            "total":560,"workers":args.workers,"test_access":"LOCKED"}),flush=True)
        try:
            result=run_sensitivity_study(entries,model_specs,cpool,prov,work,index,completed,
                workers=args.workers,should_stop=lambda:stopped or (work/"STOP").exists(),
                emit=lambda line:print(line,flush=True))
        except GridPaused:
            done=audit_existing(work,union,required_keys=required,cap=None)
            audit_models(work,done-required)
            print("SENS_LEDGER "+canonical(FitLedger(work/"ledger.json",cap=None).summary()),flush=True)
            print(f"SENS_PAUSED {len(done)-10120}/560; FINAL TEST LOCKED",flush=True)
            return
        done=audit_existing(work,union,required_keys=required,cap=None)
        audit_models(work,done-required)
        if len(done)!=10680 or result["new_fits"]!=560 or result["candidate_count"]!=28:
            raise PreflightError("Incomplete sensitivity study")
        comparison=compare(result["candidates"],es,historical,cfg)
        save_or_verify(out/"comparison.json",comparison)
        print("SENS_COMPARISON "+canonical(comparison),flush=True)
        print("SENS_LEDGER "+canonical(FitLedger(work/"ledger.json",cap=None).summary()),flush=True)
        print("SENS_PASS; 280 MONITOR + 280 REFIT; TOTAL 10680; FINAL TEST LOCKED",flush=True)


if __name__=="__main__":
    main()
