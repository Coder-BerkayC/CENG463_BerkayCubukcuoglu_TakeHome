"""Read-only diagnostics from published CV evidence and local immutable folds.
No model fitting, no dataset loading, no validation/test holdout access.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/"scratch/real_cv"
OUT=ROOT/"results/figures/model_diagnostics"
SOURCES=[
    ("logs/cv_grid_20261125T093720Z.txt","ee35be35862d9a327922a7ff031e1bdcaf6d7780","GRID_CANDIDATE",824),
    ("logs/cv_refinement_20261126T095603Z.txt","a6476457c4306a3b7cd16d2fbe5ad7f7201b00cf","GRID_CANDIDATE",45),
    ("logs/cv_round2_20261126T101932Z.txt","3a2596810dbaf219e33c4320642988c7528abb2c","ROUND2_CANDIDATE",85),
    ("logs/mlp_epoch_20261126T141326Z.txt","fc91df0056dc229d5406e421ce4824652795cbf8","ES_CANDIDATE",29),
]
TRAIN="#2166ac"
VAL="#b35806"


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args])


def load_evidence():
    prefix=git("rev-parse","--show-prefix").decode().strip()
    groups=[]
    hashes={}
    for path,commit,marker,count in SOURCES:
        raw=(ROOT/path).read_bytes()
        if git("show",commit+":"+prefix+path)!=raw:
            raise ValueError("Published evidence changed: "+path)
        lines=raw.decode().splitlines()
        rows=[json.loads(l[len(marker)+1:]) for l in lines if l.startswith(marker+" ")]
        if len(rows)!=count or "RUN_STATUS=0" not in lines:
            raise ValueError("Incomplete source "+path)
        hashes[path]={"commit":commit,"sha256":hashlib.sha256(raw).hexdigest(),"rows":count}
        groups.append(rows)
    fixed=[r for group in groups[:3] for r in group]
    es=groups[3]
    keys=[k for r in fixed for k in r["fold_keys"]]
    keys += [k for r in es for k in r["fold_keys"]+r["monitor_fold_keys"]]
    if len(keys)!=10120 or len(set(keys))!=10120:
        raise ValueError("Fit evidence key overlap or count mismatch")
    if len({r["recipe_id"] for r in es})!=29:
        raise ValueError("Duplicate epoch recipe")
    return fixed,es,hashes


def load_monitor(row,i):
    key=row["monitor_fold_keys"][i]
    if not re.fullmatch("[0-9a-f]{64}",key):
        raise ValueError("Invalid checkpoint key")
    data=json.loads((WORK/"folds"/(key+".json")).read_text())
    body=dict(data)
    checksum=body.pop("checksum")
    ident=data["identity"]
    expected={**row["candidate"],"epoch_stage":"monitor"}
    fit_identity={"dataset":"ccpp","model":"mlp_regressor","scaler":expected["scaler"],
                  "candidate":{"identity":digest(ident)},"fold":i,"partition":"train"}
    if (data["key"]!=key or digest(body)!=checksum or digest(fit_identity)!=key
            or data["score_scope"]!="inner_monitor" or ident["fold"]!=i
            or ident["candidate"]!=expected
            or data["model_checksum"]!=row["monitor_model_checksums"][i]):
        raise ValueError("Monitor identity/checksum mismatch "+key)
    d=data["epoch_diagnostics"]
    best=int(d["best_epoch"]);stop=int(d["stop_epoch"])
    h=d["history"]
    if (best!=row["best_epochs"]["fold_values"][i]
            or stop!=row["stop_epochs"]["fold_values"][i] or len(h)!=stop):
        raise ValueError("Epoch summary mismatch "+key)
    a=np.asarray([[v["epoch"],v["train_mse"],v["monitor_mse"]] for v in h],dtype=float)
    if (not np.isfinite(a).all() or np.any(a[:,1:]<=0)
            or not np.array_equal(a[:,0],np.arange(1,stop+1))
            or int(np.argmin(a[:,2]))+1!=best
            or not np.isclose(a[best-1,2],d["best_monitor_mse"],rtol=1e-12,atol=1e-12)):
        raise ValueError("Invalid monitor loss history "+key)
    return a,best,stop,checksum


def label(row):
    p=row["candidate"]["params"]
    return (f'{row["recipe_id"]} | {p["hidden_architectures"]} | {p["activation"]}'
            f' | lr={p["lr"]:g} | batch={p["batch_size"]} | decay={p["weight_decay"]:g}')


def aggregate(folds):
    length=max(len(a) for a,*_ in folds)
    train=np.full((10,length),np.nan)
    monitor=np.full((10,length),np.nan)
    for i,(a,*_) in enumerate(folds):
        train[i,:len(a)]=a[:,1]
        monitor[i,:len(a)]=a[:,2]
    n=np.isfinite(train).sum(axis=0)
    return np.arange(1,length+1),np.nanmean(train,axis=0),np.nanmean(monitor,axis=0),n


def mean_lines(ax,folds,*,individual=False):
    ep,t,v,n=aggregate(folds)
    common=int(np.sum(n==10))
    if individual:
        for a,best,stop,_ in folds:
            ax.plot(a[:,0],a[:,1],color=TRAIN,alpha=.10,lw=.65)
            ax.plot(a[:,0],a[:,2],color=VAL,alpha=.10,lw=.65)
            ax.scatter(best,a[best-1,2],color=VAL,s=12,alpha=.55,zorder=4)
    for y,color,name in [(t,TRAIN,"Train"),(v,VAL,"Inner validation")]:
        ax.plot(ep[:common],y[:common],color=color,lw=1.7,label=name+" (10 folds)")
        if common<len(ep):
            ax.plot(ep[common-1:],y[common-1:],color=color,lw=1.2,ls="--")
    if common<len(ep):
        ax.axvspan(common,ep[-1],color="#777777",alpha=.07)
        ax.axvline(common,color="#777777",ls=":",lw=.8)
    ax.set_yscale("log")
    ax.grid(alpha=.2)
    return ep,t,v,n


def save(fig,path):
    fig.savefig(path,dpi=150,bbox_inches="tight",facecolor="white",
                metadata={"Software":"Masters_Courses model diagnostics"})
    plt.close(fig)
    if not path.is_file() or path.stat().st_size<1000:
        raise ValueError("PNG generation failed: "+str(path))


def individual_plots(out,row,folds):
    rid=row["recipe_id"]
    fig,(ax,count)=plt.subplots(2,1,figsize=(10,6.8),sharex=True,
                                gridspec_kw={"height_ratios":[5,1]})
    ep,t,v,n=mean_lines(ax,folds,individual=True)
    ax.legend(loc="best",fontsize=9)
    ax.set_ylabel("MSE (MW², log scale)")
    ax.set_title(label(row),fontsize=11)
    ax.text(.01,.02,f'Outer CV RMSE {row["mean"]:.4f} MW | gap {row["generalization_gap"]:.4f} MW'
            f' | best epoch median {row["best_epochs"]["median"]:g}',
            transform=ax.transAxes,fontsize=9,bbox={"facecolor":"white","alpha":.8,"edgecolor":"none"})
    count.step(ep,n,where="post",color="#444444")
    count.set_ylim(.5,10.5);count.set_yticks([1,5,10]);count.set_ylabel("Folds")
    count.set_xlabel("Epoch")
    count.grid(alpha=.2)
    fig.suptitle("Solid: all 10 folds. Dashed: remaining folds only. Dots: individual best epochs.",fontsize=10)
    fig.tight_layout()
    save(fig,out/(rid+"_curve.png"))
    fig,axes=plt.subplots(2,5,figsize=(17,7.5),sharey=True)
    for i,(ax,(a,best,stop,_)) in enumerate(zip(axes.flat,folds)):
        ax.plot(a[:,0],a[:,1],color=TRAIN,lw=1,label="Train")
        ax.plot(a[:,0],a[:,2],color=VAL,lw=1,label="Inner validation")
        ax.axvline(best,color=VAL,ls=":",lw=1)
        ax.scatter(best,a[best-1,2],color=VAL,s=16,zorder=4)
        ax.set_title(f"Fold {i+1}: best {best}, stop {stop}",fontsize=9)
        ax.set_yscale("log");ax.grid(alpha=.2)
        ax.set_xlabel("Epoch")
        if i%5==0:ax.set_ylabel("MSE (MW²)")
    axes[0,0].legend(fontsize=8)
    fig.suptitle(label(row))
    fig.tight_layout()
    save(fig,out/(rid+"_folds.png"))


def atlas(out,ranked,histories):
    for page,start in enumerate(range(0,len(ranked),10),1):
        chunk=ranked[start:start+10]
        fig,axes=plt.subplots(5,2,figsize=(15,18),sharex=True,sharey=True)
        for ax,row in zip(axes.flat,chunk):
            mean_lines(ax,histories[row["recipe_id"]])
            ax.set_title(f'{label(row)}\nCV RMSE {row["mean"]:.4f}, gap {row["generalization_gap"]:.4f}',fontsize=9)
            ax.set_ylabel("MSE (MW²)")
            ax.set_xlabel("Epoch")
        for ax in list(axes.flat)[len(chunk):]:ax.axis("off")
        axes.flat[0].legend(fontsize=8)
        fig.suptitle("Early stopping loss atlas: ranked by outer CV RMSE\nSolid: all 10 folds; dashed: fewer observed folds")
        fig.tight_layout()
        save(fig,out/f"loss_atlas_{page:02d}.png")


def comparisons(out,ranked,fixed):
    names=[r["recipe_id"] for r in ranked]
    x=np.arange(len(names))
    cv=[r["mean"] for r in ranked]
    train=[r["train_scalar_metrics"]["rmse"]["mean"] for r in ranked]
    best=min((r for r in fixed if r["candidate"]["model"]=="mlp_regressor"),key=lambda r:(r["mean"],r["sd"],r["candidate_id"]))
    fig,ax=plt.subplots(figsize=(13,6))
    ax.errorbar(x,cv,yerr=[r["sd"] for r in ranked],color=VAL,fmt="o",capsize=2,label="Outer CV RMSE ± fold SD")
    ax.scatter(x,train,color=TRAIN,marker="x",label="Full outer training RMSE")
    ax.axhline(best["mean"],color="#333333",ls="--",label="Best historical fixed-epoch/LBFGS CV")
    ax.set_xticks(x,names,rotation=90);ax.set_ylabel("RMSE (MW)")
    ax.legend();ax.grid(axis="y",alpha=.2);fig.tight_layout()
    save(fig,out/"mlp_cv_ranking.png")
    fig,ax=plt.subplots(figsize=(11,7))
    for row in ranked:
        gap=row["generalization_gap"];score=row["mean"]
        ax.scatter(gap,score,color=VAL,s=24)
        ax.annotate(row["recipe_id"],(gap,score),xytext=(3,3),textcoords="offset points",fontsize=8)
    ax.scatter(best["mean"]-best["train_scalar_metrics"]["rmse"]["mean"],best["mean"],color=TRAIN,marker="*",s=130,label="Historical CV best")
    ax.set_xlabel("Outer CV RMSE minus full outer training RMSE (MW)")
    ax.set_ylabel("Outer CV RMSE (MW)");ax.legend();ax.grid(alpha=.2);fig.tight_layout()
    save(fig,out/"mlp_gap_vs_rmse.png")
    fig,ax=plt.subplots(figsize=(13,6))
    ax.boxplot([r["best_epochs"]["fold_values"] for r in ranked],showfliers=True)
    ax.set_xticks(x+1,names)
    ax.scatter(x+1,[r["stop_epochs"]["mean"] for r in ranked],marker="x",color=VAL,label="Mean stopping epoch")
    ax.tick_params(axis="x",rotation=90);ax.set_ylabel("Epoch");ax.legend();ax.grid(axis="y",alpha=.2);fig.tight_layout()
    save(fig,out/"mlp_epoch_distribution.png")
    # All historical and early-stop CV candidates, not fictitious epoch curves.
    all_rows=fixed+ranked
    families=sorted({r["candidate"]["model"] for r in all_rows})
    fig,axes=plt.subplots(5,3,figsize=(16,17))
    for ax,family in zip(axes.flat,families):
        rows=[r for r in all_rows if r["candidate"]["model"]==family]
        obj=rows[0]["objective"];sign=-1 if obj=="accuracy" else 1
        rows.sort(key=lambda r:(sign*r["mean"],r["sd"],r["candidate_id"]))
        xx=np.arange(1,len(rows)+1)
        ax.scatter(xx,[r["train_scalar_metrics"][obj]["mean"] for r in rows],s=7,color=TRAIN,label="Train")
        ax.scatter(xx,[r["mean"] for r in rows],s=7,color=VAL,label="CV")
        ax.set_title(f"{family} ({len(rows)})",fontsize=10)
        ax.set_xlabel("Candidate rank by CV");ax.set_ylabel("Accuracy" if obj=="accuracy" else "RMSE (MW)")
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(families):]:ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("All 983 evaluated candidate configurations: train/CV metrics, not epoch loss")
    fig.tight_layout()
    save(fig,out/"all_families_cv.png")


def main():
    fixed,rows,sources=load_evidence()
    ranked=sorted(rows,key=lambda r:(r["mean"],r["sd"],r["candidate_id"]))
    histories={r["recipe_id"]:[load_monitor(r,i) for i in range(10)] for r in ranked}
    if OUT.exists():
        raise FileExistsError("Output already exists; review existing published figures, no overwrite")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    # Stage in ignored scratch; publish the directory atomically only when complete.
    with tempfile.TemporaryDirectory(prefix="diagnostics_",dir=WORK) as tmp:
        out=Path(tmp)/"model_diagnostics"
        out.mkdir()
        for i,row in enumerate(ranked,1):
            individual_plots(out,row,histories[row["recipe_id"]])
            print(f"FIGURE_PROGRESS {i}/29 {row['recipe_id']}",flush=True)
        atlas(out,ranked,histories)
        comparisons(out,ranked,fixed)
        with (out/"summary.csv").open("w",newline="") as handle:
            writer=csv.writer(handle,lineterminator="\n")
            writer.writerow(["recipe","architecture","activation","scaler","lr","batch","weight_decay","trainable_parameters","train_rmse_MW","cv_rmse_MW","cv_sd_MW","gap_MW","best_epoch_mean","best_epoch_median","stop_epoch_mean"])
            for r in ranked:
                p=r["candidate"]["params"]
                writer.writerow([r["recipe_id"],p["hidden_architectures"],p["activation"],r["candidate"]["scaler"],p["lr"],p["batch_size"],p["weight_decay"],r["trainable_parameters"],r["train_scalar_metrics"]["rmse"]["mean"],r["mean"],r["sd"],r["generalization_gap"],r["best_epochs"]["mean"],r["best_epochs"]["median"],r["stop_epochs"]["mean"]])
        md=["# MLP loss diagnostics","",
            "All curves are from the 290 completed inner monitoring fits, with no retraining. Outer CV scores are from separate full outer-training refits. Solid means include all ten folds; dashed means use only folds still observed (changing composition). Dots mark individual best epochs. MSE is in MW², logarithmic axis. Historical fixed-epoch records have no epoch-level validation history.",
            "", "## Overview","",
            "- [All families train/CV comparison](all_families_cv.png)",
            "- [MLP CV ranking](mlp_cv_ranking.png)",
            "- [MLP gap versus CV RMSE](mlp_gap_vs_rmse.png)",
            "- [Epoch distributions](mlp_epoch_distribution.png)",
            "- [Atlas page 1](loss_atlas_01.png) | [page 2](loss_atlas_02.png) | [page 3](loss_atlas_03.png)",
            "- [Numerical summary CSV](summary.csv)","",
            "## Individual models (sorted by outer CV RMSE)","",
            "| Recipe | Architecture | CV RMSE (MW) | Gap (MW) | Median best epoch | Mean loss curve | 10 fold curves |",
            "|---|---|---:|---:|---:|---|---|"]
        for r in ranked:
            rid=r["recipe_id"]
            md.append(f'| {rid} | {r["candidate"]["params"]["hidden_architectures"]} | {r["mean"]:.4f} | {r["generalization_gap"]:.4f} | {r["best_epochs"]["median"]:g} | [PNG]({rid}_curve.png) | [PNG]({rid}_folds.png) |')
        (out/"README.md").write_text("\n".join(md)+"\n")
        pngs=sorted(out.glob("*.png"))
        if len(pngs)!=65:
            raise ValueError(f"Expected 65 PNGs, got {len(pngs)}")
        manifest={"sources":sources,"new_fits":0,"historical_candidates":954,"epoch_recipes":29,
                  "monitor_checkpoints":290,"monitor_checksums":{r["recipe_id"]:[f[3] for f in histories[r["recipe_id"]]] for r in ranked},
                  "png_count":len(pngs),"matplotlib":matplotlib.__version__,
                  "files":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}}
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
        os.rename(out,OUT)
    print("FIGURES_PASS; 65 PNG; 29 RECIPES; 290 MONITOR HISTORIES; ZERO NEW FITS",flush=True)


if __name__=="__main__":
    main()
