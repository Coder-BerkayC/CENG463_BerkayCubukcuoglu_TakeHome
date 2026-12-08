"""Render published sensitivity results from immutable inner monitor histories.
No model fitting, dataset loading or independent holdout access.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_model_diagnostic_figures import (
    ROOT, WORK, TRAIN, VAL, git, load_evidence, load_monitor, mean_lines, save,
)

OUT=ROOT/"results/figures/mlp_sensitivity"
SOURCE="logs/mlp_sensitivity_20261126T174915Z.txt"
COMMIT="5bd215095ae582ab4c9e42dbb28d215aa3dccabb"
ANCHORS=("ES_06","ES_12")
AXES=("explicit_L2","dropout","AdamW_weight_decay","available_training_data","split_seed_diagnostic")
AXIS_NAMES={"explicit_L2":"Explicit L2 lambda","dropout":"Dropout probability",
    "AdamW_weight_decay":"AdamW weight decay","available_training_data":"Training fraction",
    "split_seed_diagnostic":"Outer / inner split seed"}


def load_sensitivity():
    fixed,es,sources=load_evidence()
    raw=(ROOT/SOURCE).read_bytes()
    prefix=git("rev-parse","--show-prefix").decode().strip()
    if git("show",COMMIT+":"+prefix+SOURCE)!=raw:
        raise ValueError("Published sensitivity evidence changed")
    lines=raw.decode().splitlines()
    rows=[json.loads(l[len("SENS_CANDIDATE "):]) for l in lines if l.startswith("SENS_CANDIDATE ")]
    ledger=[json.loads(l[len("SENS_LEDGER "):]) for l in lines if l.startswith("SENS_LEDGER ")]
    if (len(rows)!=28 or len({r["recipe_id"] for r in rows})!=28
        or "SENS_PASS; 280 MONITOR + 280 REFIT; TOTAL 10680; FINAL TEST LOCKED" not in lines
        or "RUN_STATUS=0" not in lines or len(ledger)!=1
        or ledger[0]["completed"]!=10680 or ledger[0]["failed"] or ledger[0]["active"]):
        raise ValueError("Incomplete sensitivity evidence")
    keys=[k for r in fixed for k in r["fold_keys"]]
    keys += [k for r in es+rows for k in r["fold_keys"]+r["monitor_fold_keys"]]
    if len(keys)!=10680 or len(set(keys))!=10680:
        raise ValueError("Fit key overlap or missing coverage")
    cfg=json.loads((ROOT/"configs/mlp_overfitting_sensitivity_proposal.json").read_text())
    expected=[(x["axis"],anchor,v) for x in cfg["new_experiments"]
              for anchor in x["anchors"] for v in x["values"]]
    actual=[(r["sensitivity"]["axis"],r["sensitivity"]["anchor"],r["sensitivity"]["value"]) for r in rows]
    if actual!=expected or sum(r["eligible_for_original_cv_ranking"] for r in rows)!=20:
        raise ValueError("Recipe scope or ranking eligibility mismatch")
    if any(len(r["monitor_fold_keys"])!=10 or len(r["fold_keys"])!=10 for r in rows):
        raise ValueError("Expected ten folds per stage")
    sources[SOURCE]={"commit":COMMIT,"sha256":hashlib.sha256(raw).hexdigest(),"rows":28}
    return rows,{r["recipe_id"]:r for r in es},sources


def label(row):
    q=row["sensitivity"]
    p=row["candidate"]["params"]
    value=q["value"]
    value=f'{value["outer_seed"]}/{value["inner_seed"]}' if isinstance(value,dict) else f'{value:g}'
    diagnostic="" if row["eligible_for_original_cv_ranking"] else " *"
    return f'{row["recipe_id"]}{diagnostic} | {p["hidden_architectures"]} | {AXIS_NAMES[q["axis"]]} = {value}'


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
        fig.suptitle("Sensitivity loss atlas: ranked by outer CV RMSE (diagnostic recipes marked *)\nSolid: all 10 folds; dashed: fewer observed folds")
        fig.tight_layout()
        save(fig,out/f"loss_atlas_{page:02d}.png")




def rank(row):
    return (row["mean"],row["sd"],row["candidate_id"])


def train(row):
    return row["train_scalar_metrics"]["rmse"]["mean"]


def comparisons(out,rows,es):
    ranked=sorted(rows,key=rank)
    x=np.arange(len(ranked))
    ids=[r["recipe_id"]+("" if r["eligible_for_original_cv_ranking"] else "*") for r in ranked]
    fig,ax=plt.subplots(figsize=(14,6))
    for eligible,marker in [(True,"o"),(False,"s")]:
        i=[j for j,r in enumerate(ranked) if r["eligible_for_original_cv_ranking"]==eligible]
        ax.errorbar(x[i],[ranked[j]["mean"] for j in i],yerr=[ranked[j]["sd"] for j in i],
                    color=VAL,fmt=marker,capsize=2,label="CV RMSE ± fold SD" if eligible else "Diagnostic only ± fold SD")
    ax.scatter(x,[train(r) for r in ranked],color=TRAIN,marker="x",label="Outer training RMSE")
    for a,ls in zip(ANCHORS,["--",":"]):
        ax.axhline(es[a]["mean"],color="#555555",ls=ls,label=a+" reference")
    ax.set_xticks(x,ids,rotation=90)
    ax.set_ylabel("RMSE (MW)");ax.grid(axis="y",alpha=.2);ax.legend()
    fig.tight_layout();save(fig,out/"sensitivity_cv_ranking.png")
    fig,ax=plt.subplots(figsize=(12,7))
    for r in ranked:
        g=r["generalization_gap"];v=r["mean"]
        ax.scatter(g,v,color=VAL if r["eligible_for_original_cv_ranking"] else "#999999",
                   marker="o" if r["eligible_for_original_cv_ranking"] else "s",s=28)
        ax.annotate(r["recipe_id"],(g,v),xytext=(3,3),textcoords="offset points",fontsize=7)
    for a in ANCHORS:
        r=es[a]
        ax.scatter(r["generalization_gap"],r["mean"],color=TRAIN,marker="*",s=130,label=a)
        ax.annotate(a,(r["generalization_gap"],r["mean"]),xytext=(4,-12),textcoords="offset points",fontsize=8)
    ax.set_xlabel("Outer CV minus outer training RMSE (MW)")
    ax.set_ylabel("Outer CV RMSE (MW)");ax.set_title("Squares: split/data diagnostics only")
    ax.legend();ax.grid(alpha=.2);fig.tight_layout();save(fig,out/"sensitivity_gap_vs_rmse.png")
    fig,ax=plt.subplots(figsize=(14,6))
    ax.boxplot([r["best_epochs"]["fold_values"] for r in ranked],showfliers=True)
    ax.set_xticks(x+1,ids,rotation=90)
    ax.scatter(x+1,[r["stop_epochs"]["mean"] for r in ranked],marker="x",color=VAL,label="Mean stopping epoch")
    ax.set_ylabel("Epoch");ax.grid(axis="y",alpha=.2);ax.legend();fig.tight_layout()
    save(fig,out/"sensitivity_epoch_distribution.png")


def value_label(value):
    return f'{value["outer_seed"]}/{value["inner_seed"]}' if isinstance(value,dict) else f"{value:g}"


def axis_series(rows,es,axis,anchor):
    ref=es[anchor]
    default={"available_training_data":1,"split_seed_diagnostic":{"outer_seed":42,"inner_seed":42}}.get(axis,0)
    series=[(default,ref)]
    series += [(r["sensitivity"]["value"],r) for r in rows
               if r["sensitivity"]["axis"]==axis and r["sensitivity"]["anchor"]==anchor]
    if axis=="AdamW_weight_decay" and anchor=="ES_12":
        series += [(es[k]["candidate"]["params"]["weight_decay"],es[k]) for k in ("ES_08","ES_09","ES_10","ES_11")]
    if axis!="split_seed_diagnostic":
        series.sort(key=lambda v:v[0])
    return series


def sensitivity_axes(out,rows,es):
    for axis in AXES:
        fig,axs=plt.subplots(2,2,figsize=(13,7),sharey="row",gridspec_kw={"height_ratios":[2,1]})
        for j,anchor in enumerate(ANCHORS):
            series=axis_series(rows,es,axis,anchor)
            x=np.arange(len(series));rs=[r for _,r in series]
            labels=[value_label(v) for v,_ in series]
            a,g=axs[0,j],axs[1,j]
            a.plot(x,[train(r) for r in rs],color=TRAIN,marker="o",label="Train RMSE")
            a.errorbar(x,[r["mean"] for r in rs],yerr=[r["sd"] for r in rs],color=VAL,
                       marker="o",capsize=3,label="CV RMSE ± fold SD")
            a.set_title(f'{anchor} | {es[anchor]["candidate"]["params"]["hidden_architectures"]}')
            a.set_xticks(x,labels);a.set_ylabel("RMSE (MW)");a.legend(fontsize=8)
            g.plot(x,[r["generalization_gap"] for r in rs],marker="o",color="#444444")
            g.axhline(0,color="#888888",lw=.7);g.set_xticks(x,labels)
            g.set_ylabel("RMSE gap (MW)");g.set_xlabel(AXIS_NAMES[axis]+" (tested levels)")
            a.grid(alpha=.2);g.grid(alpha=.2)
        note=" | Diagnostic only, not eligible for model ranking" if axis in ("available_training_data","split_seed_diagnostic") else ""
        fig.suptitle(AXIS_NAMES[axis]+note)
        fig.tight_layout();save(fig,out/("axis_"+axis+".png"))


def main():
    rows,es,sources=load_sensitivity()
    ranked=sorted(rows,key=rank)
    histories={r["recipe_id"]:[load_monitor(r,i) for i in range(10)] for r in ranked}
    if OUT.exists():raise FileExistsError("Output already exists; no overwrite")
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sensitivity_figures_",dir=WORK) as tmp:
        out=Path(tmp)/"mlp_sensitivity"
        out.mkdir()
        for i,r in enumerate(ranked,1):
            individual_plots(out,r,histories[r["recipe_id"]])
            print(f"SENS_FIGURE_PROGRESS {i}/28 {r['recipe_id']}",flush=True)
        atlas(out,ranked,histories)
        comparisons(out,rows,es)
        sensitivity_axes(out,rows,es)
        columns=["recipe","architecture","axis","value","anchor","eligible","train_rmse_MW","cv_rmse_MW","cv_sd_MW","gap_MW","best_epoch_median","stop_epoch_mean"]
        with (out/"summary.csv").open("w",newline="") as handle:
            w=csv.writer(handle,lineterminator="\n");w.writerow(columns)
            for r in ranked:
                q=r["sensitivity"]
                w.writerow([r["recipe_id"],r["candidate"]["params"]["hidden_architectures"],
                    q["axis"],value_label(q["value"]),q["anchor"],r["eligible_for_original_cv_ranking"],
                    train(r),r["mean"],r["sd"],r["generalization_gap"],
                    r["best_epochs"]["median"],r["stop_epochs"]["mean"]])
        md=["# Sensitivity loss diagnostics","",
            "All 28 recipes use 280 original, checksummed inner monitor histories. No retraining. Loss is unpenalized predictive MSE (MW²), log scale. Solid lines average all ten folds; dashed lines average only surviving folds. Dots mark per-fold best epochs. Outer CV RMSE and train/CV gap are from separate refits. Asterisk: split/data diagnostics excluded from the original CV ranking.","",
            "## Overview","",
            "- [Loss atlas 1](loss_atlas_01.png) | [2](loss_atlas_02.png) | [3](loss_atlas_03.png)",
            "- [CV ranking](sensitivity_cv_ranking.png) | [RMSE vs gap](sensitivity_gap_vs_rmse.png) | [Epoch distributions](sensitivity_epoch_distribution.png)",
            "- [Reference ES_06](../model_diagnostics/ES_06_curve.png) | [Reference ES_12](../model_diagnostics/ES_12_curve.png)",
            "- [Summary CSV](summary.csv)","", "## One-factor sensitivity (including reference controls)",""]
        md += [f"- [{AXIS_NAMES[axis]}](axis_{axis}.png)" for axis in AXES]
        md += ["","## All 28 sensitivity recipes","","| Recipe | Architecture | Method | Value | CV RMSE (MW) | Gap (MW) | Mean curve | Ten folds |","|---|---|---|---|---:|---:|---|---|"]
        for r in ranked:
            rid=r["recipe_id"];q=r["sensitivity"]
            name=rid if r["eligible_for_original_cv_ranking"] else rid+" (diagnostic)"
            md.append(f'| {name} | {r["candidate"]["params"]["hidden_architectures"]} | {AXIS_NAMES[q["axis"]]} | {value_label(q["value"])} | {r["mean"]:.4f} | {r["generalization_gap"]:.4f} | [PNG]({rid}_curve.png) | [PNG]({rid}_folds.png) |')
        (out/"README.md").write_text("\n".join(md)+"\n")
        pngs=sorted(out.glob("*.png"))
        if len(pngs)!=67:raise ValueError(f"Expected 67 PNGs, got {len(pngs)}")
        manifest={"sources":sources,"new_fits":0,"historical_fits":10680,"sensitivity_recipes":28,
            "monitor_checkpoints":280,"monitor_checksums":{r["recipe_id"]:[f[3] for f in histories[r["recipe_id"]]] for r in ranked},
            "png_count":len(pngs),"matplotlib":matplotlib.__version__,
            "files":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}}
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
        os.rename(out,OUT)
    print("SENS_FIGURES_PASS; 67 PNG; 28 RECIPES; 280 MONITOR HISTORIES; ZERO NEW FITS",flush=True)


if __name__=="__main__":
    main()
