"""Isolated sensitivity study; preserve historical epoch and CV sources."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from cv_engine import canonical, digest, folds, metrics, publish_json
from experiment_control import PreflightError
from fit_ledger import fit_key
from grid_controller import read_checkpoint
from model_factory import make_scaler
from round2_factory import make_round2_pipeline, parameter_count
from torch_mlp_adapter import _TORCH_FIT_LOCK

POLICY = {"max_epochs":1000,"patience":50,"min_delta_MW2":.001,
          "monitor_fraction":.15,"seed":42}


from collections import OrderedDict
from sklearn.model_selection import KFold
from mlp_epoch_engine import StopTracker, snapshot, read_model
from sklearn.neighbors import NearestNeighbors


def load_sensitivity_plan(root):
    root=Path(root)
    cfg=json.loads((root/"configs/mlp_overfitting_sensitivity_proposal.json").read_text())
    if not cfg["approval"]["approved"]:
        raise PreflightError("Sensitivity scope not approved")
    anchors={r["recipe_id"]:r["candidate"] for r in
             json.loads((root/"configs/mlp_early_stopping_proposal.json").read_text())["recipes"]}
    entries={}
    for experiment in cfg["new_experiments"]:
        axis=experiment["axis"]
        for anchor in experiment["anchors"]:
            for value in experiment["values"]:
                base=anchors[anchor]
                c={**base,"params":dict(base["params"]),"epoch_policy":dict(POLICY),
                   "sensitivity":{"anchor":anchor,"axis":axis,"value":value,
                       "l2_lambda":0.,"dropout":0.,"fraction":1.,
                       "outer_seed":42,"inner_seed":42}}
                q=c["sensitivity"]
                if axis=="explicit_L2":q["l2_lambda"]=value
                elif axis=="dropout":q["dropout"]=value
                elif axis=="AdamW_weight_decay":c["params"]["weight_decay"]=value
                elif axis=="available_training_data":q["fraction"]=value
                elif axis=="split_seed_diagnostic":q.update(value)
                else:raise PreflightError("Unknown sensitivity axis")
                rid=f"SENS_{len(entries)+1:02d}"
                entries[rid]={stage:{**c,"epoch_stage":stage} for stage in ("monitor","refit")}
    if len(entries)!=28 or len({digest(c) for stages in entries.values() for c in stages.values()})!=56:
        raise PreflightError("Expected 28 distinct sensitivity recipes")
    return cfg,entries


def partitions(candidate,X,y,fold):
    q=candidate["sensitivity"]
    tr,va=list(KFold(n_splits=10,shuffle=True,random_state=q["outer_seed"]).split(X))[fold]
    # Nested, identical subsets for both architectures, preserving original
    # fold ordering. No outer scoring rows can enter the subset.
    if q["fraction"]<1:
        perm=np.random.default_rng(42+fold).permutation(tr)
        tr=np.sort(perm[:int(len(tr)*q["fraction"])])
    opt,monitor=train_test_split(tr,test_size=POLICY["monitor_fraction"],
                                 random_state=q["inner_seed"],shuffle=True)
    if set(opt)&set(monitor) or set(opt)|set(monitor)!=set(tr) or set(tr)&set(va):
        raise PreflightError("Sensitivity partition overlap")
    return tr,va,opt,monitor


def identity_for(candidate,model_specs,X,y,ids,fold,provenance):
    tr,va,opt,monitor=partitions(candidate,X,y,fold)
    pool=hashlib.sha256(np.ascontiguousarray(X).tobytes())
    pool.update(canonical({"shape":list(X.shape),"y":y.tolist(),"ids":ids.tolist()}).encode())
    return {"candidate":candidate,"spec":model_specs[candidate["model"]],
            "provenance":provenance,"pool_digest":pool.hexdigest(),
            "train_ids":ids[tr].tolist(),"cv_ids":ids[va].tolist(),"fold":fold}


def key_for(identity):
    c=identity["candidate"]
    return fit_key(dataset="ccpp",model="mlp_regressor",scaler=c["scaler"],
                   candidate={"identity":digest(identity)},fold=identity["fold"])


def build_sensitivity_index(plan,specs,pools,provenance):
    X,y,ids=pools["ccpp"]
    X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=np.float64);ids=np.asarray(ids)
    index={(digest(c),fold):key_for(identity_for(c,specs,X,y,ids,fold,provenance["ccpp"]))
           for c in plan for fold in range(10)}
    if len(index)!=10*len(plan) or len(set(index.values()))!=len(index):
        raise PreflightError("Duplicate sensitivity fit identities")
    return index


def make_network(model,candidate,torch):
    net=model._make_network(torch)
    p=candidate["sensitivity"]["dropout"]
    if p:
        modules=OrderedDict()
        for name,layer in net.named_children():
            modules[name]=layer
            if isinstance(layer,torch.nn.ReLU):
                modules["drop_"+name]=torch.nn.Dropout(p)
        net=torch.nn.Sequential(modules)
    return net


def weight_square(net):
    import torch
    return sum(layer.weight.square().sum() for layer in net.modules()
               if isinstance(layer,torch.nn.Linear))


def snapshot(model, scaler, candidate, *, epoch, training_ids, optimizer_steps):
    state={k:v.detach().cpu().tolist() for k,v in model.model_.state_dict().items()}
    body={"format":1,"candidate":candidate,"epoch":epoch,
          "training_ids_sha256":digest(np.asarray(training_ids).tolist()),
          "feature_mean":scaler.mean_.tolist(),"feature_scale":scaler.scale_.tolist(),
          "target_mean":float(model.y_mean_),"target_scale":float(model.y_scale_),
          "state_dict":state,"optimizer_steps":optimizer_steps,
          "trainable_parameters":sum(p.numel() for p in model.model_.parameters() if p.requires_grad)}
    if body["trainable_parameters"]!=parameter_count(candidate["params"]["hidden_architectures"]):
        raise PreflightError("Parameter count mismatch")
    return {**body,"checksum":digest(body)}


def model_path(checkpoint_dir,key):
    return Path(checkpoint_dir).parent/"mlp_overfitting_sensitivity"/"models"/(key+".json")


def read_model(path, expected_checksum=None):
    value=json.loads(Path(path).read_text())
    body=dict(value)
    check=body.pop("checksum",None)
    if check!=digest(body) or (expected_checksum is not None and check!=expected_checksum):
        raise PreflightError("Model artifact checksum mismatch")
    return value


def predict_snapshot(value, X, model_specs):
    """Inference from persisted weights and scalers only, no fit."""
    import torch
    candidate=value["candidate"]
    model=make_round2_pipeline(candidate,model_specs).named_steps["model"]
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    with _TORCH_FIT_LOCK,torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        net=make_network(model,candidate,torch)
        net.load_state_dict({k:torch.tensor(v,dtype=torch.float64)
                             for k,v in value["state_dict"].items()},strict=True)
        net.eval()
        z=(np.asarray(X,dtype=np.float64)-np.asarray(value["feature_mean"]))/np.asarray(value["feature_scale"])
        with torch.no_grad():
            pred=net(torch.as_tensor(np.ascontiguousarray(z),dtype=torch.float64)).numpy().reshape(-1)
    return pred*value["target_scale"]+value["target_mean"]


def train_monitor(candidate, model_specs, X, y, opt, monitor, ids, *, fixed_epochs=None, emit=print):
    import torch
    from torch import nn
    p=candidate["epoch_policy"]
    model=make_round2_pipeline(candidate,model_specs).named_steps["model"]
    model._validate_hyperparameters()
    scaler=make_scaler(candidate["scaler"]).fit(X[opt])
    mean=float(np.mean(y[opt]))
    sd=float(np.std(y[opt])) or 1.
    tx=torch.as_tensor(np.ascontiguousarray(scaler.transform(X[opt])),dtype=torch.float64)
    ty=torch.as_tensor(np.ascontiguousarray(((y[opt]-mean)/sd).reshape(-1,1)),dtype=torch.float64)
    vx=None if monitor is None else torch.as_tensor(np.ascontiguousarray(scaler.transform(X[monitor])),dtype=torch.float64)
    vy=None if monitor is None else torch.as_tensor(np.ascontiguousarray(((y[monitor]-mean)/sd).reshape(-1,1)),dtype=torch.float64)
    tracker=StopTracker(p["patience"],p["min_delta_MW2"])
    history=[]
    steps=0
    best_state=None
    best_steps=0
    with _TORCH_FIT_LOCK,torch.random.fork_rng(devices=[]):
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(model.seed)
        net=make_network(model,candidate,torch)
        optimizer=torch.optim.AdamW(net.parameters(),lr=model.lr,weight_decay=model.weight_decay,
                                    betas=(.9,.999),eps=1e-8,amsgrad=False)
        rng=torch.Generator(device="cpu").manual_seed(model.seed)
        mse=nn.MSELoss(reduction="mean")
        reason="FIXED_EPOCHS" if fixed_epochs is not None else "MAX_EPOCHS"
        for epoch in range(1,(fixed_epochs if fixed_epochs is not None else p["max_epochs"])+1):
            net.train()
            for idx in torch.randperm(len(tx),generator=rng).split(model.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss=mse(net(tx[idx]),ty[idx])
                if candidate["sensitivity"]["l2_lambda"]:
                    loss=loss+candidate["sensitivity"]["l2_lambda"]*weight_square(net)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite minibatch loss")
                loss.backward()
                optimizer.step()
                steps+=1
            net.eval()
            with torch.no_grad():
                train=float(mse(net(tx),ty).item()*sd**2)
                val=None if monitor is None else float(mse(net(vx),vy).item()*sd**2)
                norm=float(weight_square(net).item())
                penalty=candidate["sensitivity"]["l2_lambda"]*norm
            if not np.isfinite(train):
                raise FloatingPointError("Nonfinite training loss")
            history.append({"epoch":epoch,"train_mse":train,"monitor_mse":val,
                            "weight_squared_norm":norm,"l2_penalty_standardized":penalty,
                            "deterministic_objective_standardized":train/sd**2+penalty})
            if fixed_epochs is not None:
                improved,stop=epoch==fixed_epochs,False
                tracker.best_epoch=epoch
            else:
                improved,stop=tracker.update(epoch,val)
            if improved:
                best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                best_steps=steps
            if epoch==1 or epoch%50==0 or stop:
                emit("SENS_EPOCH "+canonical({"recipe":digest(candidate)[:12],"epoch":epoch,
                      "best_epoch":tracker.best_epoch,"train_mse":train,"monitor_mse":val}))
            if stop:
                reason="PATIENCE"
                break
        net.load_state_dict(best_state)
        net.eval()
        model.model_,model.y_mean_,model.y_scale_=net,mean,sd
    value=snapshot(model,scaler,candidate,epoch=tracker.best_epoch,
                   training_ids=ids[opt],optimizer_steps=best_steps)
    return value,{"best_epoch":tracker.best_epoch,"stop_epoch":epoch,"stop_reason":reason,
                  "best_monitor_mse":None if fixed_epochs is not None else tracker.best,"optimizer_steps_total":steps,
                  "optimizer_steps_at_best":best_steps,"history":history}


def evaluate_sensitivity_fold(candidate,model_specs,X,y,row_ids,fold,ledger,checkpoint_dir,
                        *,provenance,partition="train"):
    if partition!="train" or not provenance or candidate["epoch_stage"] not in {"monitor","refit"}:
        raise PreflightError("Training-only epoch study")
    X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=np.float64);ids=np.asarray(row_ids)
    if (X.shape!=(len(y),4) or y.ndim!=1 or ids.ndim!=1 or len(ids)!=len(y)
            or len(set(ids.tolist()))!=len(ids) or not np.isfinite(X).all()
            or not np.isfinite(y).all() or not 0<=fold<10):
        raise PreflightError("Invalid training pool")
    tr,va,opt,monitor=partitions(candidate,X,y,fold)
    identity=identity_for(candidate,model_specs,X,y,ids,fold,provenance)
    key=key_for(identity)
    path=Path(checkpoint_dir)/(key+".json")
    artifact=model_path(checkpoint_dir,key)
    if ledger.status(key)=="completed":
        row=read_checkpoint(checkpoint_dir,key)
        if row["identity"]!=identity:
            raise PreflightError("Epoch checkpoint identity mismatch")
        read_model(artifact,row["model_checksum"])
        return row
    if ledger.status(key) is not None or path.exists() or artifact.exists():
        raise PreflightError("Unresolved epoch artifact; stop and review")
    stage=candidate["epoch_stage"]
    inner=None
    if stage=="refit":
        inner_identity={**identity,"candidate":{**candidate,"epoch_stage":"monitor"}}
        inner_key=key_for(inner_identity)
        if ledger.status(inner_key)!="completed":
            raise PreflightError("Inner epoch search must complete first")
        inner=read_checkpoint(checkpoint_dir,inner_key)
        if inner["identity"]!=inner_identity:
            raise PreflightError("Monitor identity mismatch")
        read_model(model_path(checkpoint_dir,inner_key),inner["model_checksum"])
    ledger.reserve(key)
    try:
        with threadpool_limits(limits=4):
            start=time.perf_counter()
            if stage=="monitor":
                value,diag=train_monitor(candidate,model_specs,X,y,opt,monitor,ids,
                    emit=lambda line:print(f"fold={fold} "+line,flush=True))
                fit_rows,score_rows=opt,monitor
                loss_history=diag
            else:
                epoch=inner["epoch_diagnostics"]["best_epoch"]
                value,diag=train_monitor(candidate,model_specs,X,y,tr,None,ids,
                    fixed_epochs=epoch,emit=lambda line:print(f"fold={fold} "+line,flush=True))
                fit_rows,score_rows=tr,va
                loss_history={"best_epoch":epoch,"monitor_key":inner_key,
                    "monitor_checksum":inner["checksum"],
                    "history":diag["history"]}
            fit_seconds=time.perf_counter()-start
            # Save fitted state before any scoring; score only by reloading that state.
            publish_json(artifact,value)
            saved=read_model(artifact,value["checksum"])
            pred_train=predict_snapshot(saved,X[fit_rows],model_specs)
            start=time.perf_counter()
            pred=predict_snapshot(saved,X[score_rows],model_specs)
            inference=time.perf_counter()-start
            if not np.isfinite(pred).all() or not np.isfinite(pred_train).all():
                raise FloatingPointError("Nonfinite epoch predictions")
            row={"key":key,"identity":identity,"metrics":metrics(y[score_rows],pred),
                 "train_metrics":metrics(y[fit_rows],pred_train),"actual":y[score_rows].tolist(),
                 "predictions":pred.tolist(),"positive_scores":None,"fit_seconds":fit_seconds,
                 "inference_seconds":inference,"warnings":[],"model_checksum":saved["checksum"],
                 "epoch_diagnostics":loss_history,"trainable_parameters":saved["trainable_parameters"],
                 "weight_squared_norm":float(sum(np.square(v).sum() for k,v in saved["state_dict"].items() if k.endswith(".weight"))),
                 "fit_row_ids":ids[fit_rows].tolist(),"score_row_ids":ids[score_rows].tolist(),
                 "score_scope":"inner_monitor" if stage=="monitor" else "outer_cv"}
            if stage=="monitor" and not np.isclose(row["metrics"]["mse"],diag["best_monitor_mse"],rtol=1e-10,atol=1e-10):
                raise PreflightError("Restored best weights do not reproduce monitor minimum")
            row["checksum"]=digest(row)
            publish_json(path,row)
        ledger.finish(key,success=True)
    except Exception as exc:
        if ledger.status(key)=="reserved":
            ledger.finish(key,success=False,error=str(exc))
        raise
    return row
