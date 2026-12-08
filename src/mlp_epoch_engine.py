"""Training-only nested epoch selection, immutable JSON model artifacts and replay."""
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


def load_epoch_plan(root):
    cfg=json.loads((Path(root)/"configs/mlp_early_stopping_proposal.json").read_text())
    if cfg["approval"]["approved"] is not True:
        raise PreflightError("Epoch study not approved")
    if any(cfg["protocol"][k]!=POLICY[k] for k in ("max_epochs","patience","min_delta_MW2")):
        raise PreflightError("Monitor policy changed")
    entries={}
    for row in cfg["recipes"]:
        c=row["candidate"]
        if (c["dataset"]!="ccpp" or c["model"]!="mlp_regressor"
                or c["params"]["optimizer"]!="AdamW" or "epochs" in c["params"]
                or c["scaler"] not in {"mean_normalization","standardization"}):
            raise PreflightError("Invalid epoch recipe")
        rid=row["recipe_id"]
        if rid in entries:
            raise PreflightError("Duplicate recipe")
        entries[rid]={stage:{**c,"epoch_stage":stage,"epoch_policy":dict(POLICY)}
                      for stage in ("monitor","refit")}
    if len(entries)!=29 or len({digest(c) for v in entries.values() for c in v.values()})!=58:
        raise PreflightError("Expected 29 unique recipes and two stages each")
    return cfg,entries


class StopTracker:
    """Absolute minimum separate from significant-improvement patience."""
    def __init__(self, patience, delta):
        self.patience=patience
        self.delta=delta
        self.best=float("inf")
        self.reference=float("inf")
        self.best_epoch=0
        self.last_significant=0

    def update(self, epoch, loss):
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite monitor loss")
        best=loss<self.best
        if best:
            self.best,self.best_epoch=loss,epoch
        if self.reference-loss>=self.delta:
            self.reference,self.last_significant=loss,epoch
        return best,epoch-self.last_significant>=self.patience


def inner_indices(tr, va):
    opt,monitor=train_test_split(np.asarray(tr),test_size=POLICY["monitor_fraction"],
                                 random_state=POLICY["seed"],shuffle=True)
    if (set(opt)&set(monitor) or set(opt)|set(monitor)!=set(tr)
            or set(tr)&set(va)):
        raise PreflightError("Inner/outer partition overlap")
    return opt,monitor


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
    return Path(checkpoint_dir).parent/"mlp_early_stopping"/"models"/(key+".json")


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
        net=model._make_network(torch)
        net.load_state_dict({k:torch.tensor(v,dtype=torch.float64)
                             for k,v in value["state_dict"].items()},strict=True)
        net.eval()
        z=(np.asarray(X,dtype=np.float64)-np.asarray(value["feature_mean"]))/np.asarray(value["feature_scale"])
        with torch.no_grad():
            pred=net(torch.as_tensor(np.ascontiguousarray(z),dtype=torch.float64)).numpy().reshape(-1)
    return pred*value["target_scale"]+value["target_mean"]


def train_monitor(candidate, model_specs, X, y, opt, monitor, ids, *, emit=print):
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
    vx=torch.as_tensor(np.ascontiguousarray(scaler.transform(X[monitor])),dtype=torch.float64)
    vy=torch.as_tensor(np.ascontiguousarray(((y[monitor]-mean)/sd).reshape(-1,1)),dtype=torch.float64)
    tracker=StopTracker(p["patience"],p["min_delta_MW2"])
    history=[]
    steps=0
    best_state=None
    best_steps=0
    with _TORCH_FIT_LOCK,torch.random.fork_rng(devices=[]):
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(model.seed)
        net=model._make_network(torch)
        optimizer=torch.optim.AdamW(net.parameters(),lr=model.lr,weight_decay=model.weight_decay,
                                    betas=(.9,.999),eps=1e-8,amsgrad=False)
        rng=torch.Generator(device="cpu").manual_seed(model.seed)
        mse=nn.MSELoss(reduction="mean")
        reason="MAX_EPOCHS"
        for epoch in range(1,p["max_epochs"]+1):
            net.train()
            for idx in torch.randperm(len(tx),generator=rng).split(model.batch_size):
                optimizer.zero_grad(set_to_none=True)
                loss=mse(net(tx[idx]),ty[idx])
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite minibatch loss")
                loss.backward()
                optimizer.step()
                steps+=1
            net.eval()
            with torch.no_grad():
                train=float(mse(net(tx),ty).item()*sd**2)
                val=float(mse(net(vx),vy).item()*sd**2)
            if not np.isfinite(train):
                raise FloatingPointError("Nonfinite training loss")
            history.append({"epoch":epoch,"train_mse":train,"monitor_mse":val})
            improved,stop=tracker.update(epoch,val)
            if improved:
                best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                best_steps=steps
            if epoch==1 or epoch%50==0 or stop:
                emit("ES_EPOCH "+canonical({"recipe":digest(candidate)[:12],"epoch":epoch,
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
                  "best_monitor_mse":tracker.best,"optimizer_steps_total":steps,
                  "optimizer_steps_at_best":best_steps,"history":history}


def evaluate_epoch_fold(candidate,model_specs,X,y,row_ids,fold,ledger,checkpoint_dir,
                        *,provenance,partition="train"):
    if partition!="train" or not provenance or candidate["epoch_stage"] not in {"monitor","refit"}:
        raise PreflightError("Training-only epoch study")
    X=np.asarray(X,dtype=np.float64);y=np.asarray(y,dtype=np.float64);ids=np.asarray(row_ids)
    if (X.shape!=(len(y),4) or y.ndim!=1 or ids.ndim!=1 or len(ids)!=len(y)
            or len(set(ids.tolist()))!=len(ids) or not np.isfinite(X).all()
            or not np.isfinite(y).all() or not 0<=fold<10):
        raise PreflightError("Invalid training pool")
    tr,va=folds(X,y,False)[fold]
    opt,monitor=inner_indices(tr,va)
    pool=hashlib.sha256(np.ascontiguousarray(X).tobytes())
    pool.update(canonical({"shape":list(X.shape),"y":y.tolist(),"ids":ids.tolist()}).encode())
    identity={"candidate":candidate,"spec":model_specs[candidate["model"]],
              "provenance":provenance,"pool_digest":pool.hexdigest(),
              "train_ids":ids[tr].tolist(),"cv_ids":ids[va].tolist(),"fold":fold}

    def key_for(ident):
        return fit_key(dataset="ccpp",model="mlp_regressor",scaler=candidate["scaler"],
                       candidate={"identity":digest(ident)},fold=fold)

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
                fixed={**candidate,"params":{**candidate["params"],"epochs":epoch}}
                pipe=make_round2_pipeline(fixed,model_specs)
                pipe.fit(X[tr],y[tr])
                model=pipe.named_steps["model"]
                value=snapshot(model,pipe.named_steps["scale"],candidate,epoch=epoch,
                               training_ids=ids[tr],optimizer_steps=model.optimizer_step_calls_)
                fit_rows,score_rows=tr,va
                loss_history={"best_epoch":epoch,"monitor_key":inner_key,
                    "monitor_checksum":inner["checksum"],
                    "loss_history_MW2":[float(z*model.y_scale_**2) for z in model.loss_curve_]}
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
