"""Read-only training-pool split diagnostics; never fit a predictive model."""
import numpy as np
from sklearn.neighbors import NearestNeighbors
from model_factory import make_scaler
from mlp_epoch_engine import read_model,model_path
from grid_controller import read_checkpoint
from mlp_sensitivity_engine import partitions
from experiment_control import PreflightError


def distribution(z,edges):
    return {"n":len(z),"mean":z.mean(axis=0).tolist(),"sd":z.std(axis=0).tolist(),
            "min":z.min(axis=0).tolist(),"max":z.max(axis=0).tolist(),
            "bin_proportions":[(np.histogram(z[:,j],bins=e)[0]/len(z)).tolist()
                               for j,e in enumerate(edges)]}


def split_audit(work,pool,anchors):
    X,y,ids=pool
    X=np.asarray(X,dtype=float);y=np.asarray(y,dtype=float);ids=np.asarray(ids)
    z=np.column_stack((X,y))
    unique,inverse,counts=np.unique(X,axis=0,return_inverse=True,return_counts=True)
    conflicts=sum(np.ptp(y[inverse==i])>0 for i in np.flatnonzero(counts>1))
    lookup={v:i for i,v in enumerate(ids.tolist())}
    results=[]
    for outer_seed,inner_seed in [(42,42),(123,42),(42,123)]:
        for fold in range(10):
            candidate={"sensitivity":{"outer_seed":outer_seed,"inner_seed":inner_seed,"fraction":1.}}
            tr,va,opt,mon=partitions(candidate,X,y,fold)
            # All histogram boundaries and scaling derived from optimization rows.
            cuts=[np.unique(np.quantile(z[opt,j],[.2,.4,.6,.8])) for j in range(5)]
            edges=[np.r_[-np.inf,c,np.inf] for c in cuts]
            sets={"optimization":opt,"monitor":mon,"outer_cv":va}
            summaries={k:distribution(z[v],edges) for k,v in sets.items()}
            pairs={}
            for a,b in [("optimization","monitor"),("optimization","outer_cv"),("monitor","outer_cv")]:
                u,v=z[sets[a]],z[sets[b]]
                sd=np.sqrt((u.var(axis=0)+v.var(axis=0))/2)
                dif=u.mean(axis=0)-v.mean(axis=0)
                smd=[float(d/s) if s>0 else (0. if d==0 else None) for d,s in zip(dif,sd)]
                shared=set(inverse[sets[a]])&set(inverse[sets[b]])
                pairs[a+"_vs_"+b]={"standardized_mean_difference":smd,
                    "shared_exact_predictor_groups":len(shared),
                    "bin_proportion_difference":[(np.asarray(p)-np.asarray(q)).tolist()
                        for p,q in zip(summaries[a]["bin_proportions"],summaries[b]["bin_proportions"])]}
            scaler=make_scaler("mean_normalization").fit(X[opt])
            nn=NearestNeighbors(n_neighbors=1).fit(scaler.transform(X[opt]))
            distance={}
            for name,rows in [("monitor",mon),("outer_cv",va)]:
                d=nn.kneighbors(scaler.transform(X[rows]),return_distance=True)[0][:,0]
                distance[name]={"quantiles":np.quantile(d,[0,.01,.05,.5,.95,1]).tolist(),
                                "exact_zero_count":int(np.sum(d==0))}
            old=[]
            if outer_seed==inner_seed==42:
                for anchor in anchors:
                    for stage,rows,score,key,check in [
                        ("monitor",opt,mon,anchor["monitor_fold_keys"][fold],anchor["monitor_model_checksums"][fold]),
                        ("refit",tr,va,anchor["fold_keys"][fold],anchor["model_checksums"][fold])]:
                        rec=read_checkpoint(work/"folds",key)
                        val=read_model(model_path(work/"folds",key),check)
                        if rec["fit_row_ids"]!=ids[rows].tolist() or rec["score_row_ids"]!=ids[score].tolist():
                            raise PreflightError("Historical split row IDs mismatch")
                        s=make_scaler("mean_normalization").fit(X[rows])
                        if not (np.allclose(s.mean_,val["feature_mean"],rtol=1e-12,atol=1e-12)
                                and np.allclose(s.scale_,val["feature_scale"],rtol=1e-12,atol=1e-12)
                                and np.isclose(y[rows].mean(),val["target_mean"])
                                and np.isclose(y[rows].std() or 1.,val["target_scale"])):
                            raise PreflightError("Historical train-only scaler mismatch")
                        old.append({"anchor":anchor["recipe_id"],"stage":stage,"rmse":rec["metrics"]["rmse"]})
            results.append({"outer_seed":outer_seed,"inner_seed":inner_seed,"fold":fold,
                "train_size":len(tr),"quantile_cuts":[c.tolist() for c in cuts],
                "distributions":summaries,"pairwise":pairs,"nearest_optimization_distance":distance,
                "historical_scaler_checks":old})
    return {"scope":"CCPP training pool only","columns":["AT","V","AP","RH","PE"],
            "n":len(X),"duplicate_predictor_groups":int(np.sum(counts>1)),
            "rows_in_duplicate_predictor_groups":int(counts[counts>1].sum()),
            "conflicting_target_groups":int(conflicts),"folds":results,
            "group_time_metadata":"Not assumed; row order not treated as timestamp."}
