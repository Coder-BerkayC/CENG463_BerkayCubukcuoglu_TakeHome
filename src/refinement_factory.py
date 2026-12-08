"""Approved fixed follow-up recipes; original model_factory stays unchanged."""
import json
from pathlib import Path
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer, StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted
from model_factory import make_pipeline, candidate_plan
from cv_engine import digest

COUNTS = {"logistic_regression": 11, "gaussian_nb": 6, "knn": 1,
          "decision_tree": 7, "random_forest": 7, "adaboost": 6, "gradient_boosting": 7}


class SafeYeoJohnson(TransformerMixin, BaseEstimator):
    """Fit only nonconstant training columns; constant columns output zero."""
    def fit(self, X, y=None):
        x = check_array(X, dtype=np.float64)
        self.n_features_in_ = x.shape[1]
        self.keep_ = np.ptp(x, axis=0) > 0
        self.transformer_ = None
        if self.keep_.any():
            self.transformer_ = PowerTransformer(method="yeo-johnson", standardize=True)
            self.transformer_.fit(x[:, self.keep_])
        return self

    def transform(self, X):
        check_is_fitted(self, "keep_")
        x = check_array(X, dtype=np.float64)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature width mismatch")
        out = np.zeros_like(x)
        if self.transformer_ is not None:
            out[:, self.keep_] = self.transformer_.transform(x[:, self.keep_])
        return out


class ClassCorrelationFilter(TransformerMixin, BaseEstimator):
    """Greedy original-order filter on within-class training Pearson correlations."""
    def __init__(self, threshold=.85):
        self.threshold = threshold

    def fit(self, X, y):
        x = check_array(X, dtype=np.float64)
        y = np.asarray(y)
        if len(y) != len(x) or set(y.tolist()) != {"NRB", "RB"}:
            raise ValueError("Expected binary training labels")
        self.n_features_in_ = x.shape[1]
        corrs = []
        for label in ("NRB", "RB"):
            z = x[y == label]
            z = z - z.mean(axis=0)
            norms = np.sqrt(np.sum(z*z, axis=0))
            denom = norms[:, None] * norms[None, :]
            corr = np.divide(z.T @ z, denom, out=np.zeros_like(denom), where=denom > 0)
            corrs.append(np.abs(corr))
        strong = np.maximum(*corrs)
        keep = []
        for j in range(x.shape[1]):
            if not any(strong[i, j] > self.threshold for i in keep):
                keep.append(j)
        self.keep_ = np.asarray(keep, dtype=int)
        return self

    def transform(self, X):
        check_is_fitted(self, "keep_")
        x = check_array(X, dtype=np.float64)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature width mismatch")
        return x[:, self.keep_]


def refinement_plan(root):
    root = Path(root)
    cfg = json.loads((root / "configs/refinement_round1_proposal.json").read_text())
    if cfg["budget"]["approved"] is not True:
        raise ValueError("Refinement scope has not been approved")
    baseline = json.loads((root / cfg["baseline"]).read_text())["selected"]
    if {m: len(v) for m, v in cfg["families"].items()} != COUNTS:
        raise ValueError("Unexpected refinement counts")
    result = []
    for family, entries in cfg["families"].items():
        for entry in entries:
            if entry["model"] != family or entry["baseline_id"] != baseline[family]["candidate_id"]:
                raise ValueError("Incorrect family baseline")
            c = {"dataset": "qsar", "model": family, "scaler": entry["scaler"],
                 "params": entry["params"]}
            if "preprocessing" in entry:
                c["preprocessing"] = entry["preprocessing"]
            result.append(c)
    keys = {digest(c) for c in result}
    if len(result) != 45 or len(keys) != 45 or keys & {digest(c) for c in candidate_plan(root)}:
        raise ValueError("Refinement duplicate/count mismatch")
    return result


def make_refinement_pipeline(candidate, model_specs):
    base = make_pipeline(candidate, model_specs)
    recipe = candidate.get("preprocessing")
    if not recipe:
        return base
    kind = recipe["kind"]
    if kind == "polynomial":
        return Pipeline([("scale", StandardScaler()),
                         ("poly", PolynomialFeatures(degree=2, include_bias=False,
                                                     interaction_only=False)),
                         ("expanded_scale", StandardScaler()),
                         ("model", base.named_steps["model"])])
    if kind == "yeo_johnson":
        return Pipeline([("power", SafeYeoJohnson()), ("model", base.named_steps["model"])])
    if kind == "class_conditional_pearson_filter":
        return Pipeline([("filter", ClassCorrelationFilter(recipe["threshold"])), *base.steps])
    raise ValueError("Unknown refinement transform")
