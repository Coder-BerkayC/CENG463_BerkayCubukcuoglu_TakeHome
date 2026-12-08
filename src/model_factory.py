"""Frozen candidate enumeration and fold-local sklearn pipelines."""
from itertools import product
import json
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler, Normalizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_array, check_is_fitted

from torch_mlp_adapter import DeterministicTorchMLPRegressor

CLASSES = {
    "logistic_regression": LogisticRegression, "gaussian_nb": GaussianNB,
    "knn": KNeighborsClassifier, "dummy_classifier": DummyClassifier,
    "decision_tree": DecisionTreeClassifier, "random_forest": RandomForestClassifier,
    "adaboost": AdaBoostClassifier, "gradient_boosting": GradientBoostingClassifier,
    "ordinary_least_squares": LinearRegression, "ridge": Ridge,
    "lasso": Lasso, "dummy_regressor": DummyRegressor,
    "mlp_regressor": DeterministicTorchMLPRegressor,
}
REGRESSION = {"ordinary_least_squares", "ridge", "lasso", "dummy_regressor", "mlp_regressor"}
SCALERS = ("standardization", "minmax_0_1", "robust_iqr", "maxabs",
           "mean_normalization", "unit_vector_l2")


class MeanNormalizer(TransformerMixin, BaseEstimator):
    """Columnwise (x - training mean) / training range; constants use divisor 1."""
    def fit(self, X, y=None):
        x = check_array(X, dtype=np.float64)
        self.mean_ = x.mean(axis=0)
        span = np.ptp(x, axis=0)
        self.scale_ = np.where(span == 0, 1.0, span)
        self.n_features_in_ = x.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "mean_")
        x = check_array(X, dtype=np.float64)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Feature width mismatch")
        return (x - self.mean_) / self.scale_


def make_scaler(name):
    choices = {"standardization": StandardScaler, "minmax_0_1": MinMaxScaler,
               "robust_iqr": RobustScaler, "maxabs": MaxAbsScaler,
               "mean_normalization": MeanNormalizer, "unit_vector_l2": Normalizer}
    if name == "passthrough":
        return "passthrough"
    return choices[name]()


def combinations(grid):
    keys = list(grid)
    for values in product(*(grid[k] for k in keys)):
        yield dict(zip(keys, values))


def candidate_plan(root):
    """Enumerate approved compatible combinations without invoking any fit."""
    root = Path(root)
    candidates = []
    for batch in range(1, 5):
        cfg = json.loads((root / "configs" / f"search_spaces_batch{batch}.json").read_text())
        for name, spec in cfg["models"].items():
            grid = list(combinations(spec["grid"]))
            if name == "mlp_regressor":
                grid = [dict(common, optimizer=opt, **optparams)
                        for common in grid for opt, optspec in spec["optimizer_grids"].items()
                        for optparams in combinations(optspec["grid"])]
            if len(grid) != spec["configurations"]:
                raise ValueError(f"Configuration mismatch: {name}")
            scalers = ("passthrough",) if name.startswith("dummy_") else SCALERS
            for params in grid:
                for scaler in scalers:
                    candidates.append({"model": name, "scaler": scaler, "params": params,
                                       "dataset": "ccpp" if name in REGRESSION else "qsar"})
    identities = {json.dumps(c, sort_keys=True, allow_nan=False) for c in candidates}
    if len(candidates) != 824 or len(identities) != 824:
        raise ValueError("Frozen candidate count/uniqueness mismatch")
    return candidates


def specs(root):
    result = {}
    for i in range(1, 5):
        result.update(json.loads((Path(root) / "configs" / f"search_spaces_batch{i}.json").read_text())["models"])
    return result


def make_pipeline(candidate, model_specs):
    name = candidate["model"]
    scaler = candidate["scaler"]
    if (name.startswith("dummy_") and scaler != "passthrough"
            or not name.startswith("dummy_") and scaler not in SCALERS):
        raise ValueError("Unexpected main-grid scaler")
    spec = model_specs[name]
    p = dict(spec["fixed"])
    p.update(candidate["params"])
    if name == "logistic_regression":
        p.update(p.pop("solver_regularization"))
        p.update(spec["technical_defaults"])
    elif name == "adaboost":
        depth = p.pop("estimator__max_depth")
        p["estimator"] = DecisionTreeClassifier(max_depth=depth, **spec["base_estimator"]["fixed"])
    elif name in {"knn", "random_forest"}:
        p["n_jobs"] = 1
    elif name == "mlp_regressor":
        opt = p["optimizer"]
        opt_fixed = spec["optimizer_grids"][opt]["fixed"]
        p = {"hidden_architecture": tuple(p["hidden_architectures"]),
             "activation": p["activation"], "optimizer": opt, "lr": p["lr"],
             "input_size": p["input_size"], "seed": p["seed"], "cpu_threads": 4,
             "weight_decay": p.get("weight_decay", 0)}
        if opt == "AdamW":
            p.update(batch_size=candidate["params"]["batch_size"], epochs=opt_fixed["epochs"])
        else:
            p.update({k: opt_fixed[k] for k in ("max_iter", "history_size", "line_search_fn",
                                                "tolerance_grad", "tolerance_change")})
    return Pipeline([("scale", make_scaler(scaler)), ("model", CLASSES[name](**p))])
