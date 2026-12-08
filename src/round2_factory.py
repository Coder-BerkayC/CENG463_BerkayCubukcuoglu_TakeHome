"""Round 2 recipes, preserving baseline and round-1 source/provenance."""
import json
from pathlib import Path

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from cv_engine import digest
from model_factory import candidate_plan, make_pipeline, REGRESSION
from refinement_factory import refinement_plan, make_refinement_pipeline
from torch_mlp_adapter import DeterministicTorchMLPRegressor


COUNTS = {"logistic_regression": 8, "gaussian_nb": 7, "knn": 6,
          "decision_tree": 10, "random_forest": 12, "adaboost": 7,
          "gradient_boosting": 10, "ordinary_least_squares": 2,
          "ridge": 4, "lasso": 4, "mlp_regressor": 33}


class Round2MLP(DeterministicTorchMLPRegressor):
    """Same deterministic training implementation; allow approved AdamW decay."""
    def _validate_hyperparameters(self):
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("Weight decay must be finite and nonnegative")
        if self.optimizer != "AdamW" and self.weight_decay != 0:
            raise ValueError("Nonzero decay is only supported by AdamW")
        # Validate all unchanged requirements via a baseline estimator, without
        # mutating this estimator or changing any historical code.
        params = self.get_params(deep=False)
        params["weight_decay"] = 0
        DeterministicTorchMLPRegressor(**params)._validate_hyperparameters()


def parameter_count(architecture):
    widths = [4, *architecture, 1]
    return sum((a+1)*b for a, b in zip(widths[:-1], widths[1:]))


def load_round2(root):
    root = Path(root)
    cfg = json.loads((root / "configs/refinement_round2_proposal.json").read_text())
    if cfg["budget"]["scope_approved"] is not True or cfg["budget"]["active_approved_cap"] is not None:
        raise ValueError("Explicit round-2 scope and uncapped policy required")
    prior = json.loads((root / cfg["baseline"]).read_text())["selected"]
    if {m:len(v) for m,v in cfg["families"].items()} != COUNTS:
        raise ValueError("Unexpected round-2 recipe counts")
    entries = {}
    for family, recipes in cfg["families"].items():
        for recipe in recipes:
            entry = dict(recipe)
            rid = entry.pop("id")
            baseline_id = entry.pop("baseline_id")
            if (entry["model"] != family or baseline_id != prior[family]["candidate_id"]
                    or entry["dataset"] != ("ccpp" if family in REGRESSION else "qsar")
                    or (family,rid) in entries):
                raise ValueError("Unexpected round-2 candidate identity")
            entries[family,rid] = entry
    keys = {digest(c) for c in entries.values()}
    old = {digest(c) for c in candidate_plan(root)+refinement_plan(root)}
    if len(entries) != 103 or len(keys) != 103 or keys & old:
        raise ValueError("Duplicate or incomplete round-2 candidate plan")
    paths = cfg["rules"]["ordered_regularization"]["paths"]
    seen = set()
    for path in paths:
        family = path["family"]
        for rid in path["steps"]:
            key = (family,rid)
            if key not in entries or key in seen or family in REGRESSION:
                raise ValueError("Unexpected or duplicate ordered path candidate")
            seen.add(key)
    shapes = cfg["fixed_neuron_shape_experiment"]["new_shapes"]
    if len(shapes) != 8:
        raise ValueError("Expected eight fixed-neuron shapes")
    for item in shapes:
        c = entries["mlp_regressor",item["id"]]
        arch = c["params"]["hidden_architectures"]
        if (arch != item["architecture"] or sum(arch) != 96
                or parameter_count(arch) != item["parameters"]
                or c["params"] != {**prior["mlp_regressor"]["candidate"]["params"],
                                    "hidden_architectures":arch}):
            raise ValueError("Fixed-neuron control mismatch")
    return cfg, entries


def make_round2_pipeline(candidate, model_specs):
    name = candidate["model"]
    recipe = candidate.get("preprocessing")
    if name == "mlp_regressor":
        if recipe:
            raise ValueError("Unexpected MLP preprocessing")
        base = make_pipeline(candidate, model_specs)
        params = base.named_steps["model"].get_params(deep=False)
        if "epochs" in candidate["params"]:
            if params["optimizer"] != "AdamW":
                raise ValueError("Epoch overrides require AdamW")
            params["epochs"] = candidate["params"]["epochs"]
        return Pipeline([("scale",base.named_steps["scale"]),("model",Round2MLP(**params))])
    if recipe and recipe["kind"] == "polynomial":
        base = make_pipeline(candidate, model_specs)
        return Pipeline([("scale",StandardScaler()),
                         ("poly",PolynomialFeatures(degree=recipe["degree"],
                             include_bias=recipe["include_bias"],
                             interaction_only=recipe["interaction_only"])),
                         ("expanded_scale",StandardScaler()),
                         ("model",base.named_steps["model"])])
    return make_refinement_pipeline(candidate, model_specs)
