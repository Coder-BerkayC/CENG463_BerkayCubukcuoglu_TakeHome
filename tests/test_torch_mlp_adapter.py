"""Synthetic-only adapter checks: do not import actual QSAR or CCPP data."""
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("sklearn")
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
from torch_mlp_adapter import DeterministicTorchMLPRegressor as MLP


def synthetic(n=24):
    rng = np.random.default_rng(7)
    x = rng.normal(size=(n, 4))
    y = 42 + 10 * x[:, 0] - 2 * x[:, 1]
    return x, y


def test_compatible_sklearn_clone_and_train_only_target_scaling():
    x, y = synthetic()
    est = MLP(epochs=4, hidden_architecture=(8,), batch_size=8)
    duplicate = clone(est)
    assert duplicate.get_params()["activation"] == "ReLU"
    assert not hasattr(duplicate, "model_")
    assert est.fit(x, y) is est
    assert np.isclose(est.y_mean_, y.mean())
    assert np.isclose(est.y_scale_, y.std(ddof=0))
    assert est.n_features_in_ == 4 and est.device_ == "cpu"
    assert len(est.loss_curve_) == 4
    assert np.all(np.isfinite(est.predict(x[:3])))
    assert clone(est).get_params()["seed"] == 42


@pytest.mark.parametrize("activation", ["ReLU", "Tanh", "Sigmoid", "SiLU"])
def test_all_approved_activations(activation):
    x, y = synthetic(12)
    model = MLP(hidden_architecture=(6,), activation=activation,
                epochs=2, batch_size=4)
    model.fit(x, y)
    assert model.predict(x[:2]).shape == (2,)
    assert all(np.isfinite(z) for z in model.loss_curve_)


def test_deterministic_refit_and_fresh_initialization():
    x, y = synthetic()
    a = MLP(hidden_architecture=(8, 4), epochs=5, batch_size=6)
    b = clone(a)
    a.fit(x, y)
    b.fit(x, y)
    np.testing.assert_allclose(a.predict(x), b.predict(x), rtol=0, atol=1e-12)
    np.testing.assert_allclose(a.loss_curve_, b.loss_curve_, rtol=0, atol=1e-12)
    assert a.model_ is not b.model_


def test_lbfgs_one_step_and_closure_accounting():
    x, y = synthetic(16)
    model = MLP(optimizer="LBFGS", lr=0.5, max_iter=8,
                hidden_architecture=(8,))
    model.fit(x, y)
    assert model.optimizer_step_calls_ == 1
    assert model.closure_evaluations_ >= 1
    assert model.closure_evaluations_ == len(model.loss_curve_)
    assert np.all(np.isfinite(model.predict(x[:3])))


def test_train_only_external_scaler_in_pipeline():
    x, y = synthetic(28)
    pipeline = Pipeline([("scaler", StandardScaler()),
                         ("mlp", MLP(epochs=3, batch_size=7))])
    pipeline.fit(x[:20], y[:20])
    np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, x[:20].mean(axis=0))
    assert np.isclose(pipeline.named_steps["mlp"].y_mean_, y[:20].mean())
    assert pipeline.predict(x[20:]).shape == (8,)


@pytest.mark.parametrize("change", [
    {"activation": "ELU"}, {"seed": 9}, {"cpu_threads": 8},
    {"input_size": 5}, {"weight_decay": 0.1}, {"optimizer": "SGD"},
    {"lr": -0.1}, {"hidden_architecture": (-1,)},
    {"optimizer": "LBFGS", "line_search_fn": None},
])
def test_reject_unapproved_configuration(change):
    x, y = synthetic(12)
    with pytest.raises(ValueError):
        MLP(epochs=2, **change).fit(x, y)


def test_reject_nonfinite_and_wrong_width():
    x, y = synthetic(12)
    with pytest.raises(ValueError):
        MLP(epochs=2).fit(x[:, :3], y)
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        MLP(epochs=2).fit(x, y)


def test_predict_before_fit_fails():
    x, _ = synthetic(12)
    with pytest.raises(Exception):
        MLP(epochs=2).predict(x)
