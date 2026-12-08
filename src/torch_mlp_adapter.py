"""CPU-only deterministic PyTorch regressor with a scikit-learn interface.

Student-approved CENG 463 take-home implementation assistance.
The adapter fits on its supplied training rows only. It never reads a test set.
Feature transforms belong in a fold-local external sklearn Pipeline.
Target standardization is learned only from y passed to fit().
"""
from __future__ import annotations

from contextlib import nullcontext
from threading import RLock

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

# PyTorch is deliberately imported only when the estimator is used.
# A lock around initialization and training prevents concurrent adapters
# from changing the process-wide Torch RNG and threading configuration.
_TORCH_FIT_LOCK = RLock()


class DeterministicTorchMLPRegressor(RegressorMixin, BaseEstimator):
    """Student-approved float64 MLP regressor. No GPU, dropout or early stopping.

    One fit() = one outer estimator fit for accounting purposes. AdamW uses
    fixed-count minibatch epochs. LBFGS performs exactly one optimizer.step
    with a closure, which the optimizer may evaluate repeatedly.
    """

    def __init__(
        self,
        hidden_architecture=(16,),
        activation="ReLU",
        optimizer="AdamW",
        lr=0.001,
        weight_decay=0.0,
        batch_size=64,
        epochs=300,
        max_iter=200,
        history_size=100,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        input_size=4,
        seed=42,
        cpu_threads=4,
    ):
        self.hidden_architecture = hidden_architecture
        self.activation = activation
        self.optimizer = optimizer
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.max_iter = max_iter
        self.history_size = history_size
        self.line_search_fn = line_search_fn
        self.tolerance_grad = tolerance_grad
        self.tolerance_change = tolerance_change
        self.input_size = input_size
        self.seed = seed
        self.cpu_threads = cpu_threads

    def _validate_hyperparameters(self):
        if self.activation not in {"ReLU", "Tanh", "Sigmoid", "SiLU"}:
            raise ValueError("Unsupported activation")
        if self.optimizer not in {"AdamW", "LBFGS"}:
            raise ValueError("Unsupported optimizer")
        dims = self.hidden_architecture
        if not isinstance(dims, (tuple, list)) or not dims or any(
            not isinstance(d, int) or isinstance(d, bool) or d < 1 for d in dims
        ):
            raise ValueError("hidden_architecture must be positive integer sizes")
        if not isinstance(self.input_size, int) or self.input_size != 4:
            raise ValueError("Approved CCPP input_size must be 4")
        if self.seed != 42 or self.cpu_threads != 4:
            raise ValueError("Approved seed=42 and cpu_threads=4 cannot be changed")
        if not np.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("Learning rate must be positive and finite")
        if not np.isfinite(self.weight_decay) or self.weight_decay != 0:
            raise ValueError("Approved weight_decay must equal zero")
        if self.optimizer == "AdamW":
            if not isinstance(self.epochs, int) or self.epochs < 1:
                raise ValueError("AdamW epochs must be positive")
            if not isinstance(self.batch_size, int) or self.batch_size < 1:
                raise ValueError("AdamW batch_size must be positive")
        else:
            if not isinstance(self.max_iter, int) or self.max_iter < 1:
                raise ValueError("LBFGS max_iter must be positive")
            if not isinstance(self.history_size, int) or self.history_size < 1:
                raise ValueError("LBFGS history_size must be positive")
            if self.line_search_fn != "strong_wolfe":
                raise ValueError("Approved LBFGS line search must be strong_wolfe")
            if self.batch_size != 64:  # unused placeholder for sklearn cloning
                raise ValueError("LBFGS uses full batch; do not tune minibatch size")

    def _make_network(self, torch):
        from torch import nn

        activations = {
            "ReLU": nn.ReLU,
            "Tanh": nn.Tanh,
            "Sigmoid": nn.Sigmoid,
            "SiLU": nn.SiLU,
        }
        modules = []
        width = self.input_size
        hidden_layers = []
        for next_width in self.hidden_architecture:
            layer = nn.Linear(width, next_width, bias=True, dtype=torch.float64, device="cpu")
            modules.extend([layer, activations[self.activation]()])
            hidden_layers.append(layer)
            width = next_width
        output_layer = nn.Linear(width, 1, bias=True, dtype=torch.float64, device="cpu")
        modules.append(output_layer)
        network = nn.Sequential(*modules)
        for layer in hidden_layers:
            if self.activation == "ReLU":
                nn.init.kaiming_uniform_(layer.weight, mode="fan_in", nonlinearity="relu")
            else:
                gain = 5.0 / 3.0 if self.activation == "Tanh" else 1.0
                # SiLU gain=1 is an explicitly approved convention, not a proof
                # of optimal variance propagation for the SiLU nonlinearity.
                nn.init.xavier_uniform_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)
        nn.init.xavier_uniform_(output_layer.weight, gain=1.0)
        nn.init.zeros_(output_layer.bias)
        return network

    def fit(self, X, y):
        """Fit on supplied training rows; no validation/test access or stopping."""
        self._validate_hyperparameters()
        x, target = check_X_y(X, y, dtype=np.float64, y_numeric=True,
                              ensure_2d=True, multi_output=False)
        if x.shape[1] != self.input_size:
            raise ValueError(f"Expected {self.input_size} training features")
        if len(x) < 2:
            raise ValueError("At least two training examples are required")

        import torch
        from torch import nn

        with _TORCH_FIT_LOCK:
            torch.set_num_threads(self.cpu_threads)
            torch.use_deterministic_algorithms(True)
            # Context restores the user's process RNG state after this fit.
            # Lock avoids concurrent project MLP adapters sharing the RNG.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                model = self._make_network(torch)
                mean = float(np.mean(target))
                sd = float(np.std(target, ddof=0))
                sd = sd if sd > 0.0 else 1.0
                tx = torch.as_tensor(np.ascontiguousarray(x), device="cpu", dtype=torch.float64)
                ty = torch.as_tensor(np.ascontiguousarray(((target - mean) / sd).reshape(-1, 1)),
                                     device="cpu", dtype=torch.float64)
                mse = nn.MSELoss(reduction="mean")
                history = []
                closure_evals = 0
                step_calls = 0
                model.train()
                if self.optimizer == "AdamW":
                    opt = torch.optim.AdamW(
                        model.parameters(), lr=self.lr, weight_decay=self.weight_decay,
                        betas=(0.9, 0.999), eps=1e-8, amsgrad=False,
                    )
                    rng = torch.Generator(device="cpu").manual_seed(self.seed)
                    for _ in range(self.epochs):
                        perm = torch.randperm(len(tx), generator=rng)
                        for idx in perm.split(self.batch_size):
                            opt.zero_grad(set_to_none=True)
                            loss = mse(model(tx[idx]), ty[idx])
                            if not torch.isfinite(loss):
                                raise FloatingPointError("Nonfinite training loss")
                            loss.backward()
                            opt.step()
                            step_calls += 1
                        with torch.no_grad():
                            full_loss = mse(model(tx), ty).item()
                        if not np.isfinite(full_loss):
                            raise FloatingPointError("Nonfinite epoch loss")
                        history.append(float(full_loss))
                else:
                    opt = torch.optim.LBFGS(
                        model.parameters(), lr=self.lr, max_iter=self.max_iter,
                        history_size=self.history_size, line_search_fn=self.line_search_fn,
                        tolerance_grad=self.tolerance_grad,
                        tolerance_change=self.tolerance_change,
                        max_eval=None,
                    )

                    def closure():
                        nonlocal closure_evals
                        opt.zero_grad(set_to_none=True)
                        loss = mse(model(tx), ty)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("Nonfinite LBFGS closure loss")
                        loss.backward()
                        closure_evals += 1
                        history.append(float(loss.detach().item()))
                        return loss

                    opt.step(closure)
                    step_calls = 1
                model.eval()
                with torch.no_grad():
                    last_loss = float(mse(model(tx), ty).item())
                if not np.isfinite(last_loss):
                    raise FloatingPointError("Nonfinite final training loss")

        # Commit estimator fitted state only after all checks and training succeed.
        self.model_ = model
        self.n_features_in_ = x.shape[1]
        self.y_mean_ = mean
        self.y_scale_ = sd
        self.loss_curve_ = history
        self.final_train_loss_standardized_ = last_loss
        self.optimizer_step_calls_ = step_calls
        self.closure_evaluations_ = closure_evals
        self.device_ = "cpu"
        self.dtype_ = "float64"
        return self

    def predict(self, X):
        check_is_fitted(self, "model_")
        x = check_array(X, dtype=np.float64, ensure_2d=True)
        if x.shape[1] != self.n_features_in_:
            raise ValueError("Prediction feature width mismatch")
        import torch
        with torch.no_grad():
            pred = self.model_(torch.as_tensor(np.ascontiguousarray(x),
                                                dtype=torch.float64, device="cpu"))
        return pred.detach().numpy().reshape(-1) * self.y_scale_ + self.y_mean_
