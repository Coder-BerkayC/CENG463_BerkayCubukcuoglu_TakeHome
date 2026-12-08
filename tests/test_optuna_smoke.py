"""Optuna API compatibility on a synthetic arithmetic objective. Zero estimator fits."""
import pytest

optuna = pytest.importorskip("optuna")


def test_brute_force_sampler_all_combinations_without_pruning():
    sampler = optuna.samplers.BruteForceSampler(seed=42, avoid_premature_stop=True)
    study = optuna.create_study(direction="minimize", sampler=sampler,
                                pruner=optuna.pruners.NopPruner())
    seen = []

    def objective(trial):
        a = trial.suggest_categorical("architecture", ["small", "medium"])
        b = trial.suggest_categorical("activation", ["ReLU", "Tanh", "SiLU"])
        seen.append((a, b))
        return float(len(a) + len(b))

    study.optimize(objective, n_trials=6, show_progress_bar=False)
    assert len(study.trials) == 6
    assert len(set(seen)) == 6
    assert all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
