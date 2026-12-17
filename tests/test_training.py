import numpy as np
import pytest
import torch

from src.models.common import (apply_scaler, evaluate_model, fit_scaler, majority_baseline,
                               make_windows, split_time_ordered)
from src.models.lstm_model import LSTMModel
from src.models.train import fit
from tests.helpers import make_df


def _prepared(signal=True, n=300):
    X, y = make_windows(make_df(n, signal=signal))
    X_tr, X_va, y_tr, y_va = split_time_ordered(X, y)
    scaler = fit_scaler(X_tr)
    return apply_scaler(X_tr, scaler), apply_scaler(X_va, scaler), y_tr, y_va


def test_a_last_batch_of_one_row_no_longer_crashes_training():
    X, y = make_windows(make_df(24 + 32))                  # 33 windows -> batches of 32 and 1
    assert len(X) % 32 == 1
    torch.manual_seed(0)
    fit(LSTMModel(input_size=X.shape[2]), X, y, epochs=1)


def test_model_learns_a_planted_signal_and_beats_the_baseline():
    X_tr, X_va, y_tr, y_va = _prepared()
    torch.manual_seed(42)
    model = fit(LSTMModel(input_size=X_tr.shape[2]), X_tr, y_tr, epochs=60)
    metrics = evaluate_model(model, X_va, y_va)
    # The planted signal allows at most ~90%. A 221-window training set overfits (train accuracy ~99%),
    # so validation lands lower; what matters is that it is far above chance and the baseline.
    assert metrics["accuracy"] >= 0.65
    assert metrics["accuracy"] > majority_baseline(y_tr, y_va) + 0.15
    assert metrics["n"] == len(y_va) and 0 <= metrics["rmse"] <= 1


def test_on_pure_noise_the_model_does_not_claim_skill():
    """The reported number must be able to come out unimpressive (it was hard-coded to 1.0)."""
    X_tr, X_va, y_tr, y_va = _prepared(signal=False)
    torch.manual_seed(42)
    metrics = evaluate_model(fit(LSTMModel(input_size=X_tr.shape[2]), X_tr, y_tr, epochs=20), X_va, y_va)
    assert metrics["accuracy"] < 0.75


def test_training_is_reproducible():
    X_tr, X_va, y_tr, _ = _prepared(n=120)
    runs = []
    for _ in range(2):
        torch.manual_seed(1)
        runs.append(fit(LSTMModel(input_size=X_tr.shape[2]), X_tr, y_tr, epochs=3))
    a, b = (evaluate_model(m, X_va, np.zeros(len(X_va), int))["rmse"] for m in runs)
    assert a == pytest.approx(b)
