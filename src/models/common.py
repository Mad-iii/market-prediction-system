# src/models/common.py
"""Windowing, scaling and evaluation shared by training, evaluation and the API."""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

FEATURES = ["Open", "High", "Low", "Close", "Volume",
            "positive", "negative", "neutral", "sentiment_score"]
LOOKBACK = 24
TRAIN_FRACTION = 0.8
SEED = 42

MODEL_PATH = Path("models/lstm_best.pt")
SCALER_PATH = Path("models/scaler.json")
METRICS_PATH = Path("data/processed/metrics.json")


def make_windows(df, lookback=LOOKBACK):
    """Sliding windows over the hourly rows.

    Window i holds rows i .. i+lookback-1 and its label is `direction` of its LAST row, i.e.
    "does the next bar close higher than this one". That is the question the API answers when it
    is given the latest 24 rows. (The old code used the row *after* the window, which trained the
    model to predict the move one bar further ahead than the API claims.)

    Returns float32 X [n, lookback, n_features] and int64 y [n].
    """
    data = df[FEATURES].to_numpy(dtype=np.float32)
    target = df["direction"].to_numpy(dtype=np.int64)
    n = len(data) - lookback + 1
    if n <= 0:
        return (np.empty((0, lookback, len(FEATURES)), np.float32), np.empty((0,), np.int64))
    index = np.arange(lookback)[None, :] + np.arange(n)[:, None]
    return data[index], target[lookback - 1:lookback - 1 + n].copy()


def split_time_ordered(X, y, train_fraction=TRAIN_FRACTION):
    """Earlier windows train, later windows validate (never shuffled across the split)."""
    split = int(train_fraction * len(X))
    return X[:split], X[split:], y[:split], y[split:]


def fit_scaler(X_train):
    """Per-feature mean/std from the TRAINING windows only. Raw Volume is in the millions next to
    prices in the thousands and sentiment scores in [-1, 1]; unscaled, it dominates the LSTM."""
    flat = X_train.reshape(-1, X_train.shape[-1])
    std = flat.std(axis=0)
    return {"mean": flat.mean(axis=0).tolist(), "std": np.where(std < 1e-8, 1.0, std).tolist()}


def apply_scaler(X, scaler):
    mean = np.asarray(scaler["mean"], dtype=np.float32)
    std = np.asarray(scaler["std"], dtype=np.float32)
    return ((np.asarray(X, dtype=np.float32) - mean) / std).astype(np.float32)


def save_scaler(scaler, path=SCALER_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(scaler))


def load_scaler(path=SCALER_PATH):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def evaluate_model(model, X, y):
    """Accuracy, weighted F1 and the RMSE of the predicted P(up) against the 0/1 outcome."""
    X, y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(y).long()
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(X).reshape(-1)).cpu().numpy()
    pred, truth = (prob > 0.5).astype(int), y.cpu().numpy()
    return {
        "accuracy": float(accuracy_score(truth, pred)),
        "f1_score": float(f1_score(truth, pred, average="weighted", zero_division=0)),
        "rmse": float(np.sqrt(np.mean((prob - truth) ** 2))),
        "n": int(len(truth)),
    }


def majority_baseline(y_train, y_val):
    """Accuracy of always predicting the most common training class: the number to beat."""
    if len(y_val) == 0:
        return float("nan")
    majority = int(np.round(np.mean(y_train)))
    return float(np.mean(np.asarray(y_val) == majority))
