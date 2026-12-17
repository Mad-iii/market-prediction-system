import json
import os

import pandas as pd
import torch

from src.models.common import (FEATURES, LOOKBACK, METRICS_PATH, MODEL_PATH, SEED, apply_scaler,
                               fit_scaler, majority_baseline, make_windows, save_scaler,
                               split_time_ordered)
from src.models.gru_model import GRUModel
from src.models.lstm_model import LSTMModel
from src.models.rnn_model import RNNModel
from src.models.train import train_model

MIN_ROWS = 20


def main():
    if not os.path.exists("data/processed/timeseries.csv"):
        print("Processed data not found. Run timeseries builder first.")
        return

    df = pd.read_csv("data/processed/timeseries.csv", index_col=0)
    if len(df) < MIN_ROWS:
        print(f"Not enough data to train ({len(df)} rows).")
        return

    X, y = make_windows(df, LOOKBACK)
    X_train, X_val, y_train, y_val = split_time_ordered(X, y)
    if len(X_train) == 0 or len(X_val) == 0:
        print(f"Not enough data for a train/validation split ({len(X)} windows of {LOOKBACK} hours).")
        return

    # Scale with statistics from the training windows only, and keep them for the API.
    scaler = fit_scaler(X_train)
    save_scaler(scaler)
    X_train, X_val = apply_scaler(X_train, scaler), apply_scaler(X_val, scaler)
    X_train, X_val = torch.tensor(X_train), torch.tensor(X_val)
    y_train, y_val = torch.tensor(y_train), torch.tensor(y_val)

    input_size = X_train.shape[2]
    assert input_size == len(FEATURES)
    results = {}
    for name, cls in (("LSTM", LSTMModel), ("GRU", GRUModel), ("RNN", RNNModel)):
        print(f"Training {name}...")
        torch.manual_seed(SEED)                      # same initial weights every run
        model = cls(input_size=input_size)
        results[name] = train_model(model, name, X_train, y_train, X_val, y_val)
        if name == "LSTM":                           # the API serves the LSTM
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)

    baseline = majority_baseline(y_train.numpy(), y_val.numpy())
    served = results["LSTM"]
    latest_metrics = {
        # Real validation numbers for the served LSTM (these used to be hard-coded to 1.0).
        "f1_score": round(served["f1_score"], 4),
        "accuracy": round(served["accuracy"], 4),
        "rmse": round(served["rmse"], 4),            # of predicted P(up) vs the 0/1 outcome
        "baseline_accuracy": round(baseline, 4),     # always predicting the majority class
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "models": {k: {m: round(v, 4) if isinstance(v, float) else v for m, v in r.items()}
                   for k, r in results.items()},
        "last_trained": pd.Timestamp.now().isoformat(),
    }
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(latest_metrics))
    print(f"Validation accuracy {served['accuracy']:.3f} vs majority-class baseline {baseline:.3f} "
          f"on {len(X_val)} windows.")
    print("Models and metrics saved.")


if __name__ == "__main__":
    main()
