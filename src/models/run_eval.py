import os

import pandas as pd
import torch

from src.models.common import (LOOKBACK, MODEL_PATH, apply_scaler, evaluate_model, load_scaler,
                               majority_baseline, make_windows, split_time_ordered)
from src.models.lstm_model import LSTMModel


def main():
    if not os.path.exists("data/processed/timeseries.csv"):
        print("Data not found.")
        return
    if not MODEL_PATH.exists():
        print("No trained model found. Run training first.")
        return

    df = pd.read_csv("data/processed/timeseries.csv", index_col=0)
    X, y = make_windows(df, LOOKBACK)
    X_train, X_val, y_train, y_val = split_time_ordered(X, y)
    if len(X_val) == 0:
        print("Not enough data for a held-out set.")
        return

    scaler = load_scaler()
    if scaler is not None:
        X_val = apply_scaler(X_val, scaler)

    model = LSTMModel(input_size=X.shape[2])
    model.load_state_dict(torch.load(MODEL_PATH))
    metrics = evaluate_model(model, X_val, y_val)
    metrics["baseline_accuracy"] = majority_baseline(y_train, y_val)
    print(f"Evaluation Metrics (held-out windows): {metrics}")
    return metrics


if __name__ == "__main__":
    main()
