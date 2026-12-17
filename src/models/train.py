# src/models/train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.common import evaluate_model


def fit(model, X_train, y_train, epochs=20, lr=0.001, batch_size=32, seed=42):
    """Plain training loop. Returns the model."""
    X_train = torch.as_tensor(X_train, dtype=torch.float32)
    y_train = torch.as_tensor(y_train).float()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size,
                        shuffle=True, generator=generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            # reshape(-1), not squeeze(): a last batch of one row used to give a 0-d tensor and crash
            loss = loss_fn(model(xb).reshape(-1), yb)
            loss.backward()
            optimizer.step()
    return model


def train_model(model, model_name, X_train, y_train, X_val, y_val, epochs=20, lr=0.001):
    """Train, score on the validation windows, log to MLflow. Returns the validation metrics."""
    import mlflow          # imported here so the rest of the package works without MLflow installed
    import mlflow.pytorch

    with mlflow.start_run(run_name=model_name):
        mlflow.log_params({"model": model_name, "epochs": epochs, "lr": lr})
        fit(model, X_train, y_train, epochs=epochs, lr=lr)
        metrics = evaluate_model(model, X_val, y_val)
        mlflow.log_metrics({k: v for k, v in metrics.items() if k != "n"})
        # serialization_format: MLflow 3 changed the default to "pt2", which needs an input_example and
        # made this call fail on a fresh install. "pickle" is the previous default.
        # pip_requirements: otherwise MLflow re-imports the model in a subprocess to infer them.
        mlflow.pytorch.log_model(model, model_name, serialization_format="pickle",
                                 pip_requirements=[f"torch=={torch.__version__.split('+')[0]}"])
        print(f"{model_name} — Accuracy: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f}")
    return metrics
