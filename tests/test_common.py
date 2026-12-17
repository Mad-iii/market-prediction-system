import numpy as np

from src.models.common import (FEATURES, apply_scaler, fit_scaler, majority_baseline, make_windows,
                               split_time_ordered)
from tests.helpers import make_df


def test_window_label_is_the_direction_of_the_windows_last_row():
    df = make_df(60)
    X, y = make_windows(df, lookback=24)
    assert X.shape == (37, 24, len(FEATURES)) and y.shape == (37,)       # 60 - 24 + 1 windows
    for i in (0, 10, 36):
        assert np.allclose(X[i][-1], df[FEATURES].iloc[i + 23].to_numpy(dtype=np.float32))
        assert y[i] == df["direction"].iloc[i + 23]           # NOT the row after the window


def test_windows_of_a_too_short_series_are_empty():
    X, y = make_windows(make_df(10), lookback=24)
    assert len(X) == 0 and len(y) == 0


def test_split_keeps_time_order():
    X, y = np.arange(10), np.arange(10)
    X_tr, X_va, y_tr, y_va = split_time_ordered(X, y, 0.8)
    assert list(X_tr) == list(range(8)) and list(y_va) == [8, 9]


def test_scaler_uses_training_statistics_and_tames_volume():
    X, _ = make_windows(make_df(200))
    scaler = fit_scaler(X[:100])
    scaled_train = apply_scaler(X[:100], scaler).reshape(-1, len(FEATURES))
    assert np.allclose(scaled_train.mean(axis=0), 0, atol=1e-3)
    assert np.allclose(scaled_train.std(axis=0), 1, atol=1e-3)
    assert X[:, :, FEATURES.index("Volume")].max() > 1e6                   # raw: millions
    assert np.abs(apply_scaler(X, scaler)).max() < 10                      # scaled: comparable to the rest


def test_constant_feature_does_not_divide_by_zero():
    X = np.ones((5, 4, 3), np.float32)
    assert np.isfinite(apply_scaler(X, fit_scaler(X))).all()


def test_majority_baseline():
    assert majority_baseline([1, 1, 0, 1], [1, 0, 1, 1]) == 0.75
    assert majority_baseline([0, 0, 1], [0, 0]) == 1.0
    assert np.isnan(majority_baseline([1], []))
