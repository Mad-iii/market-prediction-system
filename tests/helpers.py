"""Synthetic hourly data for tests. It is NOT market data: it only has a planted, known pattern."""
import numpy as np
import pandas as pd

from src.models.common import FEATURES


def make_df(n=300, seed=0, signal=True):
    """Rows shaped like data/processed/timeseries.csv. With signal=True the label follows the
    sentiment score of the same row (90% of the time), so a model that learns can beat the baseline."""
    rng = np.random.default_rng(seed)
    close = 5000 + np.cumsum(rng.normal(0, 5, n))
    sentiment = rng.uniform(-1, 1, n)
    df = pd.DataFrame({
        "Open": close + rng.normal(0, 1, n), "High": close + 3, "Low": close - 3, "Close": close,
        "Volume": rng.uniform(1e6, 5e6, n),                       # millions, as in real data
        "positive": rng.integers(0, 6, n), "negative": rng.integers(0, 6, n),
        "neutral": rng.integers(0, 6, n), "sentiment_score": sentiment,
    }, index=pd.date_range("2025-01-01 09:00", periods=n, freq="h"))
    if signal:
        df["direction"] = ((sentiment > 0) ^ (rng.random(n) < 0.1)).astype(int)
    else:
        df["direction"] = rng.integers(0, 2, n)
    assert list(df.columns[:9]) == FEATURES
    return df
