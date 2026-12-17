import pandas as pd

from src.timeseries.builder import build_timeseries


def _inputs():
    # Trading bars 09:00-11:00 on Monday, then 09:00-10:00 on Tuesday (overnight gap), with the
    # closes chosen so that every move is known: 100 -> 101 up, 101 -> 99 down,
    # 99 -> 105 up (the overnight move), 105 -> 104 down.
    idx = pd.to_datetime(["2025-01-06 09:00", "2025-01-06 10:00", "2025-01-06 11:00",
                          "2025-01-07 09:00", "2025-01-07 10:00"])
    price = pd.DataFrame({"Open": 0.0, "High": 0.0, "Low": 0.0, "Volume": 1.0,
                          "Close": [100, 101, 99, 105, 104]}, index=idx)
    # news only in some hours; hour 10:00 on Monday has none
    sent = pd.DataFrame({
        "timestamp": ["2025-01-06 09:10", "2025-01-06 11:20", "2025-01-07 09:30", "2025-01-07 10:05"],
        "sentiment": ["positive", "negative", "neutral", "positive"]})
    return price, sent


def test_direction_is_the_next_trading_bar_even_when_hours_have_no_news():
    price, sent = _inputs()
    out = build_timeseries(price, sent)
    by_hour = out["direction"].to_dict()
    # 09:00 Monday: next bar (10:00) closes higher -> 1, although 10:00 has no news row of its own.
    assert by_hour[pd.Timestamp("2025-01-06 09:00")] == 1
    # 11:00 Monday: the next trading bar is 09:00 Tuesday (105 > 99) -> 1
    assert by_hour[pd.Timestamp("2025-01-06 11:00")] == 1
    assert by_hour[pd.Timestamp("2025-01-07 09:00")] == 0       # 105 -> 104


def test_last_bar_has_no_label_and_is_dropped():
    price, sent = _inputs()
    out = build_timeseries(price, sent)
    assert pd.Timestamp("2025-01-07 10:00") not in out.index    # used to be kept with a false "down"
    assert out["direction"].isin([0, 1]).all()


def test_sentiment_counts_and_score():
    price, sent = _inputs()
    row = build_timeseries(price, sent).loc[pd.Timestamp("2025-01-06 09:00")]
    assert (row["positive"], row["negative"], row["neutral"]) == (1, 0, 0)
    assert round(row["sentiment_score"], 3) == 1.0
