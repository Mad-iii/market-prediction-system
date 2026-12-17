# src/timeseries/builder.py
import pandas as pd

def build_timeseries(price_df, sentiment_df):
    # sentiment_df must have: timestamp, sentiment (pos/neg/neu)
    sentiment_df["timestamp"] = pd.to_datetime(sentiment_df["timestamp"], format='mixed', utc=True)
    sentiment_df = sentiment_df.set_index("timestamp").tz_convert(None).resample("1h").agg(
        positive=("sentiment", lambda x: (x == "positive").sum()),
        negative=("sentiment", lambda x: (x == "negative").sum()),
        neutral=("sentiment",  lambda x: (x == "neutral").sum()),
    )
    sentiment_df["sentiment_score"] = (
        sentiment_df["positive"] - sentiment_df["negative"]
    ) / (sentiment_df["positive"] + sentiment_df["negative"] + sentiment_df["neutral"] + 1e-9)

    price_df.index = pd.to_datetime(price_df.index, utc=True).tz_convert(None)
    price_df = price_df.resample("1h").last().dropna(subset=["Close"])   # trading hours only

    # Target: did the NEXT trading bar close higher (1) or not (0)?
    # Computed on the full price series, before joining the sentiment: after the inner join the
    # "next row" is the next hour that has news, which can be many hours away. The final bar has
    # no next bar, so it has no label and is dropped (before, NaN > x gave it a false "down").
    next_close = price_df["Close"].shift(-1)
    price_df["direction"] = (next_close > price_df["Close"]).astype(int)
    price_df = price_df[next_close.notna()]

    merged = price_df.join(sentiment_df, how="inner").dropna()
    return merged