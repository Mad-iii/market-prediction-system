# 📈 Market Prediction System

An end-to-end machine learning pipeline that predicts stock market movements by combining **financial time-series data**, **news sentiment**, and **social media signals** — served via a production-ready REST API.

---

## 🧠 How It Works

The system pulls hourly S&P 500 prices and news headlines (RSS), scores the headlines with VADER, trains an LSTM (and a GRU and a plain RNN for comparison) on the combined features, and serves the LSTM's next-hour direction through a FastAPI endpoint.

> The Reddit and Twitter scrapers in `src/ingestion/` are not part of the pipeline: `run_all.py` fetches prices and RSS news only.

```mermaid
flowchart LR
    Y[Hourly S&P 500 prices<br/>yfinance] --> F[Feature building]
    N[News headlines<br/>RSS] --> V[VADER sentiment] --> F
    F --> T[Train LSTM, GRU and RNN<br/>PyTorch]
    T --> E[Compare with always guessing<br/>the commonest direction]
    T --> A[FastAPI<br/>next-hour direction]
    A --> D[Dashboard]
```

---

## 🗂️ Project Structure

```
market-prediction-system/
├── src/
│   ├── ingestion/        # Data collectors (yfinance, feeds, PRAW, Tweepy)
│   ├── sentiment/        # Sentiment scoring pipeline
│   ├── timeseries/       # Feature engineering & preprocessing
│   ├── models/           # LSTM training & evaluation
│   └── api/              # FastAPI app (main.py)
├── dags/                 # Apache Airflow DAGs for scheduling
├── data/
│   ├── raw/              # Ingested data (DVC-tracked)
│   ├── labeled/          # Sentiment-labeled data
│   └── processed/        # Model-ready features
├── models/               # Saved model checkpoints (DVC-tracked)
├── .github/workflows/    # CI/CD pipelines
├── dvc.yaml              # DVC pipeline stages
├── Dockerfile            # Container definition
└── requirements.txt      # Python dependencies
```

---

## ⚙️ ML Pipeline (DVC)

The pipeline is fully reproducible via [DVC](https://dvc.org/):

| Stage | Script | Description |
|---|---|---|
| `ingest` | `src/ingestion/run_all.py` | Fetch stock prices and news headlines |
| `sentiment` | `src/sentiment/run.py` | Score each item with VADER & Transformers |
| `timeseries` | `src/timeseries/run.py` | Engineer lag features, rolling stats |
| `train` | `src/models/run_train.py` | Scale features, train LSTM, GRU and RNN → saves `models/lstm_best.pt`, `models/scaler.json` and real validation metrics |
| `evaluate` | `src/models/run_eval.py` | Score the saved LSTM on the held-out (latest 20%) windows |

Run the full pipeline with:

```bash
dvc repro
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Docker (optional, recommended)

### Local Setup

```bash
git clone https://github.com/Mad-iii/market-prediction-system.git
cd market-prediction-system

pip install -r requirements.txt

# Copy and configure environment variables
cp .env.example .env   # add your API keys

# Run the full DVC pipeline
dvc repro

# Start the API server
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker build -t market-prediction-system .
docker run -p 7860:7860 --env-file .env market-prediction-system
```

The API will be available at `http://localhost:7860`.

---

## 🔑 Environment Variables

Create a `.env` file with the following keys:

```env
# Reddit API (PRAW)
REDDIT_CLIENT_ID=
REDDIT_CLIENT_SECRET=
REDDIT_USER_AGENT=

# Twitter/X API (Tweepy)
TWITTER_BEARER_TOKEN=

# MLflow tracking (optional)
MLFLOW_TRACKING_URI=
```

---

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| Data Ingestion | `yfinance`, `feedparser`, `praw`, `tweepy` |
| NLP / Sentiment | `transformers`, `vaderSentiment` |
| ML / Deep Learning | `PyTorch`, `scikit-learn`, `numpy`, `pandas` |
| Experiment Tracking | `MLflow` |
| Data Versioning | `DVC` (S3 remote) |
| Orchestration | `Apache Airflow` |
| API | `FastAPI`, `uvicorn` |
| Containerization | `Docker` |
| CI/CD | `GitHub Actions` |

---

## 📊 Model

The served model is a **Long Short-Term Memory (LSTM)** network. It sees the last 24 hourly bars (OHLCV plus hourly news-sentiment counts and a score, 9 features, standardised with statistics from the training windows) and predicts whether the **next** trading bar closes higher. A GRU and an RNN are trained alongside it for comparison; all three are logged to MLflow.

### Reading the metrics

`/metrics` and the dashboard show the LSTM's accuracy and F1 on the latest 20% of windows, **next to the
accuracy of always guessing the commonest direction, and the number of windows measured (`n_val`)**.
With one month of hourly bars joined to a few days of headlines the validation set is a few dozen
windows at most, so differences of ten points are within noise. Treat a result as meaningful only if it
clearly beats that baseline. (The dashboard used to show a hard-coded F1 of 1.0.)

`/predict` returns `direction`, `confidence` (how sure the model is of the direction it names) and
`probability_up`.

Experiment tracking and model versioning are handled via **MLflow** and **DVC**.

---

## 🧪 Testing

```bash
pip install pytest httpx fastapi pandas numpy scikit-learn torch
PYTHONPATH=. pytest
```

The tests use synthetic data with a planted pattern (see `tests/helpers.py`), not market data.

---

## 📄 License

MIT. See [LICENSE](LICENSE).
