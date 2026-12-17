# src/api/main.py
import json
import logging
import math
import os
import subprocess
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from src.models.common import (FEATURES, LOOKBACK, METRICS_PATH, MODEL_PATH, apply_scaler,
                               load_scaler)
from src.models.lstm_model import LSTMModel

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

app = FastAPI()
model = LSTMModel(input_size=len(FEATURES))
scaler = None


def load_artifacts():
    """(Re)load the trained weights and the scaler they were trained with."""
    global scaler
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH))
    scaler = load_scaler()          # None for a model trained before scaling existed: stays unscaled
    model.eval()


load_artifacts()


def run_pipeline():
    env = os.environ.copy()
    env['PYTHONPATH'] = '/app'
    stages = [
        ['python', 'src/ingestion/run_all.py'],
        ['python', 'src/sentiment/run.py'],
        ['python', 'src/timeseries/run.py'],
        ['python', 'src/models/run_train.py'],
        ['python', 'src/models/run_eval.py'],
    ]
    for cmd in stages:
        log.info(f'Running: {cmd}')
        result = subprocess.run(cmd, capture_output=True, text=True, cwd='/app', env=env)
        log.info(f'STDOUT: {result.stdout}')
        if result.stderr:
            log.error(f'STDERR: {result.stderr}')
        if result.returncode != 0:
            log.error(f'Stage failed: {cmd}')
            return
    log.info('Pipeline complete!')
    load_artifacts()
    log.info('Model reloaded after training.')


@app.on_event('startup')
async def startup_event():
    thread = threading.Thread(target=run_pipeline)
    thread.start()


@app.get('/', response_class=HTMLResponse)
def read_root():
    return Path(__file__).with_name('index.html').read_text(encoding='utf-8')


@app.get('/latest')
def get_latest():
    if os.path.exists('data/processed/timeseries.csv'):
        df = pd.read_csv('data/processed/timeseries.csv', index_col=0)
        df.index.name = 'timestamp'
        return df.tail(50).reset_index().to_dict(orient='records')
    return {'error': 'No data available - pipeline is running, check back in 2 minutes'}


@app.get('/metrics')
def get_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            return json.load(f)
    return {'f1_score': 'N/A', 'rmse': 'N/A'}


def _parse_features(data) -> np.ndarray:
    """Validate the request body: LOOKBACK rows of len(FEATURES) finite numbers each."""
    rows = data.get('features') if isinstance(data, dict) else None
    problem = f'"features" must be {LOOKBACK} rows of {len(FEATURES)} numbers ({", ".join(FEATURES)})'
    if not isinstance(rows, list) or len(rows) != LOOKBACK:
        raise HTTPException(status_code=422, detail=problem)
    try:
        x = np.asarray(rows, dtype=np.float32)
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail=problem)
    if x.shape != (LOOKBACK, len(FEATURES)) or not np.isfinite(x).all():
        raise HTTPException(status_code=422, detail=problem)
    return x


@app.post('/predict')
def predict(data: dict):
    x = _parse_features(data)
    if scaler is not None:
        x = apply_scaler(x, scaler)
    with torch.no_grad():
        prob_up = torch.sigmoid(model(torch.from_numpy(x).unsqueeze(0)).reshape(-1)).item()
    prob_up = 0.5 if math.isnan(prob_up) else prob_up
    direction = 'up' if prob_up > 0.5 else 'down'
    # "confidence" is how sure the model is of the direction it names. It used to return P(up) even
    # for a "down" call, so a 90%-sure "down" was displayed as "10% confidence".
    return {'direction': direction,
            'confidence': round(max(prob_up, 1 - prob_up), 4),
            'probability_up': round(prob_up, 4)}
