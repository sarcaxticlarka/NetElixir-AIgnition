import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import pickle
import json
import time
import threading
import requests
import pandas as pd
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, Optional, List

from preprocess import load_and_preprocess_all
from predict import generate_forecasts
from llm_insights import generate_ai_insights
from optimizer import optimize_channel_budgets
from models import AdvancedForecastingModel, SpendRevenueModel

# Render's free/starter web services spin down after ~15 minutes with no inbound
# HTTP traffic. Render auto-injects RENDER_EXTERNAL_URL on every deploy, so when
# present we self-ping our own public /api/health endpoint on a loop to keep the
# instance warm. This is a no-op locally (the env var won't be set).
def _keep_alive_loop():
    base_url = os.environ.get("RENDER_EXTERNAL_URL")
    interval_seconds = int(os.environ.get("KEEP_ALIVE_INTERVAL_SECONDS", "600"))  # 10 min
    health_url = f"{base_url.rstrip('/')}/api/health"
    while True:
        time.sleep(interval_seconds)
        try:
            requests.get(health_url, timeout=10)
        except Exception:
            pass  # transient network errors shouldn't kill the loop

@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("RENDER_EXTERNAL_URL"):
        threading.Thread(target=_keep_alive_loop, daemon=True).start()
    yield

app = FastAPI(title="NetElixir AIgnition Forecasting Utility API", lifespan=lifespan)

# Enable CORS for frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "dataset"))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "pickle", "model.pkl"))

def get_pipeline():
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=500, detail="Model pipeline not trained. Please run training script first.")
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

class BudgetOverrideRequest(BaseModel):
    budgets: Dict[str, float]
    period: Optional[int] = None

class OptimizeRequest(BaseModel):
    total_budget: float
    period: int

@app.get("/api/health")
def health():
    return {"status": "healthy"}

@app.get("/api/metadata")
def get_metadata():
    try:
        pipeline = get_pipeline()
        history = pipeline['history']
        report = pipeline['report']
        
        campaigns = []
        for cid, meta in history['campaign_metadata'].items():
            campaigns.append({
                "id": cid,
                "name": meta["name"],
                "type": meta["type"],
                "channel": meta["channel"],
                "default_30d_spend": history['last_30d_avg_spend'].get(f"camp_{cid}", 0.0) * 30.0
            })
            
        channels = []
        for chan in ['google', 'meta', 'bing']:
            channels.append({
                "name": chan,
                "default_30d_spend": history['last_30d_avg_spend'].get(f"channel_{chan}", 0.0) * 30.0
            })
            
        types = []
        for key in pipeline['models']['campaign_type'].keys():
            c_name, t_name = key.split('_', 1)
            types.append({
                "key": key,
                "channel": c_name,
                "type": t_name,
                "default_30d_spend": history['last_30d_avg_spend'].get(f"type_{key}", 0.0) * 30.0
            })
            
        return {
            "campaigns": campaigns,
            "channels": channels,
            "campaign_types": types,
            "data_report": report
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/forecast")
def run_forecast(request: Optional[BudgetOverrideRequest] = None):
    try:
        pipeline = get_pipeline()
        clean_df, _ = load_and_preprocess_all(DATA_DIR)
        
        override = None
        if request and request.budgets:
            override = request.budgets
        periods = [request.period] if request and request.period else None

        forecast_df = generate_forecasts(pipeline, clean_df, override, periods=periods)
        return forecast_df.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/optimize")
def run_optimization(request: OptimizeRequest):
    """
    Finds the revenue-maximizing channel budget allocations.
    """
    try:
        pipeline = get_pipeline()
        clean_df, _ = load_and_preprocess_all(DATA_DIR)
        opt_budgets = optimize_channel_budgets(pipeline, clean_df, request.period, request.total_budget)
        return opt_budgets
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/explain")
def get_explainability():
    """
    Returns feature importances for explaining forecast drivers.
    """
    try:
        pipeline = get_pipeline()
        return pipeline.get('feature_importances', {})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/insights")
def run_insights(request: Optional[BudgetOverrideRequest] = None):
    try:
        pipeline = get_pipeline()
        clean_df, report = load_and_preprocess_all(DATA_DIR)
        
        override = None
        if request and request.budgets:
            override = request.budgets

        # Insights only ever reads 'channel' and 'aggregate' level rows, so skip the
        # much more expensive per-campaign / per-campaign-type computation entirely.
        channel_df = generate_forecasts(pipeline, clean_df, override, target_level='channel')
        agg_df = generate_forecasts(pipeline, clean_df, override, target_level='aggregate')
        forecast_df = pd.concat([channel_df, agg_df], ignore_index=True)

        summary = {}
        for p in [30, 60, 90]:
            p_df = forecast_df[forecast_df['forecast_period'] == p]
            agg_row = p_df[(p_df['level'] == 'aggregate') & (p_df['target_name'] == 'blended')]
            if not agg_row.empty:
                summary[f"blended_revenue_{p}d"] = float(agg_row['expected_revenue'].iloc[0])
                summary[f"blended_roas_{p}d"] = float(agg_row['expected_roas'].iloc[0])
                summary[f"blended_spend_{p}d"] = float(agg_row['spend'].iloc[0])
                
            for chan in ['google', 'meta', 'bing']:
                chan_row = p_df[(p_df['level'] == 'channel') & (p_df['target_name'] == chan)]
                if not chan_row.empty:
                    summary[f"{chan}_revenue_{p}d"] = float(chan_row['expected_revenue'].iloc[0])
                    summary[f"{chan}_roas_{p}d"] = float(chan_row['expected_roas'].iloc[0])
                    
        insights_text = generate_ai_insights(report, summary, override)
        return {"insights": insights_text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Host built React app from dist
dist_path = os.path.join(BASE_DIR, "frontend", "dist")
if os.path.exists(dist_path):
    app.mount("/", StaticFiles(directory=dist_path, html=True), name="frontend")
else:
    @app.get("/")
    def index():
        return {"message": "Welcome to NetElixir Forecasting API."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
