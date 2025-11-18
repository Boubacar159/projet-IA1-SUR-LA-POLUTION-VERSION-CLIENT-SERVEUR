import os
from typing import List, Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from .model_utils import (
        train_models,
        list_models,
        predict,
        MODELS_DIR,
        FEATURE_COLUMNS,
        LABEL_MAP,
        DEFAULT_DATASET_PATH,
    )
except ImportError:
    from model_utils import (
        train_models,
        list_models,
        predict,
        MODELS_DIR,
        FEATURE_COLUMNS,
        LABEL_MAP,
        DEFAULT_DATASET_PATH,
    )

app = FastAPI(title="API Qualité de l'air", version="1.0")

# CORS for local Streamlit
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TrainRequest(BaseModel):
    selected_models: List[str] | None = None
    test_size: float = 0.2
    dataset_path: str | None = None


class PredictRequest(BaseModel):
    model_name: str
    records: List[Dict[str, Any]]


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/models")
async def models():
    return {"models": list_models()}


@app.post("/train")
async def train(req: TrainRequest):
    dataset_path = req.dataset_path or DEFAULT_DATASET_PATH
    if not os.path.isfile(dataset_path):
        raise HTTPException(status_code=400, detail=f"Dataset introuvable: {dataset_path}")
    res = train_models(dataset_path=dataset_path, selected_models=req.selected_models, test_size=req.test_size)
    return res


@app.post("/predict")
async def predict_api(req: PredictRequest):
    try:
        res = predict(req.model_name, req.records)
        return res
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/schema")
async def schema():
    return {
        "features": FEATURE_COLUMNS,
        "labels": LABEL_MAP,
        "models_dir": MODELS_DIR,
        "default_dataset": DEFAULT_DATASET_PATH,
    }

# To run: uvicorn backend.app:app --reload --port 8000
