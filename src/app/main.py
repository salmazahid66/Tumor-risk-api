import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

MODEL_DIR = Path(os.getenv("MODEL_DIR", "models"))
STATIC_DIR = Path(__file__).parent / "static"


class Measurements(BaseModel):
    """Mean cell-nucleus measurements from a fine needle aspirate image."""
    mean_radius: float = Field(..., gt=0, le=100)
    mean_texture: float = Field(..., gt=0, le=100)
    mean_perimeter: float = Field(..., gt=0, le=500)
    mean_area: float = Field(..., gt=0, le=5000)
    mean_smoothness: float = Field(..., gt=0, le=1)
    mean_compactness: float = Field(..., gt=0, le=1)
    mean_concavity: float = Field(..., ge=0, le=1)
    mean_concave_points: float = Field(..., ge=0, le=1)
    mean_symmetry: float = Field(..., gt=0, le=1)
    mean_fractal_dimension: float = Field(..., gt=0, le=1)


class Prediction(BaseModel):
    probability_malignant: float
    label: str
    risk_level: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path, meta_path = MODEL_DIR / "model.joblib", MODEL_DIR / "meta.json"
    if not model_path.exists():
        raise RuntimeError("Model not found. Run `python -m src.train` first.")
    app.state.model = joblib.load(model_path)
    app.state.meta = json.loads(meta_path.read_text())
    yield


app = FastAPI(
    title="Tumor Risk API",
    description="Educational ML demo: predicts malignant vs benign from cell measurements.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/meta")
def meta():
    return app.state.meta


@app.post("/predict", response_model=Prediction)
def predict(m: Measurements):
    names = [f["name"] for f in app.state.meta["features"]]
    row = pd.DataFrame([m.model_dump()])[names]
    try:
        p = float(app.state.model.predict_proba(row)[0, 1])
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(exc))
    risk = "low" if p < 0.2 else "moderate" if p < 0.6 else "high"
    return Prediction(
        probability_malignant=round(p, 4),
        label="malignant" if p >= 0.5 else "benign",
        risk_level=risk,
    )


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
