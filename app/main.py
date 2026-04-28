from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from sklearn.pipeline import Pipeline

try:
    from app.model_utils import (
        ArtifactLoadError,
        ensure_model_artifacts_exist,
        get_model_version,
        load_trained_model,
    )
    from app.schemas import PredictionRequest, PredictionResponse
except ModuleNotFoundError:
    from model_utils import (  # type: ignore
        ArtifactLoadError,
        ensure_model_artifacts_exist,
        get_model_version,
        load_trained_model,
    )
    from schemas import PredictionRequest, PredictionResponse  # type: ignore


app = FastAPI(
    title="Healthcare Insurance Cost Prediction API",
    version="1.0.0",
    description="Beginner-friendly API for predicting insurance charges.",
)

_MODEL_CACHE: Pipeline | None = None
_MODEL_VERSION_CACHE: str | None = None


def _load_artifacts_if_needed() -> tuple[Pipeline, str]:
    global _MODEL_CACHE
    global _MODEL_VERSION_CACHE

    if _MODEL_CACHE is not None and _MODEL_VERSION_CACHE is not None:
        return _MODEL_CACHE, _MODEL_VERSION_CACHE

    ensure_model_artifacts_exist()
    model = load_trained_model()
    model_version = get_model_version()
    _MODEL_CACHE = model
    _MODEL_VERSION_CACHE = model_version
    return model, model_version


@app.get("/health")
def health_check() -> dict[str, Any]:
    try:
        ensure_model_artifacts_exist()
        model_version = get_model_version()
        return {
            "status": "ok",
            "model_ready": True,
            "model_version": model_version,
        }
    except (FileNotFoundError, ArtifactLoadError):
        return {
            "status": "ok",
            "model_ready": False,
            "message": "Model artifacts are not ready yet. Run training first.",
        }


@app.post("/predict", response_model=PredictionResponse)
def predict_cost(payload: PredictionRequest) -> PredictionResponse:
    try:
        model, model_version = _load_artifacts_if_needed()
    except (FileNotFoundError, ArtifactLoadError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Unexpected model loading error: {exc}"
        ) from exc

    input_df = pd.DataFrame([payload.model_dump()])

    try:
        prediction = model.predict(input_df)[0]
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return PredictionResponse(
        predicted_charges=float(prediction),
        currency="USD",
        model_version=model_version,
    )
