import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, HTTPException, Request, UploadFile

from api.schemas import CategoryScore, PredictionResponse
from src.preprocessing import (
    ALLOWED_CONTENT_TYPES,
    MAX_FILE_SIZE_BYTES,
    preprocess_image_bytes,
)

MODELS_DIR = Path("models")
CONFIDENCE_THRESHOLD = 0.50


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = MODELS_DIR / "product_classifier.keras"
    labels_path = MODELS_DIR / "labels.json"

    app.state.model = tf.keras.models.load_model(model_path)
    with open(labels_path, "r", encoding="utf-8") as f:
        app.state.labels = json.load(f)
    yield
    app.state.model = None
    app.state.labels = None


app = FastAPI(
    title="E-Commerce Product Recognition API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check(request: Request):
    return {
        "status": "ok",
        "model_loaded": getattr(request.app.state, "model", None) is not None,
    }


@app.post("/api/v1/predict", response_model=PredictionResponse)
async def predict_product(request: Request, file: UploadFile = File(...)):
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{file.content_type}'. Use JPEG, PNG, or WEBP.",
        )

    image_bytes = await file.read()
    if len(image_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 5 MB limit.")

    try:
        input_tensor = preprocess_image_bytes(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    start = time.perf_counter()
    probs = request.app.state.model.predict(input_tensor, verbose=0)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000

    labels = request.app.state.labels
    top_indices = np.argsort(probs)[::-1][:3]
    top_3 = [
        CategoryScore(category=labels[idx], confidence=round(float(probs[idx]), 4))
        for idx in top_indices
    ]

    best = top_3[0]
    return PredictionResponse(
        predicted_category=best.category,
        confidence=best.confidence,
        needs_manual_review=best.confidence < CONFIDENCE_THRESHOLD,
        top_3_predictions=top_3,
        inference_time_ms=round(elapsed_ms, 2),
    )