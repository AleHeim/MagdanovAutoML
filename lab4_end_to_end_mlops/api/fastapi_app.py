# Группа ИИНм-1-25, Магданов А.Р.
import logging
import os
import time

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException, Response
from mlflow.tracking import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

PREDICTION_COUNTER = Counter("model_predictions_total", "Total predictions", ["model", "status"])
PREDICTION_DURATION = Histogram("prediction_duration_seconds", "Prediction duration")
REQUEST_DURATION = Histogram("request_duration_seconds", "Request duration")

app = FastAPI(title="Titanic ML Inference API", version="1.0.0")


class PredictionRequest(BaseModel):
    data: list[list[float]]
    feature_names: list[str] = Field(min_length=1)


class PredictionResponse(BaseModel):
    predictions: list
    probabilities: list
    model_version: str


class MLModel:
    def __init__(self):
        self.model = None
        self.model_version = None

    def load_production_model(self):
        model_name = os.getenv("MODEL_NAME", "titanic-survival-predictor")
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        mlflow.set_tracking_uri(tracking_uri)
        try:
            versions = MlflowClient(tracking_uri).get_latest_versions(model_name, stages=["Production"])
            if not versions:
                raise ValueError("Production-версия не найдена")
            self.model = mlflow.pyfunc.load_model(f"models:/{model_name}/Production")
            self.model_version = versions[0].version
            logging.info("Loaded model %s version %s", model_name, self.model_version)
        except Exception as exc:
            self.model = None
            self.model_version = None
            logging.error("Error loading model: %s", exc)

    def predict(self, features: pd.DataFrame) -> tuple:
        if self.model is None:
            raise ValueError("Model not loaded")
        start_time = time.time()
        try:
            predictions = self.model.predict(features)
            probabilities = [
                [1.0, 0.0] if pred == 1 else [0.0, 1.0]
                for pred in predictions
            ]
            PREDICTION_DURATION.observe(time.time() - start_time)
            PREDICTION_COUNTER.labels(model=str(self.model_version), status="success").inc()
            return predictions.tolist(), probabilities
        except Exception as exc:
            PREDICTION_COUNTER.labels(model=str(self.model_version), status="error").inc()
            raise exc


ml_model = MLModel()


@app.on_event("startup")
async def startup_event():
    ml_model.load_production_model()


@app.get("/health")
async def health_check():
    return {
        "status": "healthy" if ml_model.model else "unhealthy",
        "model_loaded": ml_model.model is not None,
        "model_version": ml_model.model_version,
    }


@app.post("/predict", response_model=PredictionResponse)
@REQUEST_DURATION.time()
async def predict(request: PredictionRequest):
    if len(request.feature_names) != len(request.data[0]) if request.data else True:
        raise HTTPException(status_code=422, detail="Число признаков не совпадает с данными")
    try:
        features_df = pd.DataFrame(request.data, columns=request.feature_names)
        predictions, probabilities = ml_model.predict(features_df)
        return PredictionResponse(
            predictions=predictions,
            probabilities=probabilities,
            model_version=str(ml_model.model_version),
        )
    except Exception as exc:
        logging.error("Prediction error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.post("/reload-model")
async def reload_model():
    ml_model.load_production_model()
    if ml_model.model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    return {"status": "model reloaded", "version": ml_model.model_version}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
