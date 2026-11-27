# Группа ИИНм-1-25, Магданов А.Р.
import os

import mlflow.pyfunc
import pandas as pd
from mlflow.tracking import MlflowClient


class ModelServing:
    """Загрузка Production-модели и пакетный инференс."""

    def __init__(self, model_name="titanic-survival-predictor", tracking_uri=None):
        self.model_name = model_name
        self.tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        mlflow.set_tracking_uri(self.tracking_uri)
        self.client = MlflowClient(self.tracking_uri)
        self.model = None
        self.model_version = None

    def load_production_model(self):
        versions = self.client.get_latest_versions(self.model_name, stages=["Production"])
        if not versions:
            raise ValueError(f"Нет Production-версии модели {self.model_name}")
        self.model_version = versions[0].version
        self.model = mlflow.pyfunc.load_model(f"models:/{self.model_name}/Production")
        return self.model

    def predict(self, features: pd.DataFrame):
        if self.model is None:
            self.load_production_model()
        return self.model.predict(features)
