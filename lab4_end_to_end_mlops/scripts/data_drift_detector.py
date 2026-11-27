# Группа ИИНм-1-25, Магданов А.Р.
import json
import logging
from datetime import datetime

import mlflow
import numpy as np
import pandas as pd
from evidently.metric_preset import DataDriftPreset, DataQualityPreset
from evidently.report import Report


class DataDriftMonitor:
    def __init__(self):
        self.reference_data = None
        self.drift_detector = None

    def set_reference_data(self, reference_df: pd.DataFrame):
        """Установка референсных данных и инициализация Alibi Detect."""
        self.reference_data = reference_df.select_dtypes(include=[np.number]).fillna(0)
        if self.reference_data.empty:
            raise ValueError("Нет числовых признаков для мониторинга дрейфа")
        try:
            from alibi_detect.cd import TabularDrift

            self.drift_detector = TabularDrift(self.reference_data.values, p_val=0.05)
        except ImportError:
            logging.warning("Alibi Detect недоступен; используется только Evidently")
            self.drift_detector = None
        logging.info("Reference data set with shape: %s", self.reference_data.shape)

    def check_data_drift(self, current_df: pd.DataFrame) -> dict:
        """Проверка дрейфа между референсными и текущими данными."""
        if self.reference_data is None:
            raise ValueError("Reference data not set")
        current_data = current_df.reindex(columns=self.reference_data.columns).fillna(0)
        evidently_report = Report(metrics=[DataDriftPreset(), DataQualityPreset()])
        evidently_report.run(reference_data=self.reference_data, current_data=current_data)
        evidently_results = evidently_report.as_dict()
        drift_result = next(
            (
                metric["result"]
                for metric in evidently_results["metrics"]
                if "dataset_drift" in metric.get("result", {})
            ),
            {},
        )
        evidently_drift = bool(drift_result.get("dataset_drift", False))
        if self.drift_detector is not None:
            alibi_result = self.drift_detector.predict(current_data.values)
            alibi_drift = bool(alibi_result["data"]["is_drift"])
            drift_score = float(np.asarray(alibi_result["data"]["distance"]).mean())
        else:
            alibi_drift = False
            drift_score = float(drift_result.get("drift_share", 0.0))

        drift_metrics = {
            "drift_detected": evidently_drift or alibi_drift,
            "drift_score": drift_score,
            "features_drifted": int(drift_result.get("number_of_drifted_columns", 0)),
            "share_drifted_features": float(drift_result.get("share_of_drifted_columns", 0.0)),
            "timestamp": datetime.now().isoformat(),
            "evidently_report": evidently_results,
        }
        return drift_metrics

    def log_drift_to_mlflow(self, drift_metrics: dict, dataset_name: str):
        """Логирование метрик дрейфа в MLflow."""
        with mlflow.start_run(run_name=f"data_drift_monitoring_{dataset_name}"):
            mlflow.log_metrics({
                "drift_score": drift_metrics["drift_score"],
                "features_drifted": drift_metrics["features_drifted"],
                "share_drifted_features": drift_metrics["share_drifted_features"],
                "drift_detected": int(drift_metrics["drift_detected"]),
            })
            mlflow.log_params({
                "monitoring_timestamp": drift_metrics["timestamp"],
                "dataset": dataset_name,
            })
            serializable_metrics = json.loads(json.dumps(drift_metrics, default=str))
            mlflow.log_dict(serializable_metrics, "drift_report.json")
            mlflow.log_dict(serializable_metrics["evidently_report"], "evidently_detailed_report.json")
