# Группа ИИНм-1-25, Магданов А.Р.
import os
import sys
from datetime import timedelta

import mlflow
import pandas as pd
from airflow import DAG
from airflow.decorators import task
from airflow.utils.dates import days_ago

sys.path.append("/opt/airflow/scripts/lab4")
sys.path.append("/opt/airflow/scripts")
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from data_drift_detector import DataDriftMonitor

FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "FamilySize", "IsAlone"]

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "retries": 1,
}


@task
def monitor_inference_drift():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("mlops_monitoring_pipeline")
    reference = pd.read_csv("/tmp/reference_data.csv")
    current = pd.read_csv("/tmp/inference_results.csv")
    monitor = DataDriftMonitor()
    monitor.set_reference_data(reference[FEATURE_COLUMNS])
    metrics = monitor.check_data_drift(current[FEATURE_COLUMNS])
    monitor.log_drift_to_mlflow(metrics, "titanic_inference")
    return {key: value for key, value in metrics.items() if key != "evidently_report"}


@task
def monitor_prediction_quality(drift_metrics: dict):
    """Мониторинг доступных proxy-метрик; истинные метки в inference-пакете отсутствуют."""
    results = pd.read_csv("/tmp/inference_results.csv")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("mlops_monitoring_pipeline")
    with mlflow.start_run(run_name="prediction_quality_monitoring"):
        mlflow.log_metrics({
            "prediction_count": len(results),
            "positive_prediction_rate": float(results["prediction"].mean()),
            "missing_prediction_count": int(results["prediction"].isna().sum()),
            "data_drift_detected": int(drift_metrics["drift_detected"]),
        })
    return "monitoring_completed"


with DAG(
    "mlops_monitoring_pipeline",
    default_args=default_args,
    description="Мониторинг дрейфа данных и прогнозов после инференса",
    schedule_interval=timedelta(hours=6),
    catchup=False,
    tags=["mlops", "drift", "quality"],
) as dag:
    drift = monitor_inference_drift()
    quality = monitor_prediction_quality(drift)
    drift >> quality
