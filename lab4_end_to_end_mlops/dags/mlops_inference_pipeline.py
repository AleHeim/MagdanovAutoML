# Группа ИИНм-1-25, Магданов А.Р.
import logging
import os
import sys
from datetime import timedelta

import mlflow
import numpy as np
import pandas as pd
import requests
from airflow import DAG
from airflow.decorators import task
from airflow.utils.dates import days_ago
from mlflow_provider.operators.pyfunc import ModelLoadAndPredictOperator

sys.path.append("/opt/airflow/scripts/lab4")
sys.path.append("/opt/airflow/scripts")
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from inference_service import save_predictions_to_sqlite

FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "FamilySize", "IsAlone"]


def configure_mlflow():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("mlops_inference_pipeline")


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "retries": 1,
}


@task
def generate_inference_data():
    """Генерация воспроизводимого пакета на основе распределения Titanic."""
    rng = np.random.default_rng(42)
    n_samples = 100
    inference_data = {
        "Pclass": rng.choice([1, 2, 3], n_samples, p=[0.2, 0.3, 0.5]),
        "Sex": rng.choice([0, 1], n_samples, p=[0.35, 0.65]),
        "Age": rng.normal(30, 10, n_samples).clip(0, 80),
        "SibSp": rng.poisson(0.5, n_samples),
        "Parch": rng.poisson(0.4, n_samples),
        "Fare": rng.lognormal(2.5, 1.2, n_samples),
        "Embarked": rng.choice([0, 1, 2], n_samples, p=[0.55, 0.19, 0.26]),
        "FamilySize": rng.poisson(1.5, n_samples) + 1,
        "IsAlone": rng.choice([0, 1], n_samples, p=[0.7, 0.3]),
    }
    df = pd.DataFrame(inference_data)
    df.to_csv("/tmp/inference_batch.csv", index=False)
    return df.values.tolist()


@task
def save_prediction_results(**context):
    """Сохранение результата ModelLoadAndPredictOperator в CSV и SQLite."""
    predictions = context["task_instance"].xcom_pull(task_ids="run_batch_inference")
    if predictions is None:
        raise ValueError("Оператор инференса не вернул предсказания")
    df = pd.read_csv("/tmp/inference_batch.csv")
    df["prediction"] = predictions
    df["inference_timestamp"] = pd.Timestamp.now(tz="UTC")
    output_path = "/tmp/inference_results.csv"
    df.to_csv(output_path, index=False)
    storage_info = save_predictions_to_sqlite(df[FEATURE_COLUMNS], predictions)
    configure_mlflow()
    with mlflow.start_run(run_name="batch_inference_results"):
        mlflow.log_metric("predictions_count", len(predictions))
        mlflow.log_param("storage", storage_info["database_path"])
        mlflow.log_artifact(output_path)
    logging.info("Batch inference results saved: %s", storage_info)
    return storage_info


@task
def check_service_health():
    configure_mlflow()
    try:
        response = requests.get("http://inference-api:8000/health", timeout=10)
        health_status = {
            "timestamp": pd.Timestamp.now(tz="UTC").isoformat(),
            "status_code": response.status_code,
            "response": response.json(),
        }
        with mlflow.start_run(run_name="service_health_check"):
            mlflow.log_metrics({
                "service_available": int(response.status_code == 200 and response.json().get("model_loaded", False)),
                "response_time": response.elapsed.total_seconds(),
            })
            mlflow.log_dict(health_status, "health_check.json")
        return health_status
    except Exception as exc:
        logging.error("Health check failed: %s", exc)
        with mlflow.start_run(run_name="service_health_check"):
            mlflow.log_metric("service_available", 0)
        return {"status": "unhealthy", "error": str(exc)}


with DAG(
    "mlops_inference_pipeline",
    default_args=default_args,
    description="MLOps пайплайн для инференса и мониторинга сервиса",
    schedule_interval=timedelta(hours=6),
    catchup=False,
    tags=["inference", "monitoring", "batch"],
) as dag:
    data_generation = generate_inference_data()
    batch_inference = ModelLoadAndPredictOperator(
        task_id="run_batch_inference",
        mlflow_conn_id="mlflow_default",
        model_uri="models:/titanic-survival-predictor/Production",
        data=data_generation,
        suppress_warnings=False,
    )
    save_results = save_prediction_results()
    health_check = check_service_health()
    data_generation >> batch_inference >> save_results
    health_check
