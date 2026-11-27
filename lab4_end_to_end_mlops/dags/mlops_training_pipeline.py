# Группа ИИНм-1-25, Магданов А.Р.
import logging
import os
import sys
from datetime import timedelta

import mlflow
import pandas as pd
import requests
from airflow import DAG
from airflow.decorators import task
from airflow.utils.dates import days_ago

sys.path.append("/opt/airflow/scripts/lab4")
sys.path.append("/opt/airflow/scripts")
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from data_drift_detector import DataDriftMonitor
from data_loader import download_titanic_data
from data_preprocessor import preprocess_titanic_data
from model_retraining import ModelRetrainer

MODEL_NAME = "titanic-survival-predictor"


def configure_mlflow():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("mlops_training_pipeline")


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
}


@task
def load_and_preprocess_data():
    configure_mlflow()
    train_df, test_df = download_titanic_data()
    processed_train, processed_test, _ = preprocess_titanic_data(train_df, test_df)
    processed_train.to_csv("/tmp/current_training_data.csv", index=False)
    processed_test.to_csv("/tmp/current_test_data.csv", index=False)
    return "/tmp/current_training_data.csv"


@task
def monitor_data_drift(training_data_path: str):
    configure_mlflow()
    drift_monitor = DataDriftMonitor()
    current_data = pd.read_csv(training_data_path)
    try:
        reference_data = pd.read_csv("/tmp/reference_data.csv")
    except FileNotFoundError:
        reference_data = current_data
        current_data.to_csv("/tmp/reference_data.csv", index=False)
    drift_monitor.set_reference_data(reference_data)
    drift_metrics = drift_monitor.check_data_drift(current_data)
    drift_monitor.log_drift_to_mlflow(drift_metrics, "titanic")
    return drift_metrics


@task
def decide_retraining(drift_metrics: dict):
    retrainer = ModelRetrainer(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    return retrainer.check_retraining_conditions(MODEL_NAME, drift_metrics)


@task
def retrain_model(should_retrain: bool, training_data_path: str):
    configure_mlflow()
    if not should_retrain:
        logging.info("Retraining not required - skipping")
        return "skipped"
    retrainer = ModelRetrainer(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    training_data = pd.read_csv(training_data_path)
    new_version = retrainer.retrain_model(training_data, MODEL_NAME, "Survived")
    return f"retrained_version_{new_version}"


@task
def update_reference_data(training_data_path: str):
    pd.read_csv(training_data_path).to_csv("/tmp/reference_data.csv", index=False)
    return "reference_data_updated"


@task
def deploy_new_model(retraining_result: str):
    if retraining_result.startswith("retrained_version"):
        try:
            response = requests.post("http://inference-api:8000/reload-model", timeout=30)
            response.raise_for_status()
            logging.info("Model successfully reloaded in inference service")
            return "deployment_success"
        except Exception as exc:
            logging.error("Failed to reload model: %s", exc)
            raise
    return "no_deployment_needed"


with DAG(
    "mlops_training_pipeline",
    default_args=default_args,
    description="End-to-End MLOps тренировочный пайплайн с мониторингом",
    schedule_interval=timedelta(days=7),
    catchup=False,
    tags=["mlops", "retraining", "monitoring"],
) as dag:
    data_task = load_and_preprocess_data()
    drift_task = monitor_data_drift(data_task)
    decision_task = decide_retraining(drift_task)
    retraining_task = retrain_model(decision_task, data_task)
    update_ref_task = update_reference_data(data_task)
    deployment_task = deploy_new_model(retraining_task)
    data_task >> drift_task >> decision_task >> retraining_task
    retraining_task >> [update_ref_task, deployment_task]
