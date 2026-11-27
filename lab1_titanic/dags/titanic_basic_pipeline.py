# Группа ИИНм-1-25, Магданов А.Р.
import logging
import os
import sys
from datetime import timedelta

import mlflow
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

sys.path.append("/opt/airflow/scripts/lab1")
sys.path.append("/opt/airflow/scripts")
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from data_loader import download_titanic_data, load_data_from_local, save_data_locally
from data_preprocessor import preprocess_titanic_data


def configure_mlflow():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("titanic_basic_pipeline")


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


def download_and_log_data():
    """Задача 1: загрузка данных и логирование в MLflow."""
    configure_mlflow()
    with mlflow.start_run(run_name="data_download"):
        train_df, test_df = download_titanic_data()
        mlflow.log_param("dataset", "titanic")
        mlflow.log_param("source", "kaggle")
        mlflow.log_metric("train_samples", len(train_df))
        mlflow.log_metric("test_samples", len(test_df))
        mlflow.log_metric("total_features", train_df.shape[1])
        mlflow.log_text(train_df.dtypes.to_string(), "data_info.txt")
        save_data_locally(train_df, test_df)
        logging.info("Данные успешно загружены и залогированы в MLflow")


def preprocess_and_log_data():
    """Задача 2: предобработка данных и логирование."""
    configure_mlflow()
    with mlflow.start_run(run_name="data_preprocessing"):
        train_df, test_df = load_data_from_local()
        processed_train, processed_test, _ = preprocess_titanic_data(train_df, test_df)
        mlflow.log_param("missing_value_strategy", "median/mode")
        mlflow.log_param("categorical_encoding", "label_encoding")
        mlflow.log_metric("processed_train_samples", len(processed_train))
        mlflow.log_metric("processed_test_samples", len(processed_test))
        mlflow.log_metric("processed_features", processed_train.shape[1])
        save_data_locally(processed_train, processed_test, "/tmp/titanic_processed_final")
        mlflow.log_text(processed_train.head(10).to_string(), "processed_data_sample.txt")
        logging.info("Данные успешно обработаны и залогированы")


def log_dataset_summary():
    """Задача 3: финальное логирование сводки."""
    configure_mlflow()
    with mlflow.start_run(run_name="dataset_summary"):
        train_df, test_df = load_data_from_local("/tmp/titanic_processed_final")
        summary = {
            "total_samples": len(train_df) + len(test_df),
            "train_samples": len(train_df),
            "test_samples": len(test_df),
            "features_count": train_df.shape[1],
            "memory_usage_mb": train_df.memory_usage(deep=True).sum() / 1024**2,
        }
        for key, value in summary.items():
            mlflow.log_metric(key, value)
        mlflow.log_param("features_list", str(list(train_df.columns)))
        logging.info("Сводка залогирована: %s", summary)


with DAG(
    "titanic_basic_pipeline",
    default_args=default_args,
    description="Базовый пайплайн для датасета Titanic",
    schedule_interval=None,
    catchup=False,
    tags=["titanic", "mlflow", "kaggle"],
) as dag:
    download_task = PythonOperator(
        task_id="download_titanic_data",
        python_callable=download_and_log_data,
    )
    preprocess_task = PythonOperator(
        task_id="preprocess_titanic_data",
        python_callable=preprocess_and_log_data,
    )
    summary_task = PythonOperator(
        task_id="log_dataset_summary",
        python_callable=log_dataset_summary,
    )
    download_task >> preprocess_task >> summary_task
