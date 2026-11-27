# Группа ИИНм-1-25, Магданов А.Р.
import json
import logging
import os
import sys
from datetime import timedelta

import mlflow
import pandas as pd
from airflow import DAG
from airflow.exceptions import AirflowException
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago
from mlflow.tracking import MlflowClient
from mlflow_provider.operators.registry import CreateRegisteredModelOperator
from sklearn.model_selection import train_test_split

sys.path.append("/opt/airflow/scripts/lab2")
sys.path.append("/opt/airflow/scripts")
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from data_loader import download_titanic_data, load_data_from_local, save_data_locally
from data_preprocessor import preprocess_titanic_data
from model_trainer import ModelTrainer

MODEL_NAMES = ["logistic_regression", "random_forest", "svm", "xgboost"]
REGISTERED_MODEL_NAME = "titanic-survival-predictor"


class CreateRegisteredModelIfNotExistsOperator(CreateRegisteredModelOperator):
    def execute(self, context):
        try:
            return super().execute(context)
        except AirflowException as exc:
            message = str(exc).lower()
            if "already exists" not in message and "resource_already_exists" not in message:
                raise
            logging.info("Registered model %s already exists", self.name)
            return {"name": self.name, "status": "already_exists"}


def configure_mlflow():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("titanic_model_comparison")


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "retries": 2,
    "retry_delay": timedelta(minutes=3),
    "email_on_failure": False,
}


def download_data():
    configure_mlflow()
    with mlflow.start_run(run_name="data_download"):
        train_df, test_df = download_titanic_data()
        save_data_locally(train_df, test_df)
        mlflow.log_param("dataset", "titanic")
        mlflow.log_metric("train_samples", len(train_df))


def preprocess_data():
    configure_mlflow()
    with mlflow.start_run(run_name="data_preprocessing"):
        train_df, test_df = load_data_from_local()
        processed_train, processed_test, _ = preprocess_titanic_data(train_df, test_df)
        save_data_locally(processed_train, processed_test, "/tmp/titanic_processed")
        mlflow.log_metric("processed_features", processed_train.shape[1])


def split_data():
    """Отдельная задача разделения обучающих данных на train/validation."""
    train_df, _ = load_data_from_local("/tmp/titanic_processed")
    train_split, validation_split = train_test_split(
        train_df, test_size=0.2, random_state=42, stratify=train_df["Survived"]
    )
    train_split.to_csv("/tmp/titanic_train_split.csv", index=False)
    validation_split.to_csv("/tmp/titanic_validation_split.csv", index=False)
    return {"train_rows": len(train_split), "validation_rows": len(validation_split)}


def train_model(model_name):
    """Одна независимая задача обучения для параллельного запуска."""
    configure_mlflow()
    train_df = pd.read_csv("/tmp/titanic_train_split.csv")
    validation_df = pd.read_csv("/tmp/titanic_validation_split.csv")
    return ModelTrainer().train_single_model(model_name, train_df, validation_df)


def select_best_model(**context):
    configure_mlflow()
    results = {
        name: context["task_instance"].xcom_pull(task_ids=f"train_{name}")
        for name in MODEL_NAMES
    }
    best_name, best_result = ModelTrainer().find_best_model(results)
    comparison = {"best_model": best_name, "models": results}
    with mlflow.start_run(run_name="model_training_comparison") as run:
        mlflow.log_param("best_model", best_name)
        mlflow.log_metric("best_model_f1", best_result["metrics"]["f1_score"])
        mlflow.log_metric("best_model_accuracy", best_result["metrics"]["accuracy"])
        mlflow.log_dict(comparison, "model_comparison.json")
        with open("/tmp/model_comparison.json", "w", encoding="utf-8") as file:
            json.dump(comparison, file, ensure_ascii=False, indent=2)
    logging.info("Best model: %s", best_name)
    return {"best_model": best_name, "best_result": best_result, "comparison_run_id": run.info.run_id}


def register_best_model(**context):
    """Создание версии и перевод лучшей модели в Production."""
    configure_mlflow()
    best = context["task_instance"].xcom_pull(task_ids="select_best_model")
    best_result = best["best_result"]
    model_uri = f"runs:/{best_result['run_id']}/{best_result['model_name']}"
    client = MlflowClient()
    model_version = client.create_model_version(
        name=REGISTERED_MODEL_NAME,
        source=model_uri,
        run_id=best_result["run_id"],
    )
    client.transition_model_version_stage(
        name=REGISTERED_MODEL_NAME,
        version=model_version.version,
        stage="Production",
        archive_existing_versions=True,
    )
    with mlflow.start_run(run_name="model_registration"):
        mlflow.log_params({
            "registered_model": REGISTERED_MODEL_NAME,
            "model_version": model_version.version,
            "best_model_type": best_result["model_name"],
        })
    logging.info("Model %s version %s registered", REGISTERED_MODEL_NAME, model_version.version)


def create_comparison_report(**context):
    configure_mlflow()
    best = context["task_instance"].xcom_pull(task_ids="select_best_model")
    results = {
        name: context["task_instance"].xcom_pull(task_ids=f"train_{name}")
        for name in MODEL_NAMES
    }
    report = {
        "total_models_trained": len(results),
        "best_model": best["best_model"],
        "comparison_date": str(context["execution_date"]),
        "model_metrics": results,
    }
    lines = ["TITANIC MODEL COMPARISON REPORT", "=" * 31, f"BEST MODEL: {best['best_model']}"]
    for name, result in results.items():
        metrics = result["metrics"]
        lines.extend([
            name.upper(),
            f"  Accuracy:  {metrics['accuracy']:.4f}",
            f"  F1-Score:  {metrics['f1_score']:.4f}",
            f"  Precision: {metrics['precision']:.4f}",
            f"  Recall:    {metrics['recall']:.4f}",
        ])
    with mlflow.start_run(run_name="comparison_report"):
        mlflow.log_dict(report, "final_comparison_report.json")
        mlflow.log_text("\n".join(lines), "model_comparison_summary.txt")
    logging.info("Comparison report generated successfully")


with DAG(
    "titanic_model_comparison",
    default_args=default_args,
    description="Сравнительный анализ ML моделей для датасета Titanic",
    schedule_interval=None,
    catchup=False,
    tags=["titanic", "mlflow", "model-comparison", "airflow"],
) as dag:
    download_task = PythonOperator(task_id="download_titanic_data", python_callable=download_data)
    preprocess_task = PythonOperator(task_id="preprocess_titanic_data", python_callable=preprocess_data)
    split_task = PythonOperator(task_id="split_train_validation", python_callable=split_data)
    training_tasks = [
        PythonOperator(
            task_id=f"train_{name}",
            python_callable=train_model,
            op_args=[name],
        )
        for name in MODEL_NAMES
    ]
    select_task = PythonOperator(
        task_id="select_best_model", python_callable=select_best_model, provide_context=True
    )
    create_registered_model_task = CreateRegisteredModelIfNotExistsOperator(
        task_id="create_registered_model",
        name=REGISTERED_MODEL_NAME,
        tags=[{"key": "dataset", "value": "titanic"}],
        description="Лучшая модель сравнения Titanic",
    )
    register_task = PythonOperator(
        task_id="register_best_model", python_callable=register_best_model, provide_context=True
    )
    report_task = PythonOperator(
        task_id="create_comparison_report", python_callable=create_comparison_report, provide_context=True
    )

    download_task >> preprocess_task >> split_task >> training_tasks >> select_task
    select_task >> create_registered_model_task >> register_task
    select_task >> report_task
