# Группа ИИНм-1-25, Магданов А.Р.
import logging
import os
from datetime import timedelta

import mlflow
from airflow import DAG
from airflow.decorators import task
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.utils.dates import days_ago

default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


@task
def get_all_datasets():
    return ["titanic", "house_prices", "iris", "wine_quality"]


@task
def build_run_configs(datasets: list):
    return [{"dataset_name": dataset_name} for dataset_name in datasets]


@task
def create_summary_report(processed_datasets: list):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment("dynamic_ml_pipeline")
    logging.info("Created summary report for %s datasets", len(processed_datasets))
    with mlflow.start_run(run_name="multi_dataset_summary"):
        mlflow.log_metric("total_datasets_processed", len(processed_datasets))
        mlflow.log_param("processed_dataset_runs", str(processed_datasets))
    return "summary_completed"


with DAG(
    "dataset_orchestrator",
    default_args=default_args,
    description="Оркестратор обработки множества датасетов",
    schedule_interval=None,
    catchup=False,
    tags=["orchestrator", "multi-dataset"],
) as dag:
    datasets = get_all_datasets()
    run_configs = build_run_configs(datasets)
    processing_tasks = TriggerDagRunOperator.partial(
        task_id="process_single_dataset",
        trigger_dag_id="dynamic_ml_pipeline",
        wait_for_completion=True,
        poke_interval=60,
    ).expand(conf=run_configs)
    summary = create_summary_report(processing_tasks.output)
    processing_tasks >> summary
