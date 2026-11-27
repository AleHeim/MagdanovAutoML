# Группа ИИНм-1-25, Магданов А.Р.
import logging
import os
import sys
from datetime import timedelta

import mlflow
import pandas as pd
from airflow import DAG
from airflow.decorators import task
from airflow.models import Variable
from airflow.utils.dates import days_ago
from mlflow_provider.hooks.client import MLflowClientHook

sys.path.append("/opt/airflow/scripts/lab3")
sys.path.append("/opt/airflow/scripts")
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(__file__)), "scripts"))

from automl_trainer import DynamicAutoMLTrainer
from data_manager import DynamicDataManager
from task_detector import TaskDetector

EXPERIMENT_NAME = "dynamic_ml_pipeline"


def configure_mlflow():
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    mlflow.set_experiment(EXPERIMENT_NAME)


default_args = {
    "owner": "airflow",
    "depends_on_past": False,
    "start_date": days_ago(1),
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}


@task
def get_dataset_config(**context):
    """Имя из параметров Trigger DAG либо из Airflow Variable."""
    dag_run = context.get("dag_run")
    conf = dag_run.conf if dag_run and dag_run.conf else {}
    dataset_name = conf.get("dataset_name", Variable.get("current_dataset", default_var="titanic"))
    logging.info("Processing dataset: %s", dataset_name)
    return dataset_name


@task
def download_and_validate_dataset(dataset_name: str):
    configure_mlflow()
    data_manager = DynamicDataManager()
    with mlflow.start_run(run_name=f"data_processing_{dataset_name}"):
        df = data_manager.download_dataset(dataset_name)
        if not data_manager.validate_dataset(df, dataset_name):
            raise ValueError(f"Dataset {dataset_name} validation failed")
        df_processed = data_manager.auto_preprocess_data(df, dataset_name)
        mlflow.log_param("dataset_name", dataset_name)
        mlflow.log_metric("original_samples", len(df))
        mlflow.log_metric("processed_samples", len(df_processed))
        mlflow.log_metric("features_count", df_processed.shape[1] - 1)
        output_path = f"/tmp/{dataset_name}_processed.csv"
        df_processed.to_csv(output_path, index=False)
        mlflow.log_artifact(output_path)
        return output_path


@task
def analyze_and_detect_task(data_path: str, dataset_name: str):
    configure_mlflow()
    detector = TaskDetector()
    data_manager = DynamicDataManager()
    df = pd.read_csv(data_path)
    config = data_manager.supported_datasets[dataset_name]
    target_column = config["target_column"]
    with mlflow.start_run(run_name=f"task_analysis_{dataset_name}"):
        detected_task = detector.detect_task_type(df[target_column])
        configured_task = config["problem_type"]
        matches = detector.validate_task_configuration(detected_task, configured_task)
        if not matches:
            logging.warning("Task type mismatch: detected %s, configured %s", detected_task, configured_task)
        model_problem = detector.get_problem_type(detected_task)
        evaluation_metric = detector.get_evaluation_metric(detected_task, config["evaluation_metric"])
        appropriate_metrics = detector.get_appropriate_metrics(detected_task)
        mlflow.log_param("detected_task_type", detected_task)
        mlflow.log_param("configured_task_type", configured_task)
        mlflow.log_param("model_problem", model_problem)
        mlflow.log_param("configured_evaluation_metric", config["evaluation_metric"])
        mlflow.log_param("evaluation_metric", evaluation_metric)
        mlflow.log_param("target_column", target_column)
        mlflow.log_param("appropriate_metrics", str(appropriate_metrics))
        mlflow.log_metric("target_unique_values", df[target_column].nunique())
        return {
            "detected_task": detected_task,
            "model_problem": model_problem,
            "evaluation_metric": evaluation_metric,
            "target_column": target_column,
            "metrics": appropriate_metrics,
        }


@task
def run_automl_training(data_path: str, task_info: dict, dataset_name: str):
    configure_mlflow()
    trainer = DynamicAutoMLTrainer()
    df = pd.read_csv(data_path)
    X, y = trainer.prepare_features(df, task_info["target_column"])
    results, best_framework, comparison_run_id = trainer.compare_automl_frameworks(
        X,
        y,
        task_info["model_problem"],
        dataset_name,
        detailed_task=task_info["detected_task"],
        evaluation_metric=task_info["evaluation_metric"],
    )
    with mlflow.start_run(run_name=f"final_results_{dataset_name}") as run:
        mlflow.log_param("dataset_name", dataset_name)
        mlflow.log_param("best_automl_framework", best_framework)
        mlflow.log_param("final_task_type", task_info["detected_task"])
        mlflow.log_param("comparison_run_id", comparison_run_id)
        mlflow.log_dict(results, "automl_comparison_results.json")
        if best_framework != "none":
            for metric_name, metric_value in results[best_framework]["metrics"].items():
                mlflow.log_metric(f"best_{metric_name}", metric_value)
        return {
            "dataset_name": dataset_name,
            "best_framework": best_framework,
            "run_id": run.info.run_id,
            "evaluation_metric": task_info["evaluation_metric"],
        }


@task
def find_best_model_with_hook(training_result: dict):
    """Поиск лучшего run среди экспериментов через MLflowClientHook."""
    configure_mlflow()
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    hook = MLflowClientHook(method="POST", mlflow_conn_id="mlflow_default")
    response = hook.run(
        endpoint="api/2.0/mlflow/runs/search",
        request_params={"experiment_ids": [experiment.experiment_id], "max_results": 1000},
    )
    response.raise_for_status()
    runs = response.json().get("runs", [])
    metric_key = f"best_{training_result['evaluation_metric']}"
    candidates = []
    for run in runs:
        params = {item["key"]: item["value"] for item in run.get("data", {}).get("params", [])}
        metrics = {item["key"]: item["value"] for item in run.get("data", {}).get("metrics", [])}
        if params.get("dataset_name") == training_result["dataset_name"] and metric_key in metrics:
            candidates.append((run["info"]["run_id"], params.get("best_automl_framework"), metrics[metric_key]))
    if not candidates:
        return training_result
    selector = min if training_result["evaluation_metric"] in {"rmse", "mse", "mae"} else max
    best = selector(candidates, key=lambda item: item[2])
    return {**training_result, "run_id": best[0], "best_framework": best[1], "best_score": best[2]}


@task
def register_best_model(best_run: dict):
    configure_mlflow()
    if best_run["best_framework"] == "none":
        logging.warning("No successful framework found")
        return "no_successful_model"
    with mlflow.start_run(run_name=f"model_selection_{best_run['dataset_name']}"):
        mlflow.log_param("registered_dataset", best_run["dataset_name"])
        mlflow.log_param("registered_framework", best_run["best_framework"])
        mlflow.log_param("selected_run_id", best_run["run_id"])
        mlflow.log_param("selection_status", "success")
    return best_run


def create_dataset_processing_dag():
    with DAG(
        "dynamic_ml_pipeline",
        default_args=default_args,
        description="Динамический ML пайплайн для множества датасетов",
        schedule_interval=None,
        catchup=False,
        tags=["automl", "dynamic", "fedot", "multidataset"],
    ) as dag:
        dataset_config = get_dataset_config()
        data_processing = download_and_validate_dataset(dataset_config)
        task_analysis = analyze_and_detect_task(data_processing, dataset_config)
        automl_training = run_automl_training(data_processing, task_analysis, dataset_config)
        best_run = find_best_model_with_hook(automl_training)
        model_registration = register_best_model(best_run)
        dataset_config >> data_processing >> task_analysis >> automl_training >> best_run >> model_registration
        return dag


dynamic_dag = create_dataset_processing_dag()
