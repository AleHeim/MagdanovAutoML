# Группа ИИНм-1-25, Магданов А.Р.
import logging

import pandas as pd
from sklearn.utils.multiclass import type_of_target


class TaskDetector:
    def __init__(self):
        self.supported_tasks = {
            "binary_classification": ["binary"],
            "multiclass_classification": ["multiclass"],
            "regression": ["continuous"],
        }

    def detect_task_type(self, target_series: pd.Series) -> str:
        """Автоматическое определение типа задачи на основе целевой переменной."""
        try:
            target_type = type_of_target(target_series.dropna())
            logging.info("Detected target type: %s", target_type)
            for task_type, sklearn_types in self.supported_tasks.items():
                if target_type in sklearn_types:
                    return task_type
            logging.warning("Unknown target type: %s. Defaulting to regression", target_type)
            return "regression"
        except Exception as exc:
            logging.error("Error detecting task type: %s", exc)
            raise

    def get_appropriate_metrics(self, task_type: str) -> list:
        metrics_map = {
            "binary_classification": ["accuracy", "f1", "precision", "recall", "roc_auc"],
            "multiclass_classification": ["accuracy", "f1_macro", "precision_macro"],
            "regression": ["rmse", "mae", "r2", "mse"],
        }
        return metrics_map.get(task_type, ["accuracy"])

    def get_problem_type(self, detected_task: str) -> str:
        """Базовый тип задачи для выбора моделей AutoML."""
        return "regression" if detected_task == "regression" else "classification"

    def get_evaluation_metric(self, detected_task: str, configured_metric: str) -> str:
        """Сохраняет подходящую метрику либо выбирает метрику для найденного типа задачи."""
        if configured_metric in self.get_appropriate_metrics(detected_task):
            return configured_metric
        default_metrics = {
            "binary_classification": "f1",
            "multiclass_classification": "f1_macro",
            "regression": "rmse",
        }
        selected_metric = default_metrics.get(detected_task, "accuracy")
        logging.warning(
            "Metric %s is incompatible with %s; using %s",
            configured_metric,
            detected_task,
            selected_metric,
        )
        return selected_metric

    def validate_task_configuration(self, detected_task: str, configured_task: str) -> bool:
        task_compatibility = {
            "classification": ["binary_classification", "multiclass_classification"],
            "regression": ["regression"],
        }
        if configured_task in task_compatibility:
            return detected_task in task_compatibility[configured_task]
        return detected_task == configured_task
