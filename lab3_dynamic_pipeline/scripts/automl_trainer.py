# Группа ИИНм-1-25, Магданов А.Р.
import logging
from typing import Dict

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from autosklearn.classification import AutoSklearnClassifier
from autosklearn.regression import AutoSklearnRegressor
from fedot.api.main import Fedot
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


class DynamicAutoMLTrainer:
    def __init__(self):
        self.fedot_config = {
            "timeout": 10,
            "preset": "best_quality",
            "cv_folds": 3,
            "show_progress": False,
        }

    def prepare_features(self, df: pd.DataFrame, target_column: str):
        X = df.drop(columns=[target_column]).copy()
        y = df[target_column].copy()
        categorical_columns = X.select_dtypes(include=["object", "category"]).columns
        for col in categorical_columns:
            X[col] = X[col].astype(str)
        return X, y

    def train_with_fedot(self, X: pd.DataFrame, y: pd.Series, problem: str):
        """Тренировка модели с использованием FEDOT."""
        try:
            model = Fedot(problem=problem, **self.fedot_config)
            pipeline = model.fit(features=X, target=y)
            return model, pipeline
        except Exception as exc:
            logging.error("FEDOT training failed: %s", exc)
            raise

    def train_with_autosklearn(self, X: pd.DataFrame, y: pd.Series, problem: str):
        """Тренировка модели с использованием AutoSklearn."""
        try:
            model_class = AutoSklearnClassifier if problem == "classification" else AutoSklearnRegressor
            model = model_class(time_left_for_this_task=600, memory_limit=4096, n_jobs=1)
            model.fit(X, y)
            return model
        except Exception as exc:
            logging.error("AutoSklearn training failed: %s", exc)
            raise

    @staticmethod
    def _classification_metrics(y_true, predictions, detailed_task):
        predictions = np.asarray(predictions).reshape(-1)
        average = "binary" if detailed_task == "binary_classification" else "macro"
        return {
            "accuracy": float(accuracy_score(y_true, predictions)),
            "f1" if average == "binary" else "f1_macro": float(
                f1_score(y_true, predictions, average=average, zero_division=0)
            ),
        }

    @staticmethod
    def _regression_metrics(y_true, predictions):
        predictions = np.asarray(predictions, dtype=float).reshape(-1)
        mse = mean_squared_error(y_true, predictions)
        return {
            "rmse": float(np.sqrt(mse)),
            "mse": float(mse),
            "mae": float(mean_absolute_error(y_true, predictions)),
            "r2": float(r2_score(y_true, predictions)),
        }

    def compare_automl_frameworks(
        self, X: pd.DataFrame, y: pd.Series, problem: str, dataset_name: str,
        detailed_task: str = None, evaluation_metric: str = None,
    ):
        """Сравнение FEDOT и AutoSklearn на одной отложенной выборке."""
        detailed_task = detailed_task or ("binary_classification" if y.nunique() == 2 else "multiclass_classification")
        stratify = y if problem == "classification" else None
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=stratify
        )
        results = {}
        with mlflow.start_run(run_name=f"automl_comparison_{dataset_name}") as run:
            mlflow.log_params({
                "dataset": dataset_name,
                "problem_type": problem,
                "samples": len(X),
                "features": X.shape[1],
            })
            try:
                fedot_model, fedot_pipeline = self.train_with_fedot(X_train, y_train, problem)
                predictions = fedot_model.predict(features=X_val)
                metrics = (
                    self._classification_metrics(y_val, predictions, detailed_task)
                    if problem == "classification"
                    else self._regression_metrics(y_val, predictions)
                )
                results["fedot"] = {"metrics": metrics, "status": "success"}
                mlflow.log_metrics({f"fedot_{key}": value for key, value in metrics.items()})
            except Exception as exc:
                logging.warning("FEDOT failed: %s", exc)
                results["fedot"] = {"status": "failed", "error": str(exc)}

            try:
                autosklearn_model = self.train_with_autosklearn(X_train, y_train, problem)
                predictions = autosklearn_model.predict(X_val)
                metrics = (
                    self._classification_metrics(y_val, predictions, detailed_task)
                    if problem == "classification"
                    else self._regression_metrics(y_val, predictions)
                )
                results["autosklearn"] = {"metrics": metrics, "status": "success"}
                mlflow.log_metrics({f"autosklearn_{key}": value for key, value in metrics.items()})
                mlflow.sklearn.log_model(autosklearn_model, "autosklearn_model")
            except Exception as exc:
                logging.warning("AutoSklearn failed: %s", exc)
                results["autosklearn"] = {"status": "failed", "error": str(exc)}

            best_framework = self._select_best_framework(results, problem, evaluation_metric)
            mlflow.log_param("best_automl_framework", best_framework)
            mlflow.log_dict(results, "framework_results.json")
        return results, best_framework, run.info.run_id

    def _select_best_framework(self, results: Dict, problem: str, primary_metric: str = None) -> str:
        """Выбор лучшего фреймворка; RMSE минимизируется, остальные метрики максимизируются."""
        primary_metric = primary_metric or ("f1" if problem == "classification" else "r2")
        candidates = [
            (name, result["metrics"][primary_metric])
            for name, result in results.items()
            if result["status"] == "success" and primary_metric in result["metrics"]
        ]
        if not candidates and problem == "classification" and primary_metric != "accuracy":
            return self._select_best_framework(results, problem, "accuracy")
        if not candidates and problem == "regression" and primary_metric != "r2":
            return self._select_best_framework(results, problem, "r2")
        if not candidates:
            return "none"
        selector = min if primary_metric in {"rmse", "mse", "mae"} else max
        return selector(candidates, key=lambda item: item[1])[0]
