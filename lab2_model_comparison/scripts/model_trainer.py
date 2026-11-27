# Группа ИИНм-1-25, Магданов А.Р.
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from xgboost import XGBClassifier


class ModelTrainer:
    def __init__(self):
        self.models = {
            "logistic_regression": LogisticRegression(random_state=42, max_iter=1000),
            "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "svm": SVC(probability=True, random_state=42),
            "xgboost": XGBClassifier(random_state=42, eval_metric="logloss"),
        }
        self.feature_columns = [
            "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "FamilySize", "IsAlone"
        ]

    def prepare_features(self, train_df, test_df):
        """Подготовка признаков для обучения."""
        X_train = train_df[self.feature_columns]
        y_train = train_df["Survived"]
        X_test = test_df[self.feature_columns]
        if "Survived" in test_df.columns:
            return X_train, X_test, y_train, test_df["Survived"]
        return X_train, X_test, y_train, None

    def evaluate_model(self, model, X_test, y_test, model_name):
        """Оценка модели и создание визуализаций."""
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1_score": f1_score(y_test, y_pred, zero_division=0),
        }
        if y_pred_proba is not None:
            metrics["roc_auc"] = roc_auc_score(y_test, y_pred_proba)
        cm = confusion_matrix(y_test, y_pred)
        self._create_confusion_matrix_plot(cm, model_name)
        self._create_feature_importance_plot(model, X_test.columns, model_name)
        return metrics, cm

    def _create_confusion_matrix_plot(self, cm, model_name):
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"Confusion Matrix - {model_name}")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.savefig(f"/tmp/confusion_matrix_{model_name}.png")
        plt.close()

    def _create_feature_importance_plot(self, model, feature_names, model_name):
        try:
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                indices = np.argsort(importances)[::-1]
                plt.figure(figsize=(10, 6))
                plt.title(f"Feature Importance - {model_name}")
                plt.bar(range(len(importances)), importances[indices])
                plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
                plt.tight_layout()
                plt.savefig(f"/tmp/feature_importance_{model_name}.png")
                plt.close()
        except Exception as exc:
            logging.warning("Could not create feature importance plot for %s: %s", model_name, exc)

    def train_single_model(self, model_name, train_df, validation_df):
        """Обучение одной модели в отдельном MLflow run."""
        if model_name not in self.models:
            raise ValueError(f"Unknown model: {model_name}")
        model = self.models[model_name]
        X_train, X_val, y_train, y_val = self.prepare_features(train_df, validation_df)
        if y_val is None:
            raise ValueError("Для оценки нужен столбец Survived в validation_df")

        with mlflow.start_run(run_name=model_name) as run:
            logging.info("Training %s...", model_name)
            mlflow.log_params(model.get_params())
            model.fit(X_train, y_train)
            metrics, _ = self.evaluate_model(model, X_val, y_val, model_name)
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, model_name)
            mlflow.log_artifact(f"/tmp/confusion_matrix_{model_name}.png", "plots")
            importance_path = Path(f"/tmp/feature_importance_{model_name}.png")
            if importance_path.exists():
                mlflow.log_artifact(str(importance_path), "plots")
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("features_used", str(self.feature_columns))
            mlflow.log_metric("training_samples", len(X_train))
            mlflow.log_metric("validation_samples", len(X_val))
            logging.info("%s - Accuracy: %.4f", model_name, metrics["accuracy"])
            return {"model_name": model_name, "metrics": metrics, "run_id": run.info.run_id}

    def train_models(self, train_df, test_df, experiment_name="titanic_model_comparison"):
        """Последовательный вариант для Colab; параллелизм обеспечивается DAG."""
        mlflow.set_experiment(experiment_name)
        X_train, _, y_train, _ = self.prepare_features(train_df, test_df)
        train_split, val_split = train_test_split(
            train_df, test_size=0.2, random_state=42, stratify=y_train
        )
        results = {}
        for model_name in self.models:
            results[model_name] = self.train_single_model(model_name, train_split, val_split)
        return results

    def find_best_model(self, results, metric="f1_score"):
        """Нахождение лучшей модели по выбранной метрике."""
        best_model_name = max(results, key=lambda name: results[name]["metrics"][metric])
        return best_model_name, results[best_model_name]
