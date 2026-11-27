# Группа ИИНм-1-25, Магданов А.Р.
import logging
from datetime import datetime

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

FEATURE_COLUMNS = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "FamilySize", "IsAlone"]


class ModelRetrainer:
    def __init__(self, mlflow_tracking_uri="http://mlflow:5000"):
        self.mlflow_tracking_uri = mlflow_tracking_uri
        mlflow.set_tracking_uri(mlflow_tracking_uri)
        self.client = MlflowClient(mlflow_tracking_uri)

    def get_production_model(self, model_name: str):
        try:
            versions = self.client.get_latest_versions(model_name, stages=["Production"])
            return versions[0] if versions else None
        except Exception as exc:
            logging.warning("No production model found for %s: %s", model_name, exc)
            return None

    def check_retraining_conditions(self, model_name: str, drift_metrics: dict) -> bool:
        production_model = self.get_production_model(model_name)
        if not production_model:
            logging.info("No production model found - retraining needed")
            return True
        conditions = {
            "data_drift_detected": drift_metrics["drift_detected"],
            "high_drift_score": drift_metrics["drift_score"] > 0.1,
            "many_features_drifted": drift_metrics["share_drifted_features"] > 0.3,
            "model_old": self._is_model_old(production_model.creation_timestamp),
        }
        should_retrain = any(conditions.values())
        logging.info("Retraining conditions: %s", conditions)
        return should_retrain

    def _is_model_old(self, creation_timestamp: int, days_threshold: int = 30) -> bool:
        creation_date = datetime.fromtimestamp(creation_timestamp / 1000)
        return (datetime.now() - creation_date).days > days_threshold

    def retrain_model(self, train_df: pd.DataFrame, model_name: str, target_column: str):
        """Переобучение модели и регистрация новой версии."""
        with mlflow.start_run(run_name=f"retraining_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}") as run:
            X = train_df[FEATURE_COLUMNS]
            y = train_df[target_column]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="weighted")
            mlflow.log_params(model.get_params())
            mlflow.log_metrics({
                "accuracy": accuracy,
                "f1_score": f1,
                "training_samples": len(X_train),
                "retraining_timestamp": datetime.now().timestamp(),
            })
            mlflow.sklearn.log_model(model, "model")
            try:
                self.client.create_registered_model(model_name)
            except Exception:
                logging.info("Model %s already exists", model_name)
            new_version = self.client.create_model_version(
                name=model_name,
                source=f"runs:/{run.info.run_id}/model",
                run_id=run.info.run_id,
            )
            if self._is_new_model_better(new_version.version, model_name):
                self.client.transition_model_version_stage(
                    name=model_name,
                    version=new_version.version,
                    stage="Production",
                    archive_existing_versions=True,
                )
                logging.info("New model version %s promoted to Production", new_version.version)
            else:
                logging.info("New model is not better than current production model")
            return new_version.version

    def _is_new_model_better(self, new_version: str, model_name: str) -> bool:
        try:
            new_run_id = self.client.get_model_version(model_name, new_version).run_id
            new_metrics = self.client.get_run(new_run_id).data.metrics
            prod_model = self.get_production_model(model_name)
            if prod_model:
                prod_metrics = self.client.get_run(prod_model.run_id).data.metrics
                return new_metrics.get("f1_score", 0) > prod_metrics.get("f1_score", 0)
            return True
        except Exception as exc:
            logging.error("Error comparing models: %s", exc)
            return False
