# Группа ИИНм-1-25, Магданов А.Р.
import json
import logging
import os
from pathlib import Path
from typing import Dict

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi


class DynamicDataManager:
    def __init__(self):
        self.supported_datasets = self._load_dataset_configs()

    def _load_dataset_configs(self) -> Dict:
        default_path = Path(__file__).resolve().parents[1] / "config" / "dataset_configs.json"
        config_path = Path(os.getenv("DATASET_CONFIG_PATH", str(default_path)))
        if not config_path.exists():
            config_path = Path("/opt/airflow/config/dataset_configs.json")
        with config_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _authenticate_kaggle(self):
        try:
            from airflow.hooks.base import BaseHook

            connection = BaseHook.get_connection("kaggle_default")
            if connection.login:
                os.environ["KAGGLE_USERNAME"] = connection.login
            if connection.password:
                os.environ["KAGGLE_KEY"] = connection.password
        except Exception as exc:
            logging.info("Используются переменные окружения Kaggle: %s", exc)
        api = KaggleApi()
        api.authenticate()
        return api

    def download_dataset(self, dataset_name: str) -> pd.DataFrame:
        """Динамическая загрузка датасета по имени."""
        if dataset_name not in self.supported_datasets:
            raise ValueError(f"Dataset {dataset_name} not supported")
        config = self.supported_datasets[dataset_name]
        try:
            api = self._authenticate_kaggle()
            download_path = Path(f"/tmp/{dataset_name}")
            download_path.mkdir(parents=True, exist_ok=True)
            api.dataset_download_files(config["kaggle_dataset"], path=str(download_path), unzip=True)
            csv_files = sorted(download_path.rglob("*.csv"))
            if not csv_files:
                raise FileNotFoundError(f"No CSV file found for {dataset_name}")
            target = config["target_column"]
            for file in csv_files:
                candidate = pd.read_csv(file)
                if target in candidate.columns:
                    df = candidate
                    break
            else:
                raise ValueError(f"Целевой столбец {target} не найден ни в одном CSV")
            logging.info("Dataset %s loaded. Shape: %s", dataset_name, df.shape)
            return df
        except Exception as exc:
            logging.error("Error downloading %s: %s", dataset_name, exc)
            raise

    def auto_preprocess_data(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Автоматическая предобработка данных."""
        config = self.supported_datasets[dataset_name]
        target = config["target_column"]
        df_processed = df.copy()
        df_processed.columns = [str(column).strip() for column in df_processed.columns]

        for col in df_processed.columns:
            if col != target and df_processed[col].nunique(dropna=False) == len(df_processed):
                df_processed = df_processed.drop(col, axis=1)

        for col in df_processed.columns:
            if df_processed[col].isna().all():
                if col == target:
                    raise ValueError("Целевой столбец полностью пуст")
                df_processed = df_processed.drop(columns=[col])
            elif df_processed[col].isnull().sum() > 0:
                if df_processed[col].dtype in ["object", "category"]:
                    df_processed[col] = df_processed[col].fillna(df_processed[col].mode()[0])
                else:
                    df_processed[col] = df_processed[col].fillna(df_processed[col].median())

        df_processed = df_processed.dropna(subset=[target]).reset_index(drop=True)
        categorical_columns = df_processed.select_dtypes(include=["object", "category"]).columns
        for col in categorical_columns:
            if col != target or config["problem_type"] == "classification":
                df_processed[col] = df_processed[col].astype(str).astype("category").cat.codes
        return df_processed

    def validate_dataset(self, df: pd.DataFrame, dataset_name: str) -> bool:
        """Валидация датасета."""
        config = self.supported_datasets[dataset_name]
        if config["target_column"] not in df.columns:
            logging.error("Target column %s not found", config["target_column"])
            return False
        if len(df) < 10:
            logging.error("Dataset too small")
            return False
        if df[config["target_column"]].dropna().nunique() < 2:
            logging.error("Target column has fewer than two values")
            return False
        return True
