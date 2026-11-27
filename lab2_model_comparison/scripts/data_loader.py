# Группа ИИНм-1-25, Магданов А.Р.
import logging
import os
from pathlib import Path

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi
from sklearn.model_selection import train_test_split


def _authenticate_kaggle():
    """Получает ключи из Airflow Connection либо из переменных окружения."""
    try:
        from airflow.hooks.base import BaseHook

        connection = BaseHook.get_connection("kaggle_default")
        if connection.login:
            os.environ["KAGGLE_USERNAME"] = connection.login
        if connection.password:
            os.environ["KAGGLE_KEY"] = connection.password
    except Exception as exc:
        logging.info("Airflow Connection недоступно, используется Kaggle API config: %s", exc)

    api = KaggleApi()
    api.authenticate()
    return api


def download_titanic_data():
    """Загрузка датасета Titanic с Kaggle."""
    try:
        api = _authenticate_kaggle()
        dataset_name = "heptapod/titanic"
        download_path = Path(os.getenv("TITANIC_DOWNLOAD_PATH", "/tmp/titanic_data"))
        download_path.mkdir(parents=True, exist_ok=True)
        api.dataset_download_files(dataset_name, path=str(download_path), unzip=True)

        train_path = download_path / "train.csv"
        test_path = download_path / "test.csv"
        if train_path.exists() and test_path.exists():
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)
        else:
            csv_files = sorted(download_path.glob("*.csv"))
            if not csv_files:
                raise FileNotFoundError("В архиве Kaggle не найден CSV-файл")
            full_df = max((pd.read_csv(path) for path in csv_files), key=len)
            if "Survived" not in full_df.columns:
                raise ValueError("В датасете отсутствует целевой столбец Survived")
            full_df = full_df.dropna(subset=["Survived"]).copy()
            full_df["Survived"] = full_df["Survived"].astype(int)
            train_df, test_df = train_test_split(
                full_df, test_size=0.2, random_state=42, stratify=full_df["Survived"]
            )
            test_df = test_df.drop(columns=["Survived"])
            train_df = train_df.reset_index(drop=True)
            test_df = test_df.reset_index(drop=True)

        logging.info("Данные загружены. Train shape: %s, Test shape: %s", train_df.shape, test_df.shape)
        return train_df, test_df
    except Exception as exc:
        logging.error("Ошибка при загрузке данных: %s", exc)
        raise


def save_data_locally(train_df, test_df, path="/tmp/titanic_processed"):
    """Сохранение данных для передачи между задачами."""
    os.makedirs(path, exist_ok=True)
    train_df.to_csv(f"{path}/train.csv", index=False)
    test_df.to_csv(f"{path}/test.csv", index=False)


def load_data_from_local(path="/tmp/titanic_processed"):
    """Загрузка данных из локального хранилища."""
    train_df = pd.read_csv(f"{path}/train.csv")
    test_df = pd.read_csv(f"{path}/test.csv")
    return train_df, test_df
