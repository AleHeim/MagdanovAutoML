# Группа ИИНм-1-25, Магданов А.Р.
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def save_predictions_to_sqlite(features: pd.DataFrame, predictions, database_path="/tmp/inference_results.db"):
    """Сохранение каждого пакетного прогноза в отдельное хранилище SQLite."""
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                inference_timestamp TEXT NOT NULL,
                features_json TEXT NOT NULL,
                prediction REAL NOT NULL
            )
            """
        )
        rows = [
            (timestamp, json.dumps(record, default=str), float(prediction))
            for record, prediction in zip(features.to_dict(orient="records"), predictions)
        ]
        connection.executemany(
            "INSERT INTO predictions (inference_timestamp, features_json, prediction) VALUES (?, ?, ?)",
            rows,
        )
        connection.commit()
    finally:
        connection.close()
    return {"database_path": str(path), "saved_predictions": len(rows), "timestamp": timestamp}
