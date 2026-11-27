# Группа ИИНм-1-25, Магданов А.Р.
import logging

from sklearn.preprocessing import LabelEncoder


def preprocess_titanic_data(train_df, test_df):
    """Базовая предобработка данных Titanic."""
    import pandas as pd

    combined = pd.concat([train_df, test_df], ignore_index=True, sort=False)
    logging.info("Исходные данные - Train: %s, Test: %s", train_df.shape, test_df.shape)

    combined["Age"] = combined["Age"].fillna(combined["Age"].median())
    combined["Embarked"] = combined["Embarked"].fillna(combined["Embarked"].mode()[0])
    combined["Fare"] = combined["Fare"].fillna(combined["Fare"].median())

    combined["FamilySize"] = combined["SibSp"] + combined["Parch"] + 1
    combined["IsAlone"] = (combined["FamilySize"] == 1).astype(int)

    label_encoders = {}
    categorical_cols = ["Sex", "Embarked"]
    for col in categorical_cols:
        le = LabelEncoder()
        combined[col] = le.fit_transform(combined[col].astype(str))
        label_encoders[col] = le

    processed_train = combined.iloc[: len(train_df)].copy()
    processed_test = combined.iloc[len(train_df) :].copy()
    if "Survived" in processed_test.columns:
        processed_test = processed_test.drop("Survived", axis=1)

    logging.info("После обработки - Train: %s, Test: %s", processed_train.shape, processed_test.shape)
    return processed_train, processed_test, label_encoders
