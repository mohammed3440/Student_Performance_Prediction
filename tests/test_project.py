
import pandas as pd
import pytest
import joblib
import config

from data_processing import load_data, clean_data, transform_data
from model import load_processed_data, split_data, predict_grade


def test_load_data():
    df = load_data()
    assert df.shape == (395, 33)


def test_clean_data():
    df = load_data()
    cleaned = clean_data(df)

    assert cleaned.isnull().sum().sum() == 0
    assert cleaned.duplicated().sum() == 0


def test_invalid_data():
    df = load_data().head(4).copy()

    df.loc[0, "G1"] = 25
    df.loc[1, "absences"] = -5

    cleaned = clean_data(df)

    assert len(cleaned) == 2


def test_transform_data():
    df = clean_data(load_data())
    X, y = transform_data(df)

    assert X.columns.tolist() == config.FEATURES
    assert y.name == config.TARGET
    assert len(X) == len(y)


def test_split_data():
    X, y = load_processed_data()

    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) == 316
    assert len(X_test) == 79
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_prediction():
    model = joblib.load(config.MODEL_PATH)

    prediction = predict_grade(model, 2, 0, 4, 14, 16)

    assert config.MIN_GRADE <= prediction <= config.MAX_GRADE
    assert prediction == pytest.approx(15.90, abs=0.01)


def test_missing_dataset(monkeypatch):
    monkeypatch.setattr(
        config, "RAW_DATA_PATH", "nonexistent.csv"
    )

    with pytest.raises(FileNotFoundError):
        load_data()
