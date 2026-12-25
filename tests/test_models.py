
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from src.models import train_random_forest, train_logistic_regression


def prepare_data():
    """Завантажує та готує дані для тестування моделей."""
    dataset = load_breast_cancer()

    X = dataset.data
    y = dataset.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


def test_data_dimensions():
    """Перевіряє розмірність навчальних і тестових даних."""
    X_train, X_test, y_train, y_test = prepare_data()

    assert X_train.shape[1] == 30
    assert X_test.shape[1] == 30
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)


def test_models_training():
    """Перевіряє, що моделі успішно навчаються."""
    X_train, X_test, y_train, y_test = prepare_data()

    rf_model = train_random_forest(X_train, y_train, n_estimators=50)
    lr_model = train_logistic_regression(X_train, y_train, C=1)

    assert rf_model is not None
    assert lr_model is not None

    assert hasattr(rf_model, "predict")
    assert hasattr(lr_model, "predict")


def test_models_accuracy():
    """Перевіряє, що точність моделей перевищує 0.5."""
    X_train, X_test, y_train, y_test = prepare_data()

    rf_model = train_random_forest(X_train, y_train, n_estimators=50)
    lr_model = train_logistic_regression(X_train, y_train, C=1)

    rf_predictions = rf_model.predict(X_test)
    lr_predictions = lr_model.predict(X_test)

    assert accuracy_score(y_test, rf_predictions) > 0.5
    assert accuracy_score(y_test, lr_predictions) > 0.5

