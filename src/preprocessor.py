import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(X, y):
    """
    Обробляє пропуски, кодує категоріальні ознаки,
    нормалізує дані та розділяє їх на train/test.
    """

    X = X.copy()

    # Розділення даних на навчальну та тестову вибірки
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Визначення числових та категоріальних ознак
    numeric_columns = X_train.select_dtypes(
        include=["number"]
    ).columns

    categorical_columns = X_train.select_dtypes(
        exclude=["number"]
    ).columns

    # Обробка пропусків у числових ознаках
    for column in numeric_columns:
        median_value = X_train[column].median()
        X_train[column] = X_train[column].fillna(median_value)
        X_test[column] = X_test[column].fillna(median_value)

    # Обробка пропусків у категоріальних ознаках
    for column in categorical_columns:
        mode_value = X_train[column].mode()[0]
        X_train[column] = X_train[column].fillna(mode_value)
        X_test[column] = X_test[column].fillna(mode_value)

    # Кодування категоріальних ознак
    X_train = pd.get_dummies(X_train)
    X_test = pd.get_dummies(X_test)

    # Вирівнювання наборів ознак
    X_test = X_test.reindex(
        columns=X_train.columns,
        fill_value=0
    )

    # Нормалізація числових ознак
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test, scaler
