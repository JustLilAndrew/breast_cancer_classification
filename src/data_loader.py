from sklearn.datasets import load_breast_cancer
import pandas as pd


def load_dataset():
    """
    Завантажує датасет Breast Cancer Wisconsin.
    Повертає ознаки та цільову змінну.
    """
    dataset = load_breast_cancer(as_frame=True)

    X = dataset.data
    y = dataset.target

    print("Датасет успішно завантажено.")
    print(f"Кількість записів: {X.shape[0]}")
    print(f"Кількість ознак: {X.shape[1]}")
    print(f"Кількість класів: {y.nunique()}")

    return X, y
