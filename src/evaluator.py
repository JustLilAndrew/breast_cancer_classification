from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    silhouette_score
)


def evaluate_classification(y_true, y_pred):
    """
    Обчислює основні метрики якості класифікації.

    Parameters:
        y_true: Справжні класи.
        y_pred: Передбачені класи.

    Returns:
        Словник із метриками Accuracy, Precision, Recall та F1-score.
    """
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=0),
        "Recall": recall_score(y_true, y_pred, pos_label=0),
        "F1-score": f1_score(y_true, y_pred, pos_label=0)
    }


def get_confusion_matrix(y_true, y_pred):
    """
    Будує матрицю плутанини для класифікації.

    Parameters:
        y_true: Справжні класи.
        y_pred: Передбачені класи.

    Returns:
        Матриця плутанини.
    """
    return confusion_matrix(y_true, y_pred)


def evaluate_clustering(X, clusters):
    """
    Оцінює якість кластеризації за коефіцієнтом силуету.

    Parameters:
        X: Вхідні ознаки.
        clusters: Призначені кластери.

    Returns:
        Значення Silhouette Score.
    """
    return silhouette_score(X, clusters)