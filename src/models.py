from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression


def train_random_forest(X, y, n_estimators=100):
    """
    Навчає модель Random Forest для класифікації пухлин.

    Parameters:
        X: Навчальні ознаки.
        y: Цільові класи.
        n_estimators: Кількість дерев у лісі.

    Returns:
        Навчена модель Random Forest.
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42
    )

    model.fit(X, y)

    return model


def train_kmeans(X, n_clusters=2):
    """
    Навчає модель K-Means для групування зразків пухлин.

    Parameters:
        X: Навчальні ознаки.
        n_clusters: Кількість кластерів.

    Returns:
        Навчена модель K-Means.
    """
    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    model.fit(X)

    return model


def train_logistic_regression(X, y, C=1.0):
    """
    Навчає модель Logistic Regression для класифікації пухлин.

    Parameters:
        X: Навчальні ознаки.
        y: Цільові класи.
        C: Параметр зворотної сили регуляризації.

    Returns:
        Навчена модель Logistic Regression.
    """
    model = LogisticRegression(
        C=C,
        max_iter=1000,
        random_state=42
    )

    model.fit(X, y)

    return model