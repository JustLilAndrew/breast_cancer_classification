from src.data_loader import load_dataset
from src.preprocessor import preprocess_data
from sklearn.metrics import accuracy_score
from src.models import train_random_forest, train_kmeans, train_logistic_regression
from sklearn.metrics import silhouette_score
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.decomposition import PCA

from src.evaluator import (
    evaluate_classification,
    get_confusion_matrix,
    evaluate_clustering
)
import pickle
import os


X, y = load_dataset()

X_train, X_test, y_train, y_test, scaler = preprocess_data(X, y)

# Дослідження Random Forest
# print("\n=== Random Forest ===")

# for n in [10, 50, 100]:
#     model = train_random_forest(X_train, y_train, n_estimators=n)
#     predictions = model.predict(X_test)

#     accuracy = accuracy_score(y_test, predictions)

#     print(f"n_estimators={n}, Accuracy={accuracy:.4f}")

# Дослідження Logistic Regression
# print("\n=== Logistic Regression ===")

# for c in [0.01, 0.1, 1]:
#     model = train_logistic_regression(X_train, y_train, C=c)
#     predictions = model.predict(X_test)

#     accuracy = accuracy_score(y_test, predictions)

#     print(f"C={c}, Accuracy={accuracy:.4f}")


# # Навчання найкращих моделей
# rf_model = train_random_forest(X_train, y_train, n_estimators=50)
# lr_model = train_logistic_regression(X_train, y_train, C=1)
#
# # Отримання прогнозів
# rf_predictions = rf_model.predict(X_test)
# lr_predictions = lr_model.predict(X_test)


# # Оцінювання Random Forest
# rf_metrics = evaluate_classification(y_test, rf_predictions)
#
# print("\n=== Random Forest ===")
# for metric, value in rf_metrics.items():
#     print(f"{metric}: {value:.4f}")
#
#
# # Оцінювання Logistic Regression
# lr_metrics = evaluate_classification(y_test, lr_predictions)
#
# print("\n=== Logistic Regression ===")
# for metric, value in lr_metrics.items():
#     print(f"{metric}: {value:.4f}")
#
#
# # Матриця плутанини Random Forest
# rf_cm = get_confusion_matrix(y_test, rf_predictions)
#
# ConfusionMatrixDisplay(
#     confusion_matrix=rf_cm,
#     display_labels=["Malignant", "Benign"]
# ).plot(cmap="Blues")
#
# plt.title("Random Forest Confusion Matrix")
# plt.show()
#
#
# # Матриця плутанини Logistic Regression
# lr_cm = get_confusion_matrix(y_test, lr_predictions)
#
# ConfusionMatrixDisplay(
#     confusion_matrix=lr_cm,
#     display_labels=["Malignant", "Benign"]
# ).plot(cmap="Greens")
#
# plt.title("Logistic Regression Confusion Matrix")
# plt.show()
#
#
# # Порівняльна таблиця
# comparison = pd.DataFrame({
#     "Metric": rf_metrics.keys(),
#     "Random Forest": rf_metrics.values(),
#     "Logistic Regression": lr_metrics.values()
# })
#
# print("\n=== Model Comparison ===")
# print(comparison.to_string(index=False))
#
#
# # Графік порівняння моделей
# comparison_plot = comparison.set_index("Metric")
#
# comparison_plot.plot(
#     kind="bar",
#     figsize=(9, 5)
# )
#
# plt.title("Random Forest vs Logistic Regression")
# plt.ylabel("Score")
# plt.ylim(0, 1.05)
# plt.xticks(rotation=0)
# plt.grid(axis="y", alpha=0.3)
# plt.legend()
# plt.tight_layout()
# plt.show()

# # Дослідження K-Means
# print("\n=== K-Means ===")
#
# inertias = []
#
# for k in range(2, 11):
#     model = train_kmeans(X_train, n_clusters=k)
#     inertias.append(model.inertia_)
#
# plt.figure(figsize=(8, 5))
# plt.plot(range(2, 11), inertias, marker="o")
# plt.title("Elbow Method")
# plt.xlabel("Number of Clusters (k)")
# plt.ylabel("Inertia")
# plt.xticks(range(2, 11))
# plt.grid(True)
# plt.show()
#
# for k in range(2, 11):
#    model = train_kmeans(X_train, n_clusters=k)
#
#    clusters = model.predict(X_train)
#
#    score = silhouette_score(X_train, clusters)
#
#    print(f"n_clusters={k}, Silhouette Score={score:.4f}")
#
# # Навчання K-Means з обраною кількістю кластерів
# kmeans_model = train_kmeans(X_train, n_clusters=2)
# clusters = kmeans_model.predict(X_train)
#
# # Зменшення розмірності до двох компонент
# pca = PCA(n_components=2)
# X_pca = pca.fit_transform(X_train)
#
# # Візуалізація кластерів
# plt.figure(figsize=(8, 5))
# plt.scatter(
#     X_pca[:, 0],
#     X_pca[:, 1],
#     c=clusters,
#     cmap="viridis",
#     alpha=0.7
# )
#
# plt.title("K-Means Clustering with PCA")
# plt.xlabel("Principal Component 1")
# plt.ylabel("Principal Component 2")
# plt.colorbar(label="Cluster")
# plt.grid(True)
# plt.show()

# # Створення папки для моделей, якщо її ще немає
# os.makedirs("models", exist_ok=True)
#
# # Збереження моделі разом зі StandardScaler
# with open("models/model.pkl", "wb") as file:
#     pickle.dump({
#         "model": lr_model,
#         "scaler": scaler
#     }, file)
#
# print("Модель успішно збережено!")


