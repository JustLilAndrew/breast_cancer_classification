
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from evidently import Report
from evidently.presets import DataDriftPreset


# Завантаження початкового датасету
dataset = load_breast_cancer(as_frame=True)

X = dataset.data
y = dataset.target

# Розділення на навчальну та тестову вибірки
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Створення звіту про дрейф даних
report = Report([
    DataDriftPreset()
])

result = report.run(
    current_data=X_test,
    reference_data=X_train
)

# Збереження HTML-звіту
os.makedirs("reports", exist_ok=True)

result.save_html("reports/data_drift_report.html")

print("Звіт про Data Drift успішно створено!")
print("Файл: reports/data_drift_report.html")
