# Breast Cancer Classification Project

## Опис проєкту

Проєкт призначений для аналізу та класифікації пухлин молочної залози
за допомогою методів машинного навчання.

Використовується набір даних Breast Cancer Wisconsin (Diagnostic)
з бібліотеки scikit-learn.

У проєкті реалізовано:
- Класифікацію за допомогою Random Forest.
- Класифікацію за допомогою Logistic Regression.
- Кластеризацію за допомогою K-Means.
- Оцінювання якості моделей.
- Unit-тестування моделей.

## Використані технології

- Python
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pytest

## Структура проєкту

- data/ - дані проєкту.
- src/ - модулі завантаження даних, обробки та навчання моделей.
- tests/ - unit-тести.
- models/ - збережені навчені моделі.
- main.py - основний файл запуску проєкту.

## Встановлення та запуск

1. Клонувати репозиторій:

   git clone [https://github.com/JustLilAndrew/breast_cancer_classification.git]

2. Перейти до папки проєкту:

   cd breast_cancer_project

3. Встановити залежності:

   pip install -r requirements.txt

4. Запустити проєкт:

   python main.py

## Запуск тестів

Для запуску unit-тестів виконайте:

   pytest tests/

## Призначення

Проєкт має навчально-дослідницький характер і не призначений
для використання як самостійний інструмент клінічної діагностики.