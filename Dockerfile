# Базовий образ Python
FROM python:3.11-slim

# Робоча директорія контейнера
WORKDIR /app

# Копіювання файлу залежностей
COPY requirements.txt .

# Встановлення залежностей
RUN pip install --no-cache-dir -r requirements.txt

# Копіювання застосунку та навченої моделі
COPY app.py .
COPY models/ ./models/

# Порт API
EXPOSE 8000

# Команда запуску застосунку
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]