import pickle

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import logging


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("app.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)


# Завантаження навченої моделі та scaler
with open("models/model.pkl", "rb") as file:
    saved_data = pickle.load(file)

model = saved_data["model"]
scaler = saved_data["scaler"]

app = FastAPI(
    title="Breast Cancer Classification API",
    description="API для класифікації пухлин молочної залози",
    version="1.0.0"
)


class PredictionRequest(BaseModel):
    features: list[float]


@app.get("/")
def home():
    logger.info("Перевірка працездатності API")
    return {"message": "Breast Cancer Classification API is running"}


@app.post("/predict")
def predict(data: PredictionRequest):
    if len(data.features) != 30:
        logger.warning("Отримано некоректну кількість ознак")
        raise HTTPException(
            status_code=400,
            detail="Потрібно передати рівно 30 ознак."
        )

    logger.info("Отримано запит на класифікацію")

    # Підготовка та масштабування вхідних даних
    features = np.array(data.features).reshape(1, -1)
    features = scaler.transform(features)

    # Отримання прогнозу
    prediction = int(model.predict(features)[0])
    probabilities = model.predict_proba(features)[0]

    class_names = {
        0: "Malignant",
        1: "Benign"
    }

    result = {
        "prediction": class_names[prediction],
        "probabilities": {
            class_names[int(class_id)]: float(probability)
            for class_id, probability in zip(model.classes_, probabilities)
        }
    }

    # Після отримання прогнозу:
    logger.info(f"Результат класифікації: {class_names[prediction]}")

    return result

