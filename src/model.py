"""Загрузка моделей и предсказание тональности."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Protocol, TypedDict, cast

import joblib
import numpy as np

from src.labels import LABELS
from src.preprocessing import clean_text


class Classifier(Protocol):
    """Минимальный интерфейс вероятностного классификатора приложения."""

    classes_: Iterable[int]

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Возвращает вероятности классов для переданных текстов."""


class PredictionResult(TypedDict):
    """Результат одной модели."""

    text: str
    sentiment: str
    confidence: float
    proba: dict[str, float]


class ModelPredictionResult(PredictionResult):
    """Результат одной модели с её названием."""

    model: str


class EnsembleResult(TypedDict):
    """Результат ансамблевого предсказания."""

    text: str
    sentiment: str
    confidence: float
    models_results: list[ModelPredictionResult]
    class_scores: dict[str, float]


InferenceResult = PredictionResult | EnsembleResult


def load_model(path: str | Path) -> Classifier:
    """Загружает модели через путь."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")
    if model_path.suffix == ".pkl":
        return cast(Classifier, joblib.load(model_path))
    raise ValueError(f"Неподдерживаемый формат модели: {model_path}")


def predict(text: str, model: Classifier) -> PredictionResult:
    """Возвращает {'text': ..., 'sentiment': ..., 'confidence': ..., 'proba': ...}."""
    cleaned = clean_text(text)
    proba = model.predict_proba([cleaned])[0]
    idx = int(proba.argmax())
    class_labels = [LABELS[int(class_id)] for class_id in model.classes_]

    # Полное распределение вероятностей по всем классам
    proba_dict = {
        label: float(probability)
        for label, probability in zip(class_labels, proba, strict=False)
    }
    sentiment = class_labels[idx]

    return {
        "text": text,
        "sentiment": sentiment,
        "confidence": float(proba[idx]),
        "proba": proba_dict,
    }


def predict_with_all(
    text: str, models: dict[str, Classifier]
) -> list[ModelPredictionResult]:
    """Анализирует текст всеми моделями и возвращает список результатов."""
    results: list[ModelPredictionResult] = []
    for name, model in models.items():
        result: ModelPredictionResult = {**predict(text, model), "model": name}
        results.append(result)
    return results


def ensemble_predict(
    text: str,
    models: dict[str, Classifier],
) -> EnsembleResult:
    """Совместное предсказание: усреднение полных распределений вероятностей."""
    if not models:
        return {
            "text": text,
            "sentiment": "unknown",
            "confidence": 0.0,
            "models_results": [],
            "class_scores": {"positive": 0.0, "neutral": 0.0, "negative": 0.0},
        }

    results = predict_with_all(text, models)
    num_models = len(models)

    # Усредняем полные распределения вероятностей по всем моделям
    averaged = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
    for r in results:
        for label, prob in r["proba"].items():
            averaged[label] += prob

    for label in averaged:
        averaged[label] /= num_models

    # Выбираем класс с максимальной средней вероятностью
    best_sentiment = max(averaged, key=lambda label: averaged[label])
    best_confidence = averaged[best_sentiment]

    return {
        "text": text,
        "sentiment": best_sentiment,
        "confidence": best_confidence,
        "models_results": results,
        "class_scores": averaged,
    }
