"""Загрузка моделей и предсказание тональности."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol, TypedDict, cast

import joblib

from src.labels import LABEL_TO_ID, LABELS
from src.preprocessing import clean_text


class Classifier(Protocol):
    """Минимальный интерфейс вероятностного классификатора приложения."""

    classes_: Iterable[int]

    def predict_proba(self, texts: list[str]) -> Any:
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


class KerasLSTMClassifier:
    """Адаптер LSTM из Keras к интерфейсу sklearn-подобного классификатора."""

    classes_ = tuple(sorted(LABELS))

    def __init__(self, model: Any, tokenizer: Any, max_len: int) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._max_len = max_len

    def predict_proba(self, texts: list[str]) -> Any:
        """Токенизирует тексты и возвращает вероятности классов."""
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        sequences = self._tokenizer.texts_to_sequences(texts)
        padded = pad_sequences(
            sequences,
            maxlen=self._max_len,
            padding="post",
            truncating="pre",
        )
        return self._model.predict(padded, verbose=0)


class RuBERTClassifier:
    """Адаптер Hugging Face ruBERT к интерфейсу sklearn-подобного классификатора."""

    classes_ = tuple(sorted(LABELS))

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        torch_module: Any,
        max_length: int,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._torch = torch_module
        self._max_length = max_length

    def predict_proba(self, texts: list[str]) -> Any:
        """Токенизирует тексты и возвращает softmax-вероятности ruBERT."""
        inputs = self._tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self._max_length,
            return_tensors="pt",
        )
        with self._torch.inference_mode():
            logits = self._model(**inputs).logits
            probabilities = self._torch.softmax(logits, dim=-1)
        return probabilities.cpu().numpy()


def _read_model_metadata(path: Path, model_name: str) -> dict[str, Any]:
    """Читает и проверяет метаданные, общие для нейросетевых артефактов."""
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл метаданных: {path}")

    metadata = json.loads(path.read_text(encoding="utf-8"))
    stored_labels = metadata.get("label_to_id")
    if not isinstance(stored_labels, dict):
        raise TypeError(f"В {path} отсутствует соответствие label_to_id")
    normalized_labels = {label: int(class_id) for label, class_id in stored_labels.items()}
    if normalized_labels != LABEL_TO_ID:
        raise ValueError(
            f"Метки {model_name} в {path} не совпадают с src.labels.LABEL_TO_ID"
        )

    model_metadata = metadata.get(model_name.lower())
    if not isinstance(model_metadata, dict):
        raise TypeError(f"В {path} отсутствуют параметры модели {model_name}")
    return model_metadata


def _load_lstm_model(path: Path) -> KerasLSTMClassifier:
    """Загружает Keras-модель и tokenizer, сохранённые обучающим ноутбуком."""
    from tensorflow.keras.models import load_model as load_keras_model
    from tensorflow.keras.preprocessing.text import tokenizer_from_json

    tokenizer_path = path.with_name("lstm_tokenizer.json")
    metadata_path = path.with_name("model_metrics.json")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Не найден tokenizer LSTM: {tokenizer_path}")
    model_metadata = _read_model_metadata(metadata_path, "lstm")
    tokenizer = tokenizer_from_json(tokenizer_path.read_text(encoding="utf-8"))
    model = load_keras_model(path, compile=False)
    if model.output_shape[-1] != len(LABELS):
        raise ValueError("LSTM должна возвращать вероятности для трёх классов")
    return KerasLSTMClassifier(model, tokenizer, int(model_metadata["max_len"]))


def _load_rubert_model(path: Path) -> RuBERTClassifier:
    """Загружает локальные веса и tokenizer ruBERT, экспортированные ноутбуком."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    metadata_path = path.parent / "model_metrics.json"
    model_metadata = _read_model_metadata(metadata_path, "rubert")
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        local_files_only=True,
    )
    id_to_label = {
        int(class_id): label for class_id, label in model.config.id2label.items()
    }
    if id_to_label != LABELS:
        raise ValueError("Порядок классов ruBERT не совпадает с src.labels.LABELS")
    model.to("cpu")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return RuBERTClassifier(
        model,
        tokenizer,
        torch,
        int(model_metadata["max_length"]),
    )


def load_model(path: str | Path) -> Classifier:
    """Загружает sklearn-, Keras- или Hugging Face-модель по артефакту."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"Файл модели не найден: {model_path}")
    if model_path.suffix == ".pkl":
        return cast(Classifier, joblib.load(model_path))
    if model_path.suffix == ".keras":
        return _load_lstm_model(model_path)
    if model_path.is_dir():
        return _load_rubert_model(model_path)
    raise ValueError(f"Неподдерживаемый формат модели: {model_path}")


def predict(text: str, model: Classifier) -> PredictionResult:
    """Возвращает {'text': ..., 'sentiment': ..., 'confidence': ..., 'proba': ...}."""
    cleaned = clean_text(text)
    proba = model.predict_proba([cleaned])[0]
    idx = int(proba.argmax())
    class_labels = [LABELS[int(class_id)] for class_id in model.classes_]

    # Полное распределение вероятностей по всем классам
    proba_dict = {
        label: float(probability) for label, probability in zip(class_labels, proba)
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