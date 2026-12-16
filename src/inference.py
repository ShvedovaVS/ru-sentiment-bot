"""Общая загрузка моделей, валидация и предсказание для интерфейсов."""

import logging
from collections.abc import Mapping
from pathlib import Path

from src.model import (
    Classifier,
    InferenceResult,
    ensemble_predict,
    load_model,
    predict,
)
from src.preprocessing import validate_text

logger = logging.getLogger(__name__)


class InvalidTextError(ValueError):
    """Текст пустой или недостаточно информативен для анализа."""

    def __init__(self, *, empty: bool = False) -> None:
        """Инициализирует ошибку невалидного текста."""
        self.empty = empty
        message = "Текст не может быть пустым" if empty else "Текст слишком короткий"
        super().__init__(message)


class ModelsUnavailableError(RuntimeError):
    """Ни одна из настроенных моделей не загружена."""


class InferenceService:
    """Загружает модели и предоставляет общий метод предсказания."""

    def __init__(self, model_paths: Mapping[str, str | Path]) -> None:
        """Инициализирует сервис предсказания с путями к моделям."""
        self._model_paths = dict(model_paths)
        self._models: dict[str, Classifier] | None = None

    @property
    def models(self) -> dict[str, Classifier]:
        """Загружает и возвращает словарь доступных моделей."""
        if self._models is None:
            self._models = {}
            for name, path in self._model_paths.items():
                try:
                    self._models[name] = load_model(path)
                except FileNotFoundError:
                    logger.warning("Модель не найдена: %s", path)
                except Exception:
                    logger.exception("Не удалось загрузить модель %s (%s)", name, path)
        return self._models

    def predict_text(self, text: str) -> InferenceResult:
        """Валидирует текст и выбирает одиночное или ансамблевое предсказание."""
        if not text or not text.strip():
            raise InvalidTextError(empty=True)
        if validate_text(text) is None:
            raise InvalidTextError()

        models = self.models
        if not models:
            raise ModelsUnavailableError
        if len(models) >= 2:
            return ensemble_predict(text, models)
        return predict(text, next(iter(models.values())))
