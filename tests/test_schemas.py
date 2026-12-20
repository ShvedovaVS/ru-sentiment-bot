"""Tests for src.schemas (Pydantic models)."""

import pytest
from pydantic import ValidationError

from src.schemas import PredictionResponse, ReviewRequest


class TestReviewRequest:
    """Тесты схемы запроса ReviewRequest."""

    def test_valid(self) -> None:
        """Проверка валидного запроса с текстом."""
        req = ReviewRequest(text="Hello world")
        assert req.text == "Hello world"

    def test_missing_field_raises(self) -> None:
        """Проверка ошибки при отсутствии обязательного поля text."""
        with pytest.raises(ValidationError):
            ReviewRequest()

    def test_empty_text_allowed(self) -> None:
        """Проверка, что пустая строка допустима схемой (валидация позже)."""
        req = ReviewRequest(text="")
        assert req.text == ""


class TestPredictionResponse:
    """Тесты схемы ответа PredictionResponse."""

    def test_valid(self) -> None:
        """Проверка валидного ответа со всеми полями."""
        resp = PredictionResponse(text="Hello", sentiment="positive", confidence=0.85)
        assert resp.text == "Hello"
        assert resp.sentiment == "positive"
        assert resp.confidence == 0.85

    def test_missing_fields_raises(self) -> None:
        """Проверка ошибки при отсутствии обязательных полей."""
        with pytest.raises(ValidationError):
            PredictionResponse(text="Hello")
