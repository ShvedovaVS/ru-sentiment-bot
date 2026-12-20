"""Tests for src.api (FastAPI endpoints)."""

from collections.abc import Generator
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.api
from src.inference import InferenceService, InvalidTextError, ModelsUnavailableError


@pytest.fixture
def api_app() -> FastAPI:
    """Создает экземпляр FastAPI приложения."""
    return src.api.app


@pytest.fixture
def client(api_app: FastAPI) -> Generator[TestClient, None, None]:
    """Создает базовый тестовый клиент (для эндпоинтов без inference)."""
    with TestClient(api_app) as c:
        yield c


def make_inference_service(
    *,
    models: dict | None = None,
    return_value: dict | None = None,
    side_effect: type[Exception] | Exception | None = None,
) -> MagicMock:
    """Моки для InferenceService.

    Создаёт мок с заданным поведением.
    Если параметры не переданы, используется успешный сценарий:
    одна фейковая модель, предсказание с положительной тональностью.
    """
    service = MagicMock(spec=InferenceService)
    service.models = models if models is not None else {"fake": MagicMock()}

    if side_effect is not None:
        service.predict_text.side_effect = side_effect
    elif return_value is not None:
        service.predict_text.return_value = return_value
    else:
        service.predict_text.return_value = {
            "text": "Hello world",
            "sentiment": "positive",
            "confidence": 0.6,
        }
    return service


class TestPing:
    """Тесты эндпоинта /health."""

    def test_ping(self, client: TestClient) -> None:
        """Проверка работоспособности сервиса."""
        resp = client.get("/ping")
        assert resp.status_code == 200
        assert resp.json() == {"message": "pong"}


class TestHome:
    """Тесты главной страницы API."""

    def test_home(self, client: TestClient) -> None:
        """Проверка ответа главной страницы."""
        resp = client.get("/")
        assert resp.status_code == 200
        assert resp.json() == {"message": "Sentiment API"}


class TestPredict:
    """Тесты эндпоинта /predict."""

    def test_valid_text_200(
        self,
        api_app: FastAPI,
        fake_models: dict[str, MagicMock],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Успешный анализ тональности."""
        service = make_inference_service(models=fake_models)
        monkeypatch.setattr(src.api, "inference_service", service)
        with TestClient(api_app) as client:
            resp = client.post("/predict", json={"text": "Hello world"})
            assert resp.status_code == 200
            data = resp.json()
            assert data["text"] == "Hello world"
            assert data["sentiment"] == "positive"
            assert data["confidence"] == 0.6

    def test_text_is_stripped_in_response(
        self,
        api_app: FastAPI,
        fake_models: dict[str, MagicMock],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """API возвращает очищенный от пробелов текст."""
        service = make_inference_service(models=fake_models)
        monkeypatch.setattr(src.api, "inference_service", service)
        with TestClient(api_app) as client:
            resp = client.post("/predict", json={"text": "  Hello world  "})
            assert resp.status_code == 200
            assert resp.json()["text"] == "Hello world"

    def test_response_shape(
        self,
        api_app: FastAPI,
        fake_models: dict[str, MagicMock],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ответ содержит только поля из PredictionResponse."""
        service = make_inference_service(models=fake_models)
        monkeypatch.setattr(src.api, "inference_service", service)
        with TestClient(api_app) as client:
            resp = client.post("/predict", json={"text": "Hello"})
            assert resp.status_code == 200
            assert set(resp.json().keys()) == {"text", "sentiment", "confidence"}

    def test_no_models_503(
        self,
        api_app: FastAPI,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ошибка 503 при отсутствии моделей."""
        service = make_inference_service(
            models={}, side_effect=ModelsUnavailableError()
        )
        monkeypatch.setattr(src.api, "inference_service", service)
        with TestClient(api_app) as client:
            resp = client.post("/predict", json={"text": "Hello world"})
            assert resp.status_code == 503
            assert "не загружены" in resp.json()["detail"].lower()

    def test_internal_error_500(
        self,
        api_app: FastAPI,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ошибка 500 при внутреннем сбое."""
        service = make_inference_service(side_effect=RuntimeError("boom"))
        monkeypatch.setattr(src.api, "inference_service", service)
        with TestClient(api_app) as client:
            resp = client.post("/predict", json={"text": "Hello world"})
            assert resp.status_code == 500
            assert "ошибка" in resp.json()["detail"].lower()

    @pytest.mark.parametrize(
        "text, side_effect, expected_in_detail",
        [
            ("", InvalidTextError(empty=True), "пустым"),
            ("   ", InvalidTextError(empty=True), "пустым"),
            ("a", InvalidTextError(), "короткий"),
        ],
    )
    def test_invalid_text_400(
        self,
        api_app: FastAPI,
        text: str,
        side_effect: Exception,
        expected_in_detail: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Ошибка 400 при невалидном тексте."""
        service = make_inference_service(side_effect=side_effect)
        monkeypatch.setattr(src.api, "inference_service", service)
        with TestClient(api_app) as client:
            resp = client.post("/predict", json={"text": text})
            assert resp.status_code == 400
            assert expected_in_detail in resp.json()["detail"]
