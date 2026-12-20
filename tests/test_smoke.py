"""Smoke-тесты для проверки запуска и базовой работоспособности API."""

import pytest
import requests

BASE_URL = "http://localhost:8000"


def _service_is_up() -> bool:
    """Проверка доступности сервиса."""
    try:
        response = requests.get(f"{BASE_URL}/ping", timeout=5)
    except requests.ConnectionError:
        return False
    return response.status_code == 200


# Пропускаем весь модуль, если сервис недоступен
pytestmark = pytest.mark.skipif(
    not _service_is_up(),
    reason=f"Сервис не запущен на {BASE_URL}. "
    f"Запустите его (например, make up или make api) и повторите запуск",
)


class TestSmokeAPI:
    """Базовые проверки доступности и корректности ответов API в контейнере."""

    def test_ping(self) -> None:
        """Проверка базовой доступности сервиса."""
        response = requests.get(f"{BASE_URL}/ping", timeout=5)
        assert response.status_code == 200
        assert response.json() == {"message": "pong"}

    def test_home(self) -> None:
        """Проверка главной страницы API."""
        response = requests.get(f"{BASE_URL}/", timeout=5)
        assert response.status_code == 200
        assert response.json() == {"message": "Sentiment API"}

    def test_predict_valid_text(self) -> None:
        """Проверка успешного анализа тональности валидного текста."""
        payload = {"text": "Это просто отличный сервис, мне всё очень нравится!"}
        response = requests.post(f"{BASE_URL}/predict", json=payload, timeout=5)

        assert response.status_code == 200
        data = response.json()

        # Проверяем наличие обязательных полей согласно PredictionResponse
        assert "text" in data
        assert "sentiment" in data
        assert "confidence" in data

        # Проверяем корректность типов и значений
        assert data["sentiment"] in ["positive", "neutral", "negative"]
        assert 0.0 <= data["confidence"] <= 1.0
        assert data["text"] == payload["text"]

    @pytest.mark.parametrize(
        "text, expected_substring",
        [
            ("", "пустым"),
            ("   \t\n   ", "пустым"),
            ("а", "короткий"),
        ],
        ids=["empty_string", "whitespace_only", "short_text"],
    )
    def test_predict_invalid_text_returns_400(
        self, text: str, expected_substring: str
    ) -> None:
        """Параметризованная проверка корректной обработки невалидного текста."""
        payload = {"text": text}
        response = requests.post(f"{BASE_URL}/predict", json=payload, timeout=5)

        assert response.status_code == 400
        data = response.json()
        assert "detail" in data
        assert expected_substring in data["detail"].lower()
