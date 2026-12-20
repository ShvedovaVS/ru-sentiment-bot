"""Common fixtures for tests."""

from collections.abc import Generator
from unittest.mock import MagicMock

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def mock_bot_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Возвращает фейковый токен для бота."""
    monkeypatch.setenv("BOT_TOKEN", "test_token_for_mocking")


@pytest.fixture(autouse=True)
def _prevent_real_model_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[MagicMock, None, None]:
    """Возвращает фейковую модель с predict_proba."""
    fake_pipeline = MagicMock()
    fake_pipeline.predict_proba.return_value = np.array([[0.1, 0.2, 0.7]])
    fake_pipeline.predict.return_value = np.array([2])
    import joblib

    monkeypatch.setattr(joblib, "load", MagicMock(return_value=fake_pipeline))
    return fake_pipeline


@pytest.fixture
def fake_model() -> MagicMock:
    """Одна фейковая модель (для тестов одной модели)."""
    model = MagicMock()
    model.predict_proba.return_value = np.array([[0.1, 0.2, 0.7]])
    return model


@pytest.fixture
def fake_models(fake_model: MagicMock) -> dict[str, MagicMock]:
    """Две фейковые модели (для тестов ансамбля)."""
    model2 = MagicMock()
    model2.predict_proba.return_value = np.array([[0.2, 0.3, 0.5]])
    return {
        "LogisticRegression": fake_model,
        "NaiveBayes": model2,
    }
