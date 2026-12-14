"""Тесты для Telegram-бота анализа тональности."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram import types

from src.bot import (
    _format_comparison,
    _format_single,
    cmd_start,
    create_dispatcher,
    handle_message,
)
from src.inference import InferenceService, InvalidTextError, ModelsUnavailableError
from src.model import EnsembleResult


@pytest.fixture
def mock_message() -> MagicMock:
    """Мок сообщения Telegram."""
    message = MagicMock(spec=types.Message)
    message.answer = AsyncMock()
    message.text = "Тестовое сообщение"
    return message


@pytest.fixture
def mock_inference_service() -> MagicMock:
    """Мок сервиса inference с одной моделью."""
    service = MagicMock(spec=InferenceService)
    service.models = {"LogisticRegression": MagicMock()}
    return service


@pytest.fixture
def mock_inference_service_ensemble() -> MagicMock:
    """Мок сервиса inference с несколькими моделями."""
    service = MagicMock()
    service.models = {"LogisticRegression": "m1", "NaiveBayes": "m2"}
    return service


class TestFormatSingle:
    """Unit-тесты для функции _format_single."""

    @pytest.mark.parametrize(
        "sentiment, confidence, expected_label, expected_comment",
        [
            ("positive", 0.80, "😊 Положительная", "очень уверен"),
            ("neutral", 0.79, "😐 Нейтральная", "довольно уверен"),
            ("neutral", 0.50, "😐 Нейтральная", "довольно уверен"),
            ("negative", 0.49, "😠 Отрицательная", "не совсем уверен"),
        ],
        ids=[
            "high_confidence_lower_border",
            "medium_confidence_upper_border",
            "medium_confidence_lower_border",
            "low_confidence_upper_border",
        ],
    )
    def test_confidence_levels(
        self,
        sentiment: str,
        confidence: float,
        expected_label: str,
        expected_comment: str,
    ) -> None:
        """Проверяет, что для трёх уровней уверенности выбирается правильный комментарий."""
        result = _format_single("Тестовый текст", sentiment, confidence)
        assert expected_label in result
        assert expected_comment in result
        assert f"{round(confidence * 100)}%" in result

    def test_long_text_is_truncated(self) -> None:
        """Проверяет, что длинный текст обрезается."""
        long_text = "Слово " * 1000
        result = _format_single(long_text, "positive", 0.9)
        assert "..." in result
        assert long_text not in result

    def test_html_escaping(self) -> None:
        """Проверяет, что символы преобразуются в последовательности HTML."""
        result = _format_single("<b>hello</b>", "neutral", 0.7)
        assert "&lt;b&gt;hello&lt;/b&gt;" in result


class TestFormatComparison:
    """Unit-тесты для функции _format_comparison."""

    @pytest.fixture
    def ensemble_result(self) -> EnsembleResult:
        """Типовой результат ансамбля с двумя согласными моделями."""
        return {
            "text": "Тестовое сообщение",
            "sentiment": "positive",
            "confidence": 0.85,
            "models_results": [
                {
                    "text": "Тестовое сообщение",
                    "model": "LogisticRegression",
                    "sentiment": "positive",
                    "confidence": 0.9,
                    "proba": {"positive": 0.9, "neutral": 0.05, "negative": 0.05},
                },
                {
                    "text": "Тестовое сообщение",
                    "model": "NaiveBayes",
                    "sentiment": "positive",
                    "confidence": 0.8,
                    "proba": {"positive": 0.8, "neutral": 0.1, "negative": 0.1},
                },
            ],
            "class_scores": {"positive": 0.85, "neutral": 0.10, "negative": 0.05},
        }

    def test_contains_all_models(self, ensemble_result: EnsembleResult) -> None:
        """Проверяет, что в ответе упомянуты все модели из ансамбля."""
        result = _format_comparison("Текст", ensemble_result)
        assert "Логистическая регрессия" in result
        assert "Наивный Байес" in result

    def test_contains_ensemble_summary(self, ensemble_result: EnsembleResult) -> None:
        """Проверяет, что присутствует блок с общей тональностью."""
        result = _format_comparison("Текст", ensemble_result)
        assert "Итог (ensemble)" in result
        assert "😊 Положительная" in result

    def test_contains_distribution_bars(self, ensemble_result: EnsembleResult) -> None:
        """Проверяет, что распределение по классам визуализировано прогресс-барами."""
        result = _format_comparison("Текст", ensemble_result)
        assert "Распределение" in result
        assert "█" in result

    @pytest.mark.parametrize(
        "confidence, expected_comment",
        [
            (0.85, "надёжный"),
            (0.60, "в основном согласны"),
            (0.30, "не могут определиться"),
        ],
    )
    def test_confidence_comments(
        self, confidence: float, expected_comment: str
    ) -> None:
        """Проверяет комментарий о согласованности моделей для разных уровней уверенности."""
        result_data = {
            "text": "Тестовое сообщение",
            "sentiment": "positive",
            "confidence": confidence,
            "models_results": [],
            "class_scores": {},
        }
        response = _format_comparison("Текст", result_data)
        assert expected_comment in response


class TestCmdStart:
    """Тесты обработчика команды /start."""

    @pytest.mark.asyncio
    async def test_welcome_message_sent(
        self, mock_message: MagicMock, mock_inference_service: MagicMock
    ) -> None:
        """Проверяет, что бот отвечает на /start приветствием с инструкцией."""
        await cmd_start(mock_message, mock_inference_service)
        mock_message.answer.assert_awaited_once()
        text = mock_message.answer.call_args[0][0]
        assert "Привет" in text

    @pytest.mark.asyncio
    async def test_shows_available_models(
        self, mock_message: MagicMock, mock_inference_service_ensemble: MagicMock
    ) -> None:
        """Проверяет, что в приветствии перечислены все загруженные модели."""
        await cmd_start(mock_message, mock_inference_service_ensemble)
        text = mock_message.answer.call_args[0][0]
        assert "Логистическая регрессия" in text
        assert "Наивный Байес" in text

    @pytest.mark.asyncio
    async def test_warns_when_no_models(self, mock_message: MagicMock) -> None:
        """Проверяет предупреждение, когда в сервисе нет ни одной модели."""
        service = MagicMock()
        service.models = {}
        await cmd_start(mock_message, service)
        text = mock_message.answer.call_args[0][0]
        assert "недоступны" in text


def _make_invalid_error(is_empty: bool) -> InvalidTextError:
    """Создает InvalidTextError с нужным флагом empty."""
    err = InvalidTextError()
    err.empty = is_empty
    return err


class TestHandleMessage:
    """Тесты обработчика обычных текстовых сообщений."""

    @pytest.mark.asyncio
    async def test_single_model_result(
        self, mock_message: MagicMock, mock_inference_service: MagicMock
    ) -> None:
        """Проверяет, что при одной модели используется формат _format_single."""
        mock_inference_service.predict_text.return_value = {
            "sentiment": "positive",
            "confidence": 0.9,
        }
        await handle_message(mock_message, mock_inference_service)
        text = mock_message.answer.call_args[0][0]
        assert "Положительная" in text
        assert "Результаты моделей" not in text  # Проверка отсутствия ensemble-блока
        assert "Итог (ensemble)" not in text

    @pytest.mark.asyncio
    async def test_ensemble_result(
        self, mock_message: MagicMock, mock_inference_service_ensemble: MagicMock
    ) -> None:
        """Проверяет, что при нескольких моделях используется формат _format_comparison."""
        mock_inference_service_ensemble.predict_text.return_value = {
            "sentiment": "neutral",
            "confidence": 0.6,
            "models_results": [
                {
                    "model": "LogisticRegression",
                    "sentiment": "neutral",
                    "confidence": 0.6,
                },
                {"model": "NaiveBayes", "sentiment": "neutral", "confidence": 0.6},
            ],
            "class_scores": {"positive": 0.2, "neutral": 0.6, "negative": 0.2},
        }
        await handle_message(mock_message, mock_inference_service_ensemble)
        text = mock_message.answer.call_args[0][0]
        assert "Результаты моделей" in text
        assert "Итог (ensemble)" in text

    @pytest.mark.asyncio
    async def test_empty_text(
        self, mock_message: MagicMock, mock_inference_service: MagicMock
    ) -> None:
        """Проверяет, что бот не вызывает инференс для пустого ввода и просит текст."""
        mock_message.text = "   "
        await handle_message(mock_message, mock_inference_service)
        text = mock_message.answer.call_args[0][0]
        assert "отправьте текст" in text.lower()
        mock_inference_service.predict_text.assert_not_called()

    @pytest.mark.parametrize(
        "exception, expected_substring",
        [
            (_make_invalid_error(True), "отправьте текст"),
            (_make_invalid_error(False), "слишком короткое"),
            (ModelsUnavailableError(), "Модели не загружены"),
            (RuntimeError("unexpected boom"), "Произошла ошибка"),
        ],
        ids=["empty_text", "short_text", "no_models", "unexpected_error"],
    )
    @pytest.mark.asyncio
    async def test_error_handling(
        self,
        mock_message: MagicMock,
        mock_inference_service: MagicMock,
        exception: Exception,
        expected_substring: str,
    ) -> None:
        """Проверяет обработку ошибок разных типов."""
        mock_inference_service.predict_text.side_effect = exception
        await handle_message(mock_message, mock_inference_service)
        text = mock_message.answer.call_args[0][0]
        assert expected_substring in text
        mock_inference_service.predict_text.assert_called_once_with(
            mock_message.text.strip()
        )


class TestCreateDispatcher:
    """Тесты для функции create_dispatcher."""

    def test_registers_handlers(self, mock_inference_service: MagicMock) -> None:
        """Проверяет, что зарегистрировано как минимум два обработчика сообщений."""
        dp = create_dispatcher(mock_inference_service)
        assert len(dp.message.handlers) >= 2

    def test_inference_service_stored(self, mock_inference_service: MagicMock) -> None:
        """Проверяет, что сохраненная в диспетчере ссылка на InferenceService корректна."""
        dp = create_dispatcher(mock_inference_service)
        assert dp["inference_service"] is mock_inference_service
