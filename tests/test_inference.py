"""Тесты для inference-сервиса."""

from unittest.mock import MagicMock, patch

import pytest

from src.inference import InferenceService, InvalidTextError, ModelsUnavailableError


class TestExceptions:
    """Тесты пользовательских исключений."""

    def test_invalid_text_error(self) -> None:
        """Проверяет флаг empty и сообщения InvalidTextError."""
        err_empty = InvalidTextError(empty=True)
        assert err_empty.empty is True
        assert "пустым" in str(err_empty)

        err_short = InvalidTextError()
        assert err_short.empty is False
        assert "короткий" in str(err_short)


class TestInferenceServiceModels:
    """Тесты загрузки и кэширования моделей."""

    def test_lazy_loading(self) -> None:
        """Проверяет, что модели загружаются только 1 раз - при первом обращении."""
        service = InferenceService({"m1": "/fake/path.pkl"})
        assert service._models is None
        _ = service.models
        assert service._models is not None

    def test_caches_loaded_models(self) -> None:
        """Проверяет, что загруженные модели кэшируются."""
        service = InferenceService({"m1": "/fake/path.pkl"})
        models1 = service.models
        models2 = service.models
        assert models1 is models2

    @patch("src.inference.load_model")
    def test_loads_all_models(self, mock_load: MagicMock) -> None:
        """Проверяет, что загружаются все модели из путей."""
        mock_load.return_value = MagicMock()
        paths = {"m1": "/path1.pkl", "m2": "/path2.pkl"}
        service = InferenceService(paths)
        models = service.models
        assert len(models) == 2
        assert "m1" in models
        assert "m2" in models
        assert mock_load.call_count == 2

    def test_handles_load_errors(self) -> None:
        """Проверяет, что ошибки загрузки не прерывают работу."""

        def side_effect(path: str) -> MagicMock:
            if "missing" in path:
                raise FileNotFoundError()
            if "bad" in path:
                raise RuntimeError("Bad model")
            return MagicMock()

        with patch("src.inference.load_model", side_effect=side_effect):
            service = InferenceService({"m1": "missing", "m2": "bad", "m3": "good"})
            models = service.models

            assert len(models) == 1
            assert "m3" in models


class TestInferenceServicePredictText:
    """Тесты маршрутизации и валидации в predict_text."""

    def test_empty_text_raises_invalid_empty(self) -> None:
        """Проверяет, что пустой текст или пробелы вызывают InvalidTextError."""
        service = InferenceService({})
        for text in ["", "   ", "\n\t"]:
            with pytest.raises(InvalidTextError) as exc_info:
                service.predict_text(text)
            assert exc_info.value.empty is True

    def test_short_text_raises_invalid_short(self) -> None:
        """Проверяет, что текст, не прошедший validate_text, вызывает InvalidTextError."""
        service = InferenceService({})
        with patch("src.inference.validate_text", return_value=None):
            with pytest.raises(InvalidTextError) as exc_info:
                service.predict_text("a")
            assert exc_info.value.empty is False

    def test_no_models_raises_unavailable(self) -> None:
        """Проверяет, что отсутствие загруженных моделей вызывает ModelsUnavailableError."""
        with patch("src.inference.load_model", side_effect=FileNotFoundError()):
            service = InferenceService({"m1": "missing"})
            with pytest.raises(ModelsUnavailableError):
                service.predict_text("Валидный текст для теста")

    def test_single_model_routes_predict(self, fake_model: MagicMock) -> None:
        """Проверяет, что для одной модели вызывается predict."""
        with (
            patch("src.inference.load_model", return_value=fake_model),
            patch("src.inference.predict") as mock_predict,
            patch("src.inference.ensemble_predict") as mock_ensemble,
        ):
            mock_predict.return_value = {"sentiment": "positive", "confidence": 0.9}
            service = InferenceService({"m1": "p1"})
            service.predict_text("Тест")

            mock_predict.assert_called_once()
            mock_ensemble.assert_not_called()

    def test_multiple_models_routes_ensemble_predict(
        self, fake_models: dict[str, MagicMock]
    ) -> None:
        """Проверяет, что для двух и более моделей вызывается ensemble_predict."""
        with (
            patch("src.inference.load_model", side_effect=list(fake_models.values())),
            patch("src.inference.predict") as mock_predict,
            patch("src.inference.ensemble_predict") as mock_ensemble,
        ):
            mock_ensemble.return_value = {
                "sentiment": "neutral",
                "confidence": 0.8,
                "models_results": [],
                "class_scores": {},
            }
            service = InferenceService({"m1": "p1", "m2": "p2"})
            service.predict_text("Тест")

            mock_ensemble.assert_called_once()
            mock_predict.assert_not_called()
