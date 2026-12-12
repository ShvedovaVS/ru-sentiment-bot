"""FastAPI: эндпоинты /health и /predict."""

import logging

from fastapi import FastAPI, HTTPException

from src.config import settings
from src.inference import InferenceService, InvalidTextError, ModelsUnavailableError
from src.schemas import PredictionResponse, ReviewRequest

logger = logging.getLogger(__name__)

app = FastAPI(title="Sentiment API")
inference_service = InferenceService(settings.model_paths)


@app.get("/health")
def health() -> dict[str, str]:
    """Проверяет доступность API."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict_sentiment(request: ReviewRequest) -> PredictionResponse:
    """
    Анализ тональности текста.

    Возвращает sentiment и confidence.
    """
    text = request.text.strip()

    try:
        result = inference_service.predict_text(text)
    except InvalidTextError as error:
        raise HTTPException(
            status_code=400,
            detail=(
                "Текст не может быть пустым"
                if error.empty
                else "Текст слишком короткий или не содержит осмысленных слов для анализа"
            ),
        ) from None
    except ModelsUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="Модели не загружены. Обратитесь к администратору.",
        ) from None
    except Exception:
        logger.exception("Ошибка при анализе")
        raise HTTPException(
            status_code=500,
            detail="Произошла ошибка при анализе текста",
        ) from None

    return PredictionResponse(
        text=text,
        sentiment=result["sentiment"],
        confidence=result["confidence"],
    )


@app.get("/")
def home() -> dict[str, str]:
    """Главная страница API."""
    return {"message": "Sentiment API"}
