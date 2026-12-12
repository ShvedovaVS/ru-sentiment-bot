"""Telegram-бот для анализа тональности текста."""
import html
import logging

from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command

from src.config import BotSettings, settings
from src.inference import (
    InferenceService,
    InvalidTextError,
    ModelsUnavailableError,
)
from src.model import EnsembleResult, InferenceResult

logger = logging.getLogger(__name__)

# Словарь для красивого отображения тональности
SENTIMENT_LABELS = {
    "positive": "😊 Положительная",
    "neutral": "😐 Нейтральная",
    "negative": "😠 Отрицательная",
}

MODEL_NAMES = {
    "LogisticRegression": "📐 Логистическая регрессия",
    "NaiveBayes": "📊 Наивный Байес",
    "LSTM": "🧠 LSTM",
    "ruBERT": "🤗 ruBERT",
}


def _format_single(text: str, sentiment: str, confidence: float) -> str:
    """Форматирует ответ бота с эмодзи и пояснением (одна модель)."""
    label = SENTIMENT_LABELS.get(sentiment, sentiment)
    confidence_pct = round(confidence * 100)

    if confidence_pct >= 80:
        comment = "Бот очень уверен в этом результате!"
    elif confidence_pct >= 50:
        comment = "Бот довольно уверен."
    else:
        comment = "Бот не совсем уверен, результат может быть другим."

    # Обрезаем текст только если он слишком длинный для Telegram (4096 символов)
    display_text = text[:300]
    if len(text) > 300:
        display_text += "..."

    return (
        f"📊 <b>Анализ тональности</b>\n\n"
        f"📝 <b>Текст:</b> «{html.escape(display_text, quote=False)}»\n\n"
        f"🎯 <b>Тональность:</b> {html.escape(label, quote=False)}\n"
        f"📈 <b>Уверенность:</b> {confidence_pct}%\n\n"
        f"💬 {comment}"
    )


def _format_comparison(text: str, result: EnsembleResult) -> str:
    """Форматирует ответ с результатами всех моделей и ensemble."""
    label = SENTIMENT_LABELS.get(result["sentiment"], result["sentiment"])
    confidence_pct = round(result["confidence"] * 100)

    display_text = text[:300]
    if len(text) > 300:
        display_text += "..."

    lines = [
        "📊 <b>Анализ тональности</b>\n",
        f"📝 <b>Текст:</b> «{html.escape(display_text, quote=False)}»\n",
        "🔬 <b>Результаты моделей:</b>",
    ]

    # Результаты каждой модели
    for r in result["models_results"]:
        model_name = html.escape(MODEL_NAMES.get(r["model"], r["model"]), quote=False)
        s_label = SENTIMENT_LABELS.get(r["sentiment"], r["sentiment"])
        s_pct = round(r["confidence"] * 100)
        lines.append(f"  • {model_name}: {html.escape(s_label, quote=False)} ({s_pct}%)")
    lines.append("")

    # Итоговый результат
    lines.append(f"🏆 <b>Итог (ensemble):</b> {html.escape(label, quote=False)}")
    lines.append(f"📈 <b>Уверенность:</b> {confidence_pct}%")
    lines.append("")

    # Распределение по классам
    lines.append("📋 <b>Распределение:</b>")
    for cls, score in result["class_scores"].items():
        cls_label = SENTIMENT_LABELS.get(cls, cls)
        bar_len = int(score * 20)
        bar = "█" * bar_len + "░" * (20 - bar_len)
        lines.append(
            f"  {html.escape(cls_label, quote=False)}: {bar} {round(score * 100)}%"
        )
    lines.append("")

    # Комментарий
    if confidence_pct >= 80:
        comment = "Все модели согласны — результат надёжный!"
    elif confidence_pct >= 50:
        comment = "Модели в основном согласны."
    else:
        comment = "Модели не могут определиться — текст неоднозначный."
    lines.append(f"💬 {comment}")

    return "\n".join(lines)


async def cmd_start(
    message: types.Message, inference_service: InferenceService
) -> None:
    """Команда /start — приветствие и инструкция."""
    model_count = len(inference_service.models)
    model_list = "\n".join(
        f"  • {MODEL_NAMES.get(name, name)}" for name in inference_service.models
    )
    models_description = (
        f"🤖 <b>Мои модели ({model_count}):</b>\n{model_list}"
        if model_count
        else "⚠️ Сейчас модели недоступны."
    )
    welcome = (
        "👋 <b>Привет! Я — бот для анализа тональности текста.</b>\n\n"
        "Я помогу определить, положительное ли сообщение, нейтральное или отрицательное.\n\n"
        f"{models_description}\n\n"
        "📌 <b>Как пользоваться:</b>\n"
        "• Просто <b>напишите мне текст</b> — я проанализирую его всеми моделями.\n\n"
        "⚠️ Обратите внимание: я анализирую русскоязычные тексты.\n\n"
        "🚀 Попробуйте — отправьте любой текст!"
    )

    await message.answer(welcome, parse_mode="HTML")


async def handle_message(
    message: types.Message, inference_service: InferenceService
) -> None:
    """Обработка обычных текстовых сообщений."""
    text = message.text.strip()
    if not text:
        await message.answer("✏️ Пожалуйста, отправьте текст для анализа.")
        return

    try:
        result: InferenceResult = inference_service.predict_text(text)
        if "models_results" in result:
            response = _format_comparison(text, result)
        else:
            response = _format_single(
                text, result["sentiment"], result["confidence"]
            )
        await message.answer(response, parse_mode="HTML")
    except InvalidTextError as error:
        if error.empty:
            response = "✏️ Пожалуйста, отправьте текст для анализа."
        else:
            response = (
                "🤔 Текст слишком короткий."
                " Попробуйте отправить более развёрнутый текст."
            )
        await message.answer(response)
    except ModelsUnavailableError:
        await message.answer(
            "⚠️ Модели не загружены. Обратитесь к администратору бота."
        )
    except Exception:
        logger.exception("Ошибка при анализе сообщения")
        await message.answer(
            "❌ Произошла ошибка при анализе. Попробуйте позже."
        )


def create_dispatcher(inference_service: InferenceService) -> Dispatcher:
    """Создаёт диспетчер и регистрирует обработчики бота."""
    dispatcher = Dispatcher()
    dispatcher["inference_service"] = inference_service
    dispatcher.message.register(cmd_start, Command("start"))
    dispatcher.message.register(
        handle_message,
        lambda message: message.text and not message.text.startswith("/"),
    )
    return dispatcher


async def run_bot() -> None:
    """Создаёт Telegram-клиент и запускает polling."""
    logging.basicConfig(level=settings.log_level)
    inference_service = InferenceService(settings.model_paths)
    if not inference_service.models:
        raise RuntimeError("Не удалось загрузить ни одной модели тональности.")
    bot_settings = BotSettings()
    bot = Bot(token=bot_settings.bot_token)
    dispatcher = create_dispatcher(inference_service)
    logger.info("Запуск бота...")
    try:
        await bot.delete_webhook(drop_pending_updates=True)
        await dispatcher.start_polling(bot)
    finally:
        await bot.session.close()