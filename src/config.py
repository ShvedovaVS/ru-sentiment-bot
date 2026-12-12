"""Настройки приложения, загружаемые из переменных окружения."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Путь к .env файлу в корне проекта (относительно этого файла в src/)
_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    """Настройки моделей и логирования, не требующие Telegram-токена."""

    model_path: str = "models/logreg.pkl"
    model_path_nb: str = "models/naivebayes.pkl"
    model_path_lstm: str = "models/lstm.keras"
    model_path_rubert: str = "models/rubert"
    log_level: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=str(_ENV_PATH) if _ENV_PATH.exists() else None,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    @property
    def model_paths(self) -> dict[str, str]:
        """Пути к моделям."""
        return {
            "LogisticRegression": self.model_path,
            "NaiveBayes": self.model_path_nb,
            "LSTM": self.model_path_lstm,
            "ruBERT": self.model_path_rubert,
        }


class BotSettings(BaseSettings):
    """Настройки, необходимые только для запуска Telegram-бота."""

    bot_token: str

    model_config = SettingsConfigDict(
        env_file=str(_ENV_PATH) if _ENV_PATH.exists() else None,
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()
