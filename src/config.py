"""Настройки приложения, загружаемые из переменных окружения."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# Корень проекта — на 2 уровня выше src/config.py
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Путь к .env файлу в корне проекта (относительно этого файла в src/)
_ENV_PATH = _PROJECT_ROOT / ".env"


class Settings(BaseSettings):
    """Настройки моделей и логирования, не требующие Telegram-токена."""

    model_path: str = str(_PROJECT_ROOT / "models" / "logreg.pkl")
    model_path_nb: str = str(_PROJECT_ROOT / "models" / "naivebayes.pkl")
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
