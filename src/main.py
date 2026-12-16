"""Точка входа в приложение. Запускает Telegram-бота."""

import asyncio

from src.bot import run_bot


def main() -> None:
    """Инициализирует и запускает асинхронный цикл событий бота."""
    asyncio.run(run_bot())


if __name__ == "__main__":
    main()
