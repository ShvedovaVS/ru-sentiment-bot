init:
	uv sync
	uv run pre-commit install

sync:
	uv sync --all-groups

lint:
	uv run ruff check --fix .

format:
	uv run ruff format .

typecheck:
	uv run mypy src/

train:
	uv run --group training python -m training.train

test:
	uv run --group test -m pytest

bot:
	uv run python -m src.main

image:
   docker build -t sentiment-bot .

up:
   docker run --rm --env-file .env sentiment-bot

api:
    uv run --with uvicorn uvicorn src.api:app --reload