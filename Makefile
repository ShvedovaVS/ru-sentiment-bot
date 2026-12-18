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

api:
	uv run uvicorn src.api:app

api-dev:
	uv run uvicorn src.api:app --reload

bot:
	uv run python -m src.main

image:
	docker build -t sentiment-bot .

up:
	docker run -d --name sentiment-bot --env-file .env sentiment-bot

ps:
	docker ps

log:
	docker logs -f sentiment-bot

stop:
	docker stop sentiment-bot

rm:
	docker rm sentiment-bot

images:
	docker image ls
