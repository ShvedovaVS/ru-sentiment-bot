init:
	uv sync
	uv run pre-commit install

sync:
	uv sync --all-groups

lint:
	uv run ruff check src tests training

format:
	uv run ruff check --select I --fix .
	uv run ruff format .

typecheck:
	uv run mypy src/

test:
	uv run --group test -m pytest

bot:
	uv run python -m src.main