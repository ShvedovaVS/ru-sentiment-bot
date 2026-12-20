FROM python:3.11-slim
WORKDIR /app

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set environment variables for uv
ENV UV_CACHE_DIR=/root/.cache/uv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Copy dependency files first for better caching
COPY pyproject.toml uv.lock ./

# Neural inference dependencies are optional (they make the image bigger)
ARG INSTALL_NEURAL_MODELS=false

# Install dependencies with caching
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$INSTALL_NEURAL_MODELS" = "true" ]; then \
        uv sync --frozen --no-dev --group neural; \
    else \
        uv sync --frozen --no-dev; \
    fi

# Copy the rest of the application
COPY src ./src
COPY models ./models

CMD ["uv", "run", "python", "-m", "src.main"]