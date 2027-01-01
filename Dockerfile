# Инференс ONNX: uv sync --frozen без dev-зависимостей и без torch.
# Для обучения используйте машину с NVIDIA GPU и uv sync --extra train (см. README).
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra onnx

COPY src ./src
RUN uv sync --frozen --no-dev --extra onnx

ENV PATH="/app/.venv/bin:$PATH"
ENTRYPOINT ["gs-tts"]
CMD ["speak", "--help"]
