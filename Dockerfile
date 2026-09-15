# Stage 1: dependency builder
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim AS builder

# Which torch build goes into the image: cpu | cu130 | rocm (see pyproject.toml extras).
ARG TORCH_EXTRA=cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Dependencies only (--no-install-project): this layer survives code edits.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project --extra "${TORCH_EXTRA}"

# Stage 2: runtime
FROM python:3.14-slim

ARG TORCH_EXTRA=cpu
ARG VERSION=dev
ARG REVISION=""
ARG CREATED=""
LABEL org.opencontainers.image.title="simple-diffusion" \
      org.opencontainers.image.description="OpenAI-compatible image generation and edit API over diffusers" \
      org.opencontainers.image.source="https://github.com/JaaJSoft/simple-diffusion" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}" \
      org.opencontainers.image.created="${CREATED}" \
      org.opencontainers.image.base.name="docker.io/library/python:3.14-slim" \
      dev.simple-diffusion.torch-extra="${TORCH_EXTRA}"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/app/.venv/bin:$PATH \
    # Model weights are cached here; mount a volume to keep them across restarts.
    HF_HOME=/data/hf \
    IMAGES_API_CONFIG=/app/config.yaml

# The runtime never installs packages, so drop pip: its vendored copies of
# setuptools/requests otherwise trip image scanners on CVEs nothing executes.
RUN python -m pip uninstall -y pip

RUN useradd -m appuser && mkdir -p /data/hf && chown -R appuser:appuser /data

WORKDIR /app

COPY --from=builder --chown=appuser:appuser /app/.venv /app/.venv
COPY --chown=appuser:appuser . .

# The image runs standalone with the example config (sd-turbo on auto device);
# mount your own config.yaml over /app/config.yaml for real deployments.
RUN cp config.example.yaml config.yaml && chown appuser:appuser config.yaml /app

USER appuser

EXPOSE 8000
VOLUME ["/data/hf"]

# One uvicorn worker on purpose: models live in process memory and generations are
# serialised by a lock; more workers would load the weights several times.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
