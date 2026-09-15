"""OpenAI-compatible image generation / edit API backed by diffusers.

Run with: uv run uvicorn main:app
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import AppConfig, load_config
from app.errors import ApiError
from app.images import ImageService
from app.registry import ModelRegistry
from app.routes import from_validation, router

logging.basicConfig(level=logging.INFO)


def create_app(config: AppConfig | None = None, registry: ModelRegistry | None = None) -> FastAPI:
    config = config or load_config()
    registry = registry or ModelRegistry(config)
    app = FastAPI(title="Images API", version="0.1.0")
    app.state.config = config
    app.state.registry = registry
    app.state.images = ImageService(registry)
    app.include_router(router)

    @app.exception_handler(ApiError)
    async def api_error(_: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status, content=exc.to_body())

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError):
        err = from_validation(exc)
        return JSONResponse(status_code=err.status, content=err.to_body())

    return app


app = create_app()
