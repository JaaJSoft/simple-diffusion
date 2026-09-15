"""Request / response models mirroring the OpenAI Images API."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.errors import ApiError

_SIZE_RE = re.compile(r"^(\d+)x(\d+)$")


def parse_size(size: str) -> tuple[int, int]:
    m = _SIZE_RE.match(size or "")
    if not m:
        raise ApiError("size must look like '1024x1024'", param="size", code="invalid_size")
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0 or w % 8 or h % 8:
        raise ApiError("width and height must be positive multiples of 8", param="size", code="invalid_size")
    return w, h


class _BaseRequest(BaseModel):
    # OpenAI clients send fields we do not support (quality, style, user...): ignore them.
    model_config = ConfigDict(extra="ignore")
    prompt: str = Field(min_length=1)
    model: str | None = None
    n: int = Field(1, ge=1, le=10)
    response_format: Literal["b64_json"] = "b64_json"
    seed: int | None = None  # extension, not in the OpenAI spec


class GenerationRequest(_BaseRequest):
    size: str = "1024x1024"


class EditRequest(_BaseRequest):
    size: str | None = None  # None keeps the input image size


class ImageData(BaseModel):
    b64_json: str


class ImagesResponse(BaseModel):
    created: int
    data: list[ImageData]


class ModelObject(BaseModel):
    # OpenAI fields
    id: str
    object: Literal["model"] = "model"
    created: int
    owned_by: str = "local"
    # Extensions (ignored by OpenAI clients)
    repo: str
    device: str
    dtype: str
    loaded: bool


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelObject]
