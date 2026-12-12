"""Request / response models mirroring the OpenAI Images API."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.errors import ApiError

_SIZE_RE = re.compile(r"^(\d+)x(\d+)$")

# OpenAI accepts up to 16 input images on /v1/images/edits.
MAX_INPUT_IMAGES = 16
# Per input image: 4096x4096. Models resize references to about 1-4 megapixels anyway.
MAX_INPUT_PIXELS = 4096 * 4096


def parse_size(size: str | None) -> tuple[int, int] | None:
    """'WxH' -> (w, h); None or 'auto' -> None, leaving the size to the pipeline or the input image."""
    if size is None or size == "auto":
        return None
    m = _SIZE_RE.match(size)
    if not m:
        raise ApiError("size must look like '1024x1024' or be 'auto'", param="size", code="invalid_size")
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0 or w % 8 or h % 8:
        raise ApiError("width and height must be positive multiples of 8", param="size", code="invalid_size")
    return w, h


class _CommonRequest(BaseModel):
    # OpenAI clients send fields we do not support (quality, style, user, moderation...): ignore them.
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    n: int = Field(1, ge=1, le=10)
    response_format: Literal["b64_json"] = "b64_json"
    output_format: Literal["png", "jpeg", "webp"] = "png"
    # Quality for jpeg / webp, 0-100 like OpenAI; png is lossless and ignores it.
    output_compression: int = Field(100, ge=0, le=100)
    seed: int | None = None  # extension, not in the OpenAI spec


class _PromptRequest(_CommonRequest):
    prompt: str = Field(min_length=1)
    # transparent needs a model with transparent_prompt; opaque flattens any alpha onto white.
    background: Literal["auto", "transparent", "opaque"] = "auto"

    @model_validator(mode="after")
    def _transparency_needs_alpha_format(self):
        if self.background == "transparent" and self.output_format == "jpeg":
            raise ValueError("background 'transparent' needs output_format png or webp")
        return self


class GenerationRequest(_PromptRequest):
    size: str = "1024x1024"


class EditRequest(_PromptRequest):
    size: str | None = None  # None / auto keeps the input image size (or the model's choice)


class VariationRequest(_CommonRequest):
    size: str | None = None


class ImageData(BaseModel):
    b64_json: str


class ImagesResponse(BaseModel):
    created: int
    data: list[ImageData]
    # gpt-image response fields, describing what was actually produced.
    background: Literal["transparent", "opaque"] | None = None
    output_format: Literal["png", "jpeg", "webp"] | None = None
    size: str | None = None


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
