"""Turns validated requests into pipeline calls and encodes the resulting images."""

from __future__ import annotations

import base64
import inspect
import io
import time
from typing import Any

import torch
from PIL import Image, ImageOps

from app.registry import ModelRegistry
from app.schemas import EditRequest, GenerationRequest, ImageData, ImagesResponse, parse_size


def to_inpaint_mask(mask: Image.Image) -> Image.Image:
    """OpenAI masks mark the editable area with transparency; diffusers wants white there."""
    if "A" in mask.getbands():
        return ImageOps.invert(mask.getchannel("A"))
    return mask.convert("L")


def _supported_kwargs(pipe: Any, defaults: dict[str, Any]) -> dict[str, Any]:
    """Keep only the defaults the pipeline's __call__ accepts (e.g. strength is img2img only)."""
    try:
        params = inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):
        return dict(defaults)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(defaults)
    return {k: v for k, v in defaults.items() if k in params}


class ImageService:
    def __init__(self, registry: ModelRegistry):
        self._registry = registry

    def generate(self, req: GenerationRequest) -> ImagesResponse:
        name = self._registry.resolve_name(req.model)
        width, height = parse_size(req.size)
        pipe = self._registry.text2image(name)
        images = self._run(pipe, name, req, {"width": width, "height": height})
        return self._respond(images)

    def edit(self, req: EditRequest, image: Image.Image, mask: Image.Image | None) -> ImagesResponse:
        name = self._registry.resolve_name(req.model)
        width, height = parse_size(req.size) if req.size else image.size
        image = image.convert("RGB").resize((width, height))
        kwargs: dict[str, Any] = {"image": image, "width": width, "height": height}
        if mask is None:
            pipe = self._registry.img2img(name)
        else:
            pipe = self._registry.inpaint(name)
            kwargs["mask_image"] = to_inpaint_mask(mask).resize((width, height))
        images = self._run(pipe, name, req, kwargs)
        return self._respond(images)

    def _run(self, pipe: Any, name: str, req: GenerationRequest | EditRequest, extra: dict[str, Any]) -> list[Image.Image]:
        kwargs: dict[str, Any] = _supported_kwargs(pipe, self._registry.config(name).defaults)
        kwargs.update(extra)
        kwargs["prompt"] = req.prompt
        kwargs["num_images_per_prompt"] = req.n
        # A CPU generator is valid for every device and keeps seeds reproducible across machines.
        kwargs["generator"] = torch.Generator("cpu").manual_seed(req.seed) if req.seed is not None else None
        with self._registry.lock:
            return list(pipe(**kwargs).images)

    def _respond(self, images: list[Image.Image]) -> ImagesResponse:
        return ImagesResponse(created=int(time.time()), data=[self._encode(i) for i in images])

    @staticmethod
    def _encode(image: Image.Image) -> ImageData:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return ImageData(b64_json=base64.b64encode(buf.getvalue()).decode("ascii"))
