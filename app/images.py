"""Turns validated requests into pipeline calls and encodes the resulting images."""

from __future__ import annotations

import base64
import gc
import inspect
import io
import time
from typing import Any

import torch
from PIL import Image, ImageFilter, ImageOps

from app.config import ModelConfig
from app.errors import ApiError
from app.registry import ModelRegistry
from app.schemas import EditRequest, GenerationRequest, ImageData, ImagesResponse, VariationRequest, parse_size

_PIL_FORMATS = {"png": "PNG", "jpeg": "JPEG", "webp": "WEBP"}
_RED = (255, 0, 0)


def to_inpaint_mask(mask: Image.Image) -> Image.Image:
    """OpenAI masks mark the editable area with transparency; diffusers wants white there."""
    if "A" in mask.getbands():
        return ImageOps.invert(mask.getchannel("A"))
    return mask.convert("L")


def _params(pipe: Any) -> dict[str, inspect.Parameter] | None:
    try:
        return dict(inspect.signature(pipe.__call__).parameters)
    except TypeError, ValueError:
        return None


def edits_natively(pipe: Any) -> bool:
    """True for unified pipelines whose text2image call takes reference images (Qwen-Image 2.x, FLUX Kontext).

    Only an explicit `image` parameter counts: most diffusers pipelines also take **kwargs.
    """
    params = _params(pipe)
    return params is not None and "image" in params


def _supported_kwargs(pipe: Any, defaults: dict[str, Any]) -> dict[str, Any]:
    """Keep only the defaults the pipeline's __call__ accepts (e.g. strength is img2img only)."""
    params = _params(pipe)
    if params is None or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(defaults)
    return {k: v for k, v in defaults.items() if k in params}


def _flatten(image: Image.Image) -> Image.Image:
    """Composite onto white, the background a viewer would show for a transparent image."""
    if "A" not in image.getbands():
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    out = Image.new("RGB", rgba.size, (255, 255, 255))
    out.paste(rgba, mask=rgba.getchannel("A"))
    return out


def highlight_mask(image: Image.Image, mask: Image.Image) -> Image.Image:
    """The image with its editable area tinted and outlined in red: how unified pipelines receive a mask.

    A plain black and white mask does not work there: those models read it as an alpha matte and return
    a half-transparent, degraded image.
    """
    base = image.convert("RGB")
    editable = to_inpaint_mask(mask).resize(base.size)
    out = Image.composite(Image.blend(base, Image.new("RGB", base.size, _RED), 0.45), base, editable)
    outline = editable.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(5))
    out.paste(_RED, mask=outline)
    return out


def _is_transparent(image: Image.Image) -> bool:
    # VAEs that decode an alpha channel leave a few pixels slightly below 255 on opaque images: only
    # clearly see-through pixels count.
    return "A" in image.getbands() and image.getchannel("A").getextrema()[0] < 128


class ImageService:
    def __init__(self, registry: ModelRegistry):
        self._registry = registry

    def generate(self, req: GenerationRequest) -> ImagesResponse:
        name = self._registry.resolve_name(req.model)
        with self._registry.lock:
            pipe = self._registry.text2image(name)
            images = self._run(pipe, "text2image", name, req, req.prompt, self._size_kwargs(req.size))
        return self._respond(images, req)

    def edit(self, req: EditRequest, images: list[Image.Image], mask: Image.Image | None) -> ImagesResponse:
        # The lock covers loading and running: another request may not unload this model in between.
        with self._registry.lock:
            return self._edit(req, images, mask)

    def _edit(self, req: EditRequest, images: list[Image.Image], mask: Image.Image | None) -> ImagesResponse:
        name = self._registry.resolve_name(req.model)
        pipe = self._registry.text2image(name)
        if edits_natively(pipe):
            return self._edit_with_references(pipe, name, req, req.prompt, images, mask)
        if len(images) > 1:
            raise ApiError(f"The model '{name}' edits a single image", param="image", code="too_many_images")
        size = parse_size(req.size) or images[0].size
        image = images[0].convert("RGB").resize(size)
        kwargs: dict[str, Any] = {"image": image, "width": size[0], "height": size[1]}
        kind = "img2img" if mask is None else "inpaint"
        if mask is not None:
            kwargs["mask_image"] = to_inpaint_mask(mask).resize(size)
        pipe = self._registry.pipeline(name, kind)
        return self._respond(self._run(pipe, kind, name, req, req.prompt, kwargs), req)

    def variation(self, req: VariationRequest, image: Image.Image) -> ImagesResponse:
        name = self._registry.resolve_name(req.model)
        edit = EditRequest(prompt=self._registry.config(name).variation_prompt, **req.model_dump())
        return self.edit(edit, [image], None)

    def _edit_with_references(
        self, pipe: Any, name: str, req: EditRequest, prompt: str, images: list[Image.Image], mask: Image.Image | None
    ) -> ImagesResponse:
        # Alpha is kept: these models read it (transparent layers, subject extraction).
        references = list(images)
        if mask is not None:
            # OpenAI masks apply to the first image.
            references.append(highlight_mask(images[0], mask))
            prompt = self._registry.config(name).mask_prompt.format(prompt=prompt, mask=len(references))
        kwargs: dict[str, Any] = {"image": references, **self._size_kwargs(req.size)}
        return self._respond(self._run(pipe, "text2image", name, req, prompt, kwargs), req)

    @staticmethod
    def _size_kwargs(size: str | None) -> dict[str, int]:
        parsed = parse_size(size)
        return {} if parsed is None else {"width": parsed[0], "height": parsed[1]}

    def _run(
        self,
        pipe: Any,
        kind: str,
        name: str,
        req: GenerationRequest | EditRequest,
        prompt: str,
        extra: dict[str, Any],
    ) -> list[Image.Image]:
        cfg = self._registry.config(name)
        kwargs: dict[str, Any] = _supported_kwargs(pipe, cfg.defaults)
        kwargs.update(extra)
        kwargs["prompt"] = self._background_prompt(cfg, name, req, prompt)
        kwargs["num_images_per_prompt"] = req.n
        attempts = [kwargs]
        # Pipelines with a prefix KV cache (Qwen-Image 2.x) keep the keys and values of every reference image
        # for all blocks: several GiB once a few references are sent. Without it they recompute those tokens
        # each step, slower but much lighter, so it is the fallback when the fast path runs out of memory.
        if cfg.kv_cache_fallback and kwargs.get("use_kv_cache", True) and "use_kv_cache" in (_params(pipe) or {}):
            attempts.append({**kwargs, "use_kv_cache": False})
        for i, attempt in enumerate(attempts):
            if i:
                pipe = self._registry.pipeline(name, kind)
            images = self._call(pipe, attempt, req.seed)
            if images is not None:
                return images
            # A pipeline interrupted by an OOM can keep GPU memory that no collection frees: weights that
            # offload hooks streamed in from RAM stay on the GPU when the forward pass that would send them
            # back never ends. Unload it, so the retry and every later request start from a fresh load.
            self._registry.unload(name)
        raise ApiError(
            f"The model '{name}' ran out of GPU memory: send fewer reference images or ask for a smaller size",
            code="insufficient_gpu_memory",
        )

    @staticmethod
    def _call(pipe: Any, kwargs: dict[str, Any], seed: int | None) -> list[Image.Image] | None:
        """Run the pipeline; None when it ran out of GPU memory, with that memory released."""
        # A CPU generator is valid for every device and keeps seeds reproducible across machines. A fresh one
        # per attempt, so a retry starts from the same noise.
        generator = torch.Generator("cpu").manual_seed(seed) if seed is not None else None
        try:
            # Called outside the pipeline, torch would record every activation (and every weight streamed
            # in from RAM) for a backward pass that never comes.
            with torch.inference_mode():
                return list(pipe(**kwargs, generator=generator).images)
        except torch.OutOfMemoryError:
            pass
        # Out of the except block on purpose: the OOM's traceback holds the frames of the failed call and,
        # through them, every activation it allocated. Releasing (or raising) inside the block would keep
        # that memory alive, so the retry and every later request would run out of memory too.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None

    @staticmethod
    def _background_prompt(cfg: ModelConfig, name: str, req: GenerationRequest | EditRequest, prompt: str) -> str:
        if req.background != "transparent":
            return prompt
        if cfg.transparent_prompt is None:
            raise ApiError(
                f"The model '{name}' cannot produce transparent backgrounds",
                param="background",
                code="unsupported_background",
            )
        return cfg.transparent_prompt.format(prompt=prompt)

    def _respond(self, images: list[Image.Image], req: GenerationRequest | EditRequest) -> ImagesResponse:
        finished = [self._finish(i, req) for i in images]
        return ImagesResponse(
            created=int(time.time()),
            data=[self._encode(i, req) for i in finished],
            background="transparent" if any(_is_transparent(i) for i in finished) else "opaque",
            output_format=req.output_format,
            size="{}x{}".format(*finished[0].size),
        )

    @staticmethod
    def _finish(image: Image.Image, req: GenerationRequest | EditRequest) -> Image.Image:
        # An alpha channel that is fully opaque only makes the file bigger.
        if req.background == "opaque" or req.output_format == "jpeg" or not _is_transparent(image):
            return _flatten(image)
        return image.convert("RGBA")

    @staticmethod
    def _encode(image: Image.Image, req: GenerationRequest | EditRequest) -> ImageData:
        buf = io.BytesIO()
        fmt = _PIL_FORMATS[req.output_format]
        if fmt == "PNG":
            image.save(buf, format=fmt)
        else:
            image.save(buf, format=fmt, quality=req.output_compression)
        return ImageData(b64_json=base64.b64encode(buf.getvalue()).decode("ascii"))
