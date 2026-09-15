"""HTTP surface: OpenAI Images API endpoints."""

from __future__ import annotations

import io

from fastapi import APIRouter, Request
from fastapi.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from app.errors import ApiError
from app.images import ImageService
from app.schemas import EditRequest, GenerationRequest, ImagesResponse, ModelList, ModelObject

router = APIRouter(prefix="/v1")


def _service(request: Request) -> ImageService:
    return request.app.state.images


def from_validation(e: ValidationError | Exception) -> ApiError:
    """Map the first pydantic / FastAPI validation error to an OpenAI error."""
    first = e.errors()[0]  # type: ignore[attr-defined]
    loc = [str(p) for p in first.get("loc", ()) if p != "body"]
    return ApiError(first.get("msg", "invalid request"), param=".".join(loc) or None, code="invalid_value")


@router.get("/models", response_model=ModelList)
async def list_models(request: Request):
    registry = request.app.state.registry
    return ModelList(data=[ModelObject(**registry.describe(n)) for n in registry.names()])


@router.get("/models/{name}", response_model=ModelObject)
async def get_model(request: Request, name: str):
    return ModelObject(**request.app.state.registry.describe(name))


@router.post("/images/generations", response_model=ImagesResponse)
async def generations(request: Request, body: GenerationRequest):
    # Inference is blocking and slow: run it off the event loop.
    return await run_in_threadpool(_service(request).generate, body)


async def _read_image(upload: UploadFile, param: str) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(await upload.read()))
        img.load()
        return img
    except UnidentifiedImageError:
        raise ApiError(f"{param} is not a valid image", param=param, code="invalid_image")


@router.post("/images/edits", response_model=ImagesResponse)
async def edits(request: Request):
    # Parsed by hand: OpenAI clients send the file as "image" or "image[]" depending on the SDK.
    form = await request.form()
    uploads = [f for f in form.getlist("image") + form.getlist("image[]") if isinstance(f, UploadFile)]
    if not uploads:
        raise ApiError("image is required", param="image", code="missing_image")
    fields = {k: v for k, v in form.items() if not isinstance(v, UploadFile)}
    try:
        body = EditRequest.model_validate(fields)
    except ValidationError as e:
        raise from_validation(e)
    image = await _read_image(uploads[0], "image")
    mask_upload = form.get("mask")
    mask = await _read_image(mask_upload, "mask") if isinstance(mask_upload, UploadFile) else None
    return await run_in_threadpool(_service(request).edit, body, image, mask)

