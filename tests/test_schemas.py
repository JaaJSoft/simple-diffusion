import pytest
from pydantic import ValidationError

from app.errors import ApiError
from app.schemas import GenerationRequest, ImageData, ImagesResponse, parse_size


def test_parse_size_ok():
    assert parse_size("512x768") == (512, 768)


@pytest.mark.parametrize("bad", ["", "512", "0x512", "abcxdef", "513x512", "512x-8"])
def test_parse_size_rejects(bad):
    with pytest.raises(ApiError) as e:
        parse_size(bad)
    assert e.value.param == "size"


def test_generation_request_defaults_and_ignores_unknown():
    r = GenerationRequest.model_validate({"prompt": "cat", "quality": "hd", "style": "vivid"})
    assert r.n == 1 and r.size == "1024x1024" and r.response_format == "b64_json" and r.model is None


def test_response_shape():
    resp = ImagesResponse(created=1, data=[ImageData(b64_json="abc")])
    assert resp.model_dump(exclude_none=True) == {"created": 1, "data": [{"b64_json": "abc"}]}


def test_url_format_rejected():
    with pytest.raises(ValidationError):
        GenerationRequest(prompt="x", response_format="url")


@pytest.mark.parametrize("size", [None, "auto"])
def test_parse_size_auto_is_none(size):
    assert parse_size(size) is None


def test_transparent_background_rejects_jpeg():
    with pytest.raises(ValidationError):
        GenerationRequest(prompt="x", background="transparent", output_format="jpeg")
    GenerationRequest(prompt="x", background="transparent", output_format="webp")


def test_output_compression_bounds():
    with pytest.raises(ValidationError):
        GenerationRequest(prompt="x", output_compression=101)
