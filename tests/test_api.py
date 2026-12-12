import base64
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.registry import ModelRegistry
from app.factory import create_app
from tests.conftest import fake_deriver


@pytest.fixture
def client(config, loader):
    reg = ModelRegistry(config, loader=loader, deriver=fake_deriver)
    return TestClient(create_app(config, reg)), reg


def _png(size=(32, 32), mode="RGB"):
    buf = io.BytesIO()
    Image.new(mode, size, (0, 0, 255, 255) if mode == "RGBA" else "blue").save(buf, format="PNG")
    return buf.getvalue()


def test_list_models(client):
    c, _ = client
    r = c.get("/v1/models")
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == ["fake", "other", "unified"]
    m = body["data"][0]
    assert m["object"] == "model" and m["owned_by"] == "local" and isinstance(m["created"], int)
    assert m["repo"] == "fake/repo" and m["device"] == "cpu" and m["loaded"] is False


def test_get_model_reports_loaded(client):
    c, reg = client
    reg.text2image("fake")
    r = c.get("/v1/models/fake")
    assert r.status_code == 200
    assert r.json()["id"] == "fake" and r.json()["loaded"] is True


def test_get_unknown_model_404(client):
    c, _ = client
    r = c.get("/v1/models/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


def test_generations_b64(client):
    c, _ = client
    r = c.post("/v1/images/generations", json={"prompt": "cat", "size": "64x64"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "created" in body and len(body["data"]) == 1
    assert set(body["data"][0]) == {"b64_json"}
    Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"])))


def test_generations_url_format_400(client):
    c, _ = client
    r = c.post("/v1/images/generations", json={"prompt": "cat", "response_format": "url"})
    assert r.status_code == 400 and r.json()["error"]["param"] == "response_format"


def test_generations_unknown_model_404(client):
    c, _ = client
    r = c.post("/v1/images/generations", json={"prompt": "cat", "model": "nope"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "model_not_found"


def test_generations_validation_400(client):
    c, _ = client
    r = c.post("/v1/images/generations", json={"n": 1})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error" and err["param"] == "prompt"


def test_generations_bad_size_400(client):
    c, _ = client
    r = c.post("/v1/images/generations", json={"prompt": "x", "size": "big"})
    assert r.status_code == 400 and r.json()["error"]["param"] == "size"


def test_edits_img2img(client):
    c, reg = client
    r = c.post("/v1/images/edits", data={"prompt": "red"}, files={"image": ("a.png", _png(), "image/png")})
    assert r.status_code == 200, r.text
    assert reg.img2img("fake").calls[0]["image"].size == (32, 32)


def test_edits_with_mask_and_array_field(client):
    c, reg = client
    files = [("image[]", ("a.png", _png(), "image/png")), ("mask", ("m.png", _png(mode="RGBA"), "image/png"))]
    r = c.post("/v1/images/edits", data={"prompt": "x", "size": "16x16", "n": "2"}, files=files)
    assert r.status_code == 200, r.text
    assert len(r.json()["data"]) == 2
    assert reg.inpaint("fake").calls[0]["mask_image"].size == (16, 16)


def test_edits_missing_image_400(client):
    c, _ = client
    r = c.post("/v1/images/edits", data={"prompt": "x"})
    assert r.status_code == 400 and r.json()["error"]["param"] == "image"


def test_edits_missing_prompt_400(client):
    c, _ = client
    r = c.post("/v1/images/edits", files={"image": ("a.png", _png(), "image/png")})
    assert r.status_code == 400 and r.json()["error"]["param"] == "prompt"


def test_edits_invalid_image_400(client):
    c, _ = client
    r = c.post("/v1/images/edits", data={"prompt": "x"}, files={"image": ("a.txt", b"not an image", "text/plain")})
    assert r.status_code == 400 and r.json()["error"]["param"] == "image"


def test_create_app_with_explicit_config_needs_no_config_file(tmp_path, monkeypatch, config, loader):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("IMAGES_API_CONFIG", raising=False)
    assert not (tmp_path / "config.yaml").exists()
    reg = ModelRegistry(config, loader=loader, deriver=fake_deriver)
    app = create_app(config, reg)
    assert TestClient(app).get("/v1/models").status_code == 200


def test_generations_reports_format_size_and_background(client):
    c, _ = client
    r = c.post("/v1/images/generations", json={"prompt": "cat", "size": "64x32", "output_format": "webp"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["output_format"] == "webp" and body["size"] == "64x32" and body["background"] == "opaque"
    assert Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"]))).format == "WEBP"


def test_generations_transparent_jpeg_400(client):
    c, _ = client
    r = c.post("/v1/images/generations", json={"prompt": "x", "background": "transparent", "output_format": "jpeg"})
    assert r.status_code == 400 and r.json()["error"]["type"] == "invalid_request_error"


def test_generations_transparent_unsupported_model_400(client):
    c, _ = client
    r = c.post("/v1/images/generations", json={"prompt": "x", "size": "64x64", "background": "transparent"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "unsupported_background"


def test_edits_several_images_reach_a_unified_model(client, loader):
    c, _ = client
    files = [("image[]", ("a.png", _png((32, 32)), "image/png")), ("image[]", ("b.png", _png((16, 8)), "image/png")),
             ("mask", ("m.png", _png(mode="RGBA"), "image/png"))]
    r = c.post("/v1/images/edits", data={"prompt": "x", "model": "unified"}, files=files)
    assert r.status_code == 200, r.text
    refs = loader.unified.calls[0]["image"]
    assert [i.size for i in refs] == [(32, 32), (16, 8), (32, 32)]


def test_edits_too_many_images_400(client):
    c, _ = client
    files = [("image[]", (f"{i}.png", _png(), "image/png")) for i in range(17)]
    r = c.post("/v1/images/edits", data={"prompt": "x", "model": "unified"}, files=files)
    assert r.status_code == 400 and r.json()["error"]["code"] == "too_many_images"


def test_edits_several_images_on_a_classic_model_400(client):
    c, _ = client
    files = [("image[]", ("a.png", _png(), "image/png")), ("image[]", ("b.png", _png(), "image/png"))]
    r = c.post("/v1/images/edits", data={"prompt": "x"}, files=files)
    assert r.status_code == 400 and r.json()["error"]["code"] == "too_many_images"


def test_variations(client, loader):
    c, _ = client
    r = c.post("/v1/images/variations", data={"model": "unified", "n": "2"},
               files={"image": ("a.png", _png((24, 16)), "image/png")})
    assert r.status_code == 200, r.text
    assert len(r.json()["data"]) == 2 and r.json()["size"] == "24x16"
    assert loader.unified.calls[0]["prompt"] == "a variation"


def test_variations_missing_image_400(client):
    c, _ = client
    r = c.post("/v1/images/variations", data={"n": "1"})
    assert r.status_code == 400 and r.json()["error"]["param"] == "image"


def test_variations_single_image_only_400(client):
    c, _ = client
    files = [("image[]", ("a.png", _png(), "image/png")), ("image[]", ("b.png", _png(), "image/png"))]
    r = c.post("/v1/images/variations", data={"model": "unified"}, files=files)
    assert r.status_code == 400 and r.json()["error"]["code"] == "too_many_images"


def test_edits_oversized_image_400_before_decoding(client, monkeypatch):
    from PIL import ImageFile

    decoded = []
    monkeypatch.setattr(ImageFile.ImageFile, "load", lambda self: decoded.append(self.size))
    c, _ = client
    r = c.post("/v1/images/edits", data={"prompt": "x", "model": "unified"},
               files={"image": ("big.png", _png((4097, 4096)), "image/png")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "image_too_large"
    assert decoded == []


def test_edits_oversized_mask_400(client):
    c, _ = client
    files = [("image", ("a.png", _png(), "image/png")), ("mask", ("m.png", _png((4097, 4096), "RGBA"), "image/png"))]
    r = c.post("/v1/images/edits", data={"prompt": "x"}, files=files)
    assert r.status_code == 400 and r.json()["error"]["param"] == "mask"
