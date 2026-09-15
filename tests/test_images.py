import base64
import io
from types import SimpleNamespace

from PIL import Image

from app.images import ImageService, to_inpaint_mask
from app.registry import ModelRegistry
from app.schemas import EditRequest, GenerationRequest
from tests.conftest import fake_deriver


def _service(config, loader):
    reg = ModelRegistry(config, loader=loader, deriver=fake_deriver)
    return ImageService(reg), reg


def test_generate_b64_applies_defaults(config, loader):
    svc, reg = _service(config, loader)
    resp = svc.generate(GenerationRequest(prompt="cat", n=2, size="64x32", seed=7))
    assert len(resp.data) == 2
    img = Image.open(io.BytesIO(base64.b64decode(resp.data[0].b64_json)))
    assert img.size == (64, 32)
    call = reg.text2image("fake").calls[0]
    assert call["prompt"] == "cat" and call["num_images_per_prompt"] == 2
    assert call["width"] == 64 and call["height"] == 32
    assert call["num_inference_steps"] == 2 and call["guidance_scale"] == 1.5
    assert call["generator"] is not None


def test_generate_without_seed_has_no_generator(config, loader):
    svc, reg = _service(config, loader)
    svc.generate(GenerationRequest(prompt="cat", size="64x64"))
    assert reg.text2image("fake").calls[0]["generator"] is None


def test_edit_without_mask_uses_img2img(config, loader):
    svc, reg = _service(config, loader)
    src = Image.new("RGB", (48, 40), "blue")
    resp = svc.edit(EditRequest(prompt="make it red"), src, None)
    assert len(resp.data) == 1
    call = reg.img2img("fake").calls[0]
    assert call["image"].size == (48, 40) and "mask_image" not in call
    assert reg.inpaint("fake").calls == []


def test_edit_with_mask_uses_inpaint_and_resizes(config, loader):
    svc, reg = _service(config, loader)
    src = Image.new("RGB", (48, 40), "blue")
    mask = Image.new("RGBA", (48, 40), (0, 0, 0, 255))
    mask.putpixel((0, 0), (0, 0, 0, 0))
    svc.edit(EditRequest(prompt="x", size="32x32"), src, mask)
    call = reg.inpaint("fake").calls[0]
    assert call["image"].size == (32, 32) and call["mask_image"].size == (32, 32)


def test_to_inpaint_mask_alpha():
    mask = Image.new("RGBA", (2, 1), (0, 0, 0, 255))
    mask.putpixel((1, 0), (0, 0, 0, 0))
    out = to_inpaint_mask(mask)
    assert out.mode == "L" and out.getpixel((0, 0)) == 0 and out.getpixel((1, 0)) == 255


def test_to_inpaint_mask_no_alpha_keeps_white():
    mask = Image.new("RGB", (2, 1), "black")
    mask.putpixel((1, 0), (255, 255, 255))
    out = to_inpaint_mask(mask)
    assert out.getpixel((0, 0)) == 0 and out.getpixel((1, 0)) == 255


class StrictPipeline:
    """Explicit signature, no **kwargs: unsupported defaults must be filtered out."""

    def __init__(self):
        self.calls = []

    def __call__(self, prompt, num_images_per_prompt=1, width=None, height=None, generator=None, num_inference_steps=1):
        self.calls.append(dict(prompt=prompt, width=width, height=height, num_inference_steps=num_inference_steps))
        return SimpleNamespace(images=[Image.new("RGB", (width, height), "red")] * num_images_per_prompt)


def test_defaults_not_accepted_by_pipeline_are_dropped(config):
    config.models["fake"].defaults["strength"] = 0.6
    strict = StrictPipeline()
    reg = ModelRegistry(config, loader=lambda cfg: strict, deriver=fake_deriver)
    ImageService(reg).generate(GenerationRequest(prompt="cat", size="64x64"))
    assert strict.calls[0]["num_inference_steps"] == 2
    assert "strength" not in strict.calls[0]
