import base64
import io
from types import SimpleNamespace

from PIL import Image

import pytest
import torch

from app.errors import ApiError
from app.images import ImageService, edits_natively, highlight_mask, to_inpaint_mask
from app.registry import ModelRegistry
from app.schemas import EditRequest, GenerationRequest, VariationRequest
from tests.conftest import FakePipeline, FakeUnifiedPipeline, fake_deriver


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
    resp = svc.edit(EditRequest(prompt="make it red"), [src], None)
    assert len(resp.data) == 1
    call = reg.img2img("fake").calls[0]
    assert call["image"].size == (48, 40) and "mask_image" not in call
    assert reg.inpaint("fake").calls == []


def test_edit_with_mask_uses_inpaint_and_resizes(config, loader):
    svc, reg = _service(config, loader)
    src = Image.new("RGB", (48, 40), "blue")
    mask = Image.new("RGBA", (48, 40), (0, 0, 0, 255))
    mask.putpixel((0, 0), (0, 0, 0, 0))
    svc.edit(EditRequest(prompt="x", size="32x32"), [src], mask)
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


def _decode(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def test_edits_natively_needs_an_explicit_image_parameter():
    assert edits_natively(FakeUnifiedPipeline())
    assert not edits_natively(FakePipeline())  # **kwargs alone does not count
    assert not edits_natively(StrictPipeline())


def test_unified_generate_auto_size_leaves_size_to_pipeline(config, loader):
    svc, reg = _service(config, loader)
    resp = svc.generate(GenerationRequest(model="unified", prompt="cat", size="auto"))
    call = loader.unified.calls[0]
    assert call["width"] is None and call["height"] is None and call["image"] is None
    assert call["num_inference_steps"] == 8
    assert resp.size == "64x64"


def test_pipeline_runs_in_inference_mode(config, loader):
    svc, _ = _service(config, loader)
    svc.generate(GenerationRequest(model="unified", prompt="cat", size="64x64"))
    assert loader.unified.calls[0]["inference_mode"] is True


def test_unified_edit_passes_every_reference_and_keeps_alpha(config, loader):
    svc, reg = _service(config, loader)
    a = Image.new("RGBA", (40, 24), (0, 0, 255, 0))
    b = Image.new("RGB", (16, 16), "green")
    svc.edit(EditRequest(model="unified", prompt="put b on a"), [a, b], None)
    call = loader.unified.calls[0]
    assert call["image"] == [a, b] and call["image"][0].mode == "RGBA"
    assert call["width"] is None and call["prompt"] == "put b on a"
    assert reg.img2img("fake").calls == []


def test_unified_edit_sends_the_mask_as_last_reference(config, loader):
    svc, _ = _service(config, loader)
    src = Image.new("RGB", (32, 32), "blue")
    mask = Image.new("RGBA", (64, 64), (0, 0, 0, 255))
    mask.paste((0, 0, 0, 0), (0, 0, 32, 32))  # top-left quarter is the area to repaint
    svc.edit(EditRequest(model="unified", prompt="add a sun", size="48x48"), [src], mask)
    call = loader.unified.calls[0]
    refs = call["image"]
    assert len(refs) == 2 and refs[0] is src
    assert refs[1].size == (32, 32) and refs[1].getpixel((31, 31)) == (0, 0, 255)  # outside: untouched
    assert refs[1].getpixel((8, 8)) != (0, 0, 255)  # inside: highlighted
    assert call["prompt"] == "add a sun [mask is image 2]"
    assert (call["width"], call["height"]) == (48, 48)


def test_classic_edit_rejects_several_images(config, loader):
    svc, _ = _service(config, loader)
    img = Image.new("RGB", (8, 8))
    with pytest.raises(ApiError) as e:
        svc.edit(EditRequest(prompt="x"), [img, img], None)
    assert e.value.code == "too_many_images"


def test_transparent_background_wraps_the_prompt_and_keeps_alpha(config, loader):
    svc, _ = _service(config, loader)
    loader.unified.alpha = 0
    resp = svc.generate(GenerationRequest(model="unified", prompt="a dragon", size="64x64", background="transparent"))
    assert loader.unified.calls[0]["prompt"] == "RGBA. a dragon. Transparent background."
    assert resp.background == "transparent"
    assert _decode(resp.data[0].b64_json).mode == "RGBA"


def test_transparent_background_needs_a_template(config, loader):
    svc, _ = _service(config, loader)
    with pytest.raises(ApiError) as e:
        svc.generate(GenerationRequest(prompt="cat", size="64x64", background="transparent"))
    assert e.value.param == "background" and e.value.code == "unsupported_background"


def test_opaque_background_flattens_onto_white(config, loader):
    svc, _ = _service(config, loader)
    loader.unified.alpha = 0
    resp = svc.generate(GenerationRequest(model="unified", prompt="x", size="64x64", background="opaque"))
    img = _decode(resp.data[0].b64_json)
    assert resp.background == "opaque" and img.mode == "RGB" and img.getpixel((0, 0)) == (255, 255, 255)


def test_fully_opaque_alpha_is_dropped(config, loader):
    svc, _ = _service(config, loader)
    resp = svc.generate(GenerationRequest(model="unified", prompt="x", size="64x64"))
    assert resp.background == "opaque" and _decode(resp.data[0].b64_json).mode == "RGB"


@pytest.mark.parametrize("fmt, pil", [("jpeg", "JPEG"), ("webp", "WEBP"), ("png", "PNG")])
def test_output_format(config, loader, fmt, pil):
    svc, _ = _service(config, loader)
    loader.unified.alpha = 64
    resp = svc.generate(GenerationRequest(model="unified", prompt="x", size="64x64", output_format=fmt,
                                          output_compression=50))
    img = _decode(resp.data[0].b64_json)
    assert img.format == pil and resp.output_format == fmt
    assert img.mode == ("RGB" if fmt == "jpeg" else "RGBA")


def test_variation_uses_the_model_variation_prompt(config, loader):
    svc, _ = _service(config, loader)
    src = Image.new("RGB", (32, 24), "blue")
    resp = svc.variation(VariationRequest(model="unified", n=2, seed=3), src)
    call = loader.unified.calls[0]
    assert call["prompt"] == "a variation" and call["image"] == [src]
    assert len(resp.data) == 2 and resp.size == "32x24"


def test_variation_on_a_classic_model_goes_through_img2img(config, loader):
    svc, reg = _service(config, loader)
    svc.variation(VariationRequest(), Image.new("RGB", (32, 24), "blue"))
    call = reg.img2img("fake").calls[0]
    assert call["image"].size == (32, 24) and call["prompt"] == config.models["fake"].variation_prompt


def test_highlight_mask_tints_and_outlines_only_the_editable_area():
    src = Image.new("RGB", (40, 40), (0, 0, 255))
    mask = Image.new("RGBA", (40, 40), (0, 0, 0, 255))
    mask.paste((0, 0, 0, 0), (0, 0, 20, 40))  # left half editable
    out = highlight_mask(src, mask)
    r, g, b = out.getpixel((8, 20))
    assert r > 100 and b < 255  # tinted towards red
    assert out.getpixel((20, 20)) == (255, 0, 0)  # outline on the boundary
    assert out.getpixel((35, 20)) == (0, 0, 255)  # untouched outside


def test_alpha_noise_on_an_opaque_image_is_not_transparency(config, loader):
    svc, _ = _service(config, loader)
    loader.unified.alpha = 217  # what the Qwen-Image VAE leaves on a few pixels of an opaque photo
    resp = svc.generate(GenerationRequest(model="unified", prompt="x", size="64x64"))
    assert resp.background == "opaque" and _decode(resp.data[0].b64_json).mode == "RGB"



class OomOncePipeline(FakeUnifiedPipeline):
    """Runs out of GPU memory on its first call only."""

    def __call__(self, **kwargs):
        if not self.calls:
            self.calls.append(kwargs)
            raise torch.OutOfMemoryError("CUDA out of memory")
        return super().__call__(**kwargs)


def test_out_of_gpu_memory_is_a_400_and_the_next_request_runs(config):
    pipe = OomOncePipeline()
    svc = ImageService(ModelRegistry(config, loader=lambda cfg: pipe, deriver=fake_deriver))
    req = GenerationRequest(model="unified", prompt="x", size="64x64")
    with pytest.raises(ApiError) as e:
        svc.generate(req)
    assert e.value.status == 400 and e.value.code == "insufficient_gpu_memory"
    # A chained OOM would keep the failed call's frames, and their GPU tensors, alive.
    assert e.value.__context__ is None
    assert len(svc.generate(req).data) == 1



class KvCachePipeline(FakeUnifiedPipeline):
    """Has a prefix KV cache and runs out of GPU memory whenever it is on."""

    def __call__(self, prompt, image=None, width=None, height=None, num_images_per_prompt=1, generator=None,
                 num_inference_steps=40, use_kv_cache=True):
        self.calls.append(dict(use_kv_cache=use_kv_cache, generator=generator))
        if use_kv_cache:
            raise torch.OutOfMemoryError("CUDA out of memory")
        img = Image.new("RGB", (width or 64, height or 64), "red")
        return SimpleNamespace(images=[img] * num_images_per_prompt)


def test_out_of_memory_retries_without_the_kv_cache(config):
    pipe = KvCachePipeline()
    svc = ImageService(ModelRegistry(config, loader=lambda cfg: pipe, deriver=fake_deriver))
    resp = svc.generate(GenerationRequest(model="unified", prompt="x", size="64x64", seed=3))
    assert len(resp.data) == 1
    first, retry = pipe.calls
    assert first["use_kv_cache"] is True and retry["use_kv_cache"] is False
    # Same noise on the retry: each attempt gets its own generator seeded alike.
    assert retry["generator"] is not first["generator"]
    assert retry["generator"].initial_seed() == first["generator"].initial_seed() == 3


def test_no_retry_when_the_kv_cache_is_already_off(config):
    config.models["unified"].defaults["use_kv_cache"] = 0
    pipe = KvCachePipeline()
    svc = ImageService(ModelRegistry(config, loader=lambda cfg: pipe, deriver=fake_deriver))
    svc.generate(GenerationRequest(model="unified", prompt="x", size="64x64"))
    assert len(pipe.calls) == 1


def test_pipelines_without_kv_cache_are_not_retried(config):
    pipe = OomOncePipeline()
    svc = ImageService(ModelRegistry(config, loader=lambda cfg: pipe, deriver=fake_deriver))
    with pytest.raises(ApiError):
        svc.generate(GenerationRequest(model="unified", prompt="x", size="64x64"))
    assert len(pipe.calls) == 1


def test_kv_cache_fallback_can_be_turned_off(config):
    config.models["unified"].kv_cache_fallback = False
    pipe = KvCachePipeline()
    svc = ImageService(ModelRegistry(config, loader=lambda cfg: pipe, deriver=fake_deriver))
    with pytest.raises(ApiError) as e:
        svc.generate(GenerationRequest(model="unified", prompt="x", size="64x64"))
    assert e.value.code == "insufficient_gpu_memory" and len(pipe.calls) == 1


def test_use_kv_cache_default_reaches_the_pipeline(config):
    config.models["unified"].defaults["use_kv_cache"] = 0
    pipe = KvCachePipeline()
    svc = ImageService(ModelRegistry(config, loader=lambda cfg: pipe, deriver=fake_deriver))
    svc.generate(GenerationRequest(model="unified", prompt="x", size="64x64"))
    assert pipe.calls == [{"use_kv_cache": 0, "generator": None}]


def test_out_of_memory_reloads_the_model_before_retrying(config):
    pipes = []

    def loader(cfg):
        pipes.append(KvCachePipeline())
        return pipes[-1]

    reg = ModelRegistry(config, loader=loader, deriver=fake_deriver)
    ImageService(reg).generate(GenerationRequest(model="unified", prompt="x", size="64x64"))
    first, second = pipes
    assert [c["use_kv_cache"] for c in first.calls] == [True]
    assert [c["use_kv_cache"] for c in second.calls] == [False]


def test_final_out_of_memory_leaves_the_model_unloaded(config):
    pipe = OomOncePipeline()
    reg = ModelRegistry(config, loader=lambda cfg: pipe, deriver=fake_deriver)
    with pytest.raises(ApiError):
        ImageService(reg).generate(GenerationRequest(model="unified", prompt="x", size="64x64"))
    assert not reg.is_loaded("unified")
