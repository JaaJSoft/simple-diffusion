from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from app.config import AppConfig


class FakePipeline:
    """Stands in for a diffusers pipeline: records kwargs, returns solid images."""

    def __init__(self, kind="text2image"):
        self.kind = kind
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        n = kwargs.get("num_images_per_prompt", 1)
        if "image" in kwargs and kwargs.get("width") is None:
            w, h = kwargs["image"].size
        else:
            w, h = kwargs.get("width", 64), kwargs.get("height", 64)
        return SimpleNamespace(images=[Image.new("RGB", (w, h), "red") for _ in range(n)])


class FakeUnifiedPipeline:
    """Stands in for a pipeline that both generates and edits (Qwen-Image 2.x): explicit `image` parameter,
    RGBA output whose alpha is `alpha`. Without a size it answers at the last reference's size, else 64x64."""

    def __init__(self, alpha=255):
        self.alpha = alpha
        self.calls = []

    def __call__(self, prompt, image=None, width=None, height=None, num_images_per_prompt=1, generator=None,
                 num_inference_steps=40):
        self.calls.append(dict(prompt=prompt, image=image, width=width, height=height,
                               num_inference_steps=num_inference_steps,
                               inference_mode=torch.is_inference_mode_enabled()))
        if width is None:
            width, height = image[-1].size if image else (64, 64)
        img = Image.new("RGBA", (width, height), (255, 0, 0, self.alpha))
        return SimpleNamespace(images=[img] * num_images_per_prompt)


class FakeLoader:
    def __init__(self):
        self.loaded = []
        self.unified = FakeUnifiedPipeline()

    def __call__(self, cfg):
        self.loaded.append(cfg.model)
        return self.unified if cfg.model == "unified/repo" else FakePipeline()


def fake_deriver(kind, pipe):
    return FakePipeline(kind)


@pytest.fixture
def config():
    return AppConfig.model_validate({
        "default_model": "fake",
        "models": {
            "fake": {"model": "fake/repo", "device": "cpu", "dtype": "float32",
                     "defaults": {"num_inference_steps": 2, "guidance_scale": 1.5}},
            "other": {"model": "other/repo", "device": "cpu"},
            "unified": {"model": "unified/repo", "device": "cpu", "defaults": {"num_inference_steps": 8},
                        "transparent_prompt": "RGBA. {prompt}. Transparent background.",
                        "mask_prompt": "{prompt} [mask is image {mask}]",
                        "variation_prompt": "a variation"},
        },
    })


@pytest.fixture
def loader():
    return FakeLoader()
