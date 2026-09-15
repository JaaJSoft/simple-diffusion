from types import SimpleNamespace

import pytest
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


class FakeLoader:
    def __init__(self):
        self.loaded = []

    def __call__(self, cfg):
        self.loaded.append(cfg.model)
        return FakePipeline()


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
        },
    })


@pytest.fixture
def loader():
    return FakeLoader()
