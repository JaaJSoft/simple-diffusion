import pytest
import torch

from app.errors import ModelNotFound
from app.registry import ModelRegistry, resolve_device, resolve_dtype
from tests.conftest import fake_deriver


def test_resolve_device():
    assert resolve_device("auto", cuda_available=True) == "cuda"
    assert resolve_device("auto", cuda_available=False) == "cpu"
    assert resolve_device("cpu", cuda_available=True) == "cpu"
    assert resolve_device("cuda", cuda_available=True) == "cuda"


def test_resolve_dtype():
    assert resolve_dtype("auto", "cuda") is torch.float16
    assert resolve_dtype("auto", "cpu") is torch.float32
    assert resolve_dtype("bfloat16", "cpu") is torch.bfloat16


def test_lazy_load_and_cache(config, loader):
    reg = ModelRegistry(config, loader=loader, deriver=fake_deriver)
    assert loader.loaded == []
    p1 = reg.text2image("fake")
    p2 = reg.text2image("fake")
    assert p1 is p2 and loader.loaded == ["fake/repo"]


def test_derived_pipelines_cached(config, loader):
    reg = ModelRegistry(config, loader=loader, deriver=fake_deriver)
    a = reg.img2img("fake")
    assert a.kind == "img2img" and reg.img2img("fake") is a
    assert reg.inpaint("fake").kind == "inpaint"
    assert loader.loaded == ["fake/repo"]


def test_resolve_name(config, loader):
    reg = ModelRegistry(config, loader=loader, deriver=fake_deriver)
    assert reg.resolve_name(None) == "fake"
    assert reg.resolve_name("other") == "other"
    assert reg.names() == ["fake", "other"]
    with pytest.raises(ModelNotFound):
        reg.resolve_name("missing")


def test_resolve_token_prefers_config_then_env(monkeypatch):
    from app.registry import resolve_token

    monkeypatch.setenv("HF_TOKEN", "hf_env")
    assert resolve_token("hf_cfg") == "hf_cfg"
    assert resolve_token(None) == "hf_env"
    monkeypatch.delenv("HF_TOKEN")
    assert resolve_token(None) is None
