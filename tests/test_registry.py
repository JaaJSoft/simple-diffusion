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
    assert reg.names() == ["fake", "other", "unified"]
    with pytest.raises(ModelNotFound):
        reg.resolve_name("missing")


def test_resolve_token_prefers_config_then_env(monkeypatch):
    from app.registry import resolve_token

    monkeypatch.setenv("HF_TOKEN", "hf_env")
    assert resolve_token("hf_cfg") == "hf_cfg"
    assert resolve_token(None) == "hf_env"
    monkeypatch.delenv("HF_TOKEN")
    assert resolve_token(None) is None


class _Pipe:
    def __init__(self):
        self.components = {"transformer": torch.nn.Linear(2, 2), "vae": torch.nn.Linear(2, 2), "scheduler": object()}


def test_place_components_dispatches_every_module(monkeypatch):
    import accelerate

    from app.registry import place_components

    dispatched = {}
    monkeypatch.setattr(accelerate, "infer_auto_device_map", lambda module, **kw: {"": 0, "_max": kw["max_memory"]})
    monkeypatch.setattr(accelerate, "dispatch_model",
                        lambda module, device_map, **kw: dispatched.__setitem__(module, (device_map, kw)))
    pipe = _Pipe()
    place_components(pipe, {"transformer": {"cpu": "1GiB", 1: "2GiB"}}, "cuda")
    tmap, tkw = dispatched[pipe.components["transformer"]]
    assert tmap["_max"] == {"cpu": "1GiB", 1: "2GiB"} and tkw == {"main_device": 1, "force_hooks": True}
    vmap, vkw = dispatched[pipe.components["vae"]]
    assert vmap == {"": "cuda"} and vkw["main_device"] == "cuda"
    assert len(dispatched) == 2


def test_place_components_rejects_unknown_component():
    from app.registry import place_components

    with pytest.raises(ValueError, match="unet"):
        place_components(_Pipe(), {"unet": {0: "1GiB"}}, "cuda")


class _TileVae:
    def __init__(self):
        self.kwargs = None

    def enable_tiling(self, tile_sample_min_height=None, tile_sample_min_width=None,
                      tile_sample_stride_height=None, tile_sample_stride_width=None):
        self.kwargs = dict(h=tile_sample_min_height, w=tile_sample_min_width,
                           sh=tile_sample_stride_height, sw=tile_sample_stride_width)


class _PlainVae:
    def __init__(self):
        self.enabled = False

    def enable_tiling(self):
        self.enabled = True


def test_vae_tiling_uses_the_configured_size_with_a_quarter_overlap():
    from app.registry import enable_vae_tiling

    vae = _TileVae()
    enable_vae_tiling(vae, 1024)
    assert vae.kwargs == {"h": 1024, "w": 1024, "sh": 768, "sw": 768}


def test_vae_tiling_falls_back_to_defaults_without_a_size_parameter():
    from app.registry import enable_vae_tiling

    vae = _PlainVae()
    enable_vae_tiling(vae, 1024)
    assert vae.enabled
