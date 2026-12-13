from types import SimpleNamespace

import pytest
import torch

from app.errors import ModelNotFound
from app.registry import ModelRegistry, resolve_device, resolve_dtype
from tests.conftest import FakeLoader, fake_deriver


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
    import accelerate.hooks

    from app.registry import place_components

    dispatched, hooked = {}, {}
    maps = {"transformer": {"a": 1, "b": "cpu"}}
    monkeypatch.setattr(accelerate, "infer_auto_device_map", lambda module, **kw: dispatched.setdefault("max", kw["max_memory"]) and maps["transformer"])
    monkeypatch.setattr(accelerate, "dispatch_model",
                        lambda module, device_map, **kw: dispatched.__setitem__(module, (device_map, kw)))
    monkeypatch.setattr(accelerate.hooks, "add_hook_to_module", lambda module, hook: hooked.__setitem__(module, hook))
    pipe = _Pipe()
    place_components(pipe, {"transformer": {"cpu": "1GiB", 1: "2GiB"}}, "cpu")
    # Spread over a GPU and RAM: dispatched, with hooks forced.
    tmap, tkw = dispatched[pipe.components["transformer"]]
    assert dispatched["max"] == {"cpu": "1GiB", 1: "2GiB"}
    assert tmap == {"a": 1, "b": "cpu"} and tkw == {"main_device": 1, "force_hooks": True}
    # Not listed: whole on `device`, moved and given one alignment hook, never dispatched.
    vae = pipe.components["vae"]
    assert vae not in dispatched and hooked[vae].execution_device == "cpu" and hooked[vae].io_same_device
    assert len(hooked) == 1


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



def _two_models(config, limit):
    config.max_loaded_models = limit
    return ModelRegistry(config, loader=FakeLoader(), deriver=fake_deriver)


def test_max_loaded_models_unloads_the_least_recently_used(config):
    reg = _two_models(config, 2)
    reg.text2image("fake")
    reg.img2img("other")
    reg.text2image("fake")  # "other" is now the least recently used
    reg.text2image("unified")
    assert not reg.is_loaded("other") and reg.is_loaded("fake") and reg.is_loaded("unified")
    assert not any(k[0] == "other" for k in reg._pipes)  # derived pipelines go with their model


def test_unloaded_model_is_loaded_again_on_demand(config):
    reg = _two_models(config, 1)
    first = reg.text2image("fake")
    reg.text2image("other")
    assert not reg.is_loaded("fake")
    assert reg.text2image("fake") is not first and reg._loader.loaded == ["fake/repo", "other/repo", "fake/repo"]


def test_no_limit_keeps_every_model(config, loader):
    reg = ModelRegistry(config, loader=loader, deriver=fake_deriver)
    for name in reg.names():
        reg.text2image(name)
    assert all(reg.is_loaded(n) for n in reg.names())


def test_loading_waits_for_the_running_request(config):
    import threading

    reg = _two_models(config, 1)
    reg.text2image("fake")
    order = []
    with reg.lock:  # a request is running on "fake"
        t = threading.Thread(target=lambda: (reg.text2image("other"), order.append("loaded other")))
        t.start()
        t.join(0.2)
        order.append("request done")
    t.join(2)
    assert order == ["request done", "loaded other"]


def test_transformer_file_is_passed_to_the_pipeline(monkeypatch):
    import diffusers

    import app.registry as registry
    from app.config import ModelConfig

    seen = {}

    class FakeAuto:
        @staticmethod
        def from_pretrained(repo, **kwargs):
            seen.update(kwargs, repo=repo)
            return SimpleNamespace(to=lambda device: None)

    monkeypatch.setattr(diffusers, "AutoPipelineForText2Image", FakeAuto)
    monkeypatch.setattr(registry, "load_transformer_file",
                        lambda repo, path, dtype, token: ("transformer from", repo, path))
    cfg = ModelConfig(model="org/repo", device="cpu", transformer_file="https://huggingface.co/x/y/blob/main/t.gguf")
    registry.default_loader(cfg)
    assert seen["repo"] == "org/repo"
    assert seen["transformer"] == ("transformer from", "org/repo", "https://huggingface.co/x/y/blob/main/t.gguf")


def test_load_transformer_file_quantizes_gguf_only(monkeypatch):
    import diffusers

    from app.registry import load_transformer_file

    calls = []

    class FakeTransformer:
        @staticmethod
        def from_single_file(path, **kwargs):
            calls.append((path, kwargs))

    monkeypatch.setattr(diffusers.DiffusionPipeline, "load_config",
                        staticmethod(lambda repo, token=None: {"transformer": ["diffusers", "FakeTransformer"]}))
    monkeypatch.setattr(diffusers, "FakeTransformer", FakeTransformer, raising=False)
    load_transformer_file("org/repo", "t.gguf", torch.bfloat16, None)
    load_transformer_file("org/repo", "t.safetensors", torch.bfloat16, None)
    (gguf_path, gguf_kw), (st_path, st_kw) = calls
    assert gguf_kw["config"] == "org/repo" and gguf_kw["subfolder"] == "transformer"
    assert gguf_kw["quantization_config"].compute_dtype is torch.bfloat16
    assert "quantization_config" not in st_kw


def test_unload_drops_derived_pipelines(config, loader):
    reg = ModelRegistry(config, loader=loader, deriver=fake_deriver)
    reg.img2img("fake")
    reg.unload("fake")
    assert not reg.is_loaded("fake") and not any(k[0] == "fake" for k in reg._pipes)
    assert reg.pipeline("fake", "inpaint").kind == "inpaint" and loader.loaded == ["fake/repo", "fake/repo"]


def test_unload_frees_the_weights_of_a_pipeline_still_referenced(config):
    from types import SimpleNamespace

    pipe = SimpleNamespace(components={"transformer": torch.nn.Linear(2, 2), "scheduler": object()})
    reg = ModelRegistry(config, loader=lambda cfg: pipe, deriver=fake_deriver)
    held = reg.text2image("fake")  # e.g. the request that just ran out of memory
    reg.unload("fake")
    assert held.components["transformer"].weight.device.type == "meta"


def test_out_of_memory_while_loading_is_an_api_error(config):
    from app.errors import ApiError

    def loader(cfg):
        raise torch.OutOfMemoryError("CUDA out of memory")

    reg = ModelRegistry(config, loader=loader, deriver=fake_deriver)
    with pytest.raises(ApiError) as e:
        reg.text2image("fake")
    assert e.value.status == 503 and e.value.code == "insufficient_gpu_memory" and e.value.__context__ is None
    assert not reg.is_loaded("fake")


def test_offloaded_components_evict_each_other_in_a_loop(monkeypatch):
    import accelerate
    import accelerate.hooks

    from app.registry import place_components

    made = []

    def fake_offload(module, device, prev_module_hook=None):
        hook = SimpleNamespace(module=module, device=device, hook=SimpleNamespace(prev_module_hook=prev_module_hook))
        made.append(hook)
        return module, hook

    monkeypatch.setattr(accelerate, "cpu_offload_with_hook", fake_offload)
    monkeypatch.setattr(accelerate.hooks, "add_hook_to_module", lambda module, hook: None)
    pipe = SimpleNamespace(components={"text_encoder": torch.nn.Linear(2, 2), "transformer": torch.nn.Linear(2, 2),
                                       "vae": torch.nn.Linear(2, 2)})
    place_components(pipe, {"transformer": "offload", "vae": "offload"}, "cpu")
    tr, vae = made
    assert tr.module is pipe.components["transformer"] and vae.module is pipe.components["vae"]
    assert vae.hook.prev_module_hook is tr and tr.hook.prev_module_hook is vae
    assert tr.device == "cpu"


def test_offload_placement_needs_no_gpu_index():
    from app.config import AppConfig

    cfg = AppConfig.model_validate({"default_model": "a", "models": {"a": {
        "model": "r", "device": "cuda", "placement": {"transformer": "offload", "text_encoder": {0: "2GiB", "cpu": "8GiB"}}}}})
    assert cfg.models["a"].placement["transformer"] == "offload"
