"""Lazy loading and caching of diffusers pipelines declared in the config."""

from __future__ import annotations

import gc
import inspect
import logging
import os
import threading
import time
from typing import Any, Callable, Literal

import torch

from app.config import AppConfig, MaxMemory, ModelConfig
from app.errors import ApiError, ModelNotFound

log = logging.getLogger(__name__)

Kind = Literal["img2img", "inpaint"]

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def resolve_device(device: str, cuda_available: bool | None = None) -> str:
    if cuda_available is None:
        cuda_available = torch.cuda.is_available()
    if device == "auto":
        return "cuda" if cuda_available else "cpu"
    return device


def resolve_dtype(dtype: str, device: str) -> torch.dtype:
    if dtype == "auto":
        return torch.float16 if device == "cuda" else torch.float32
    return _DTYPES[dtype]


def resolve_token(configured: str | None) -> str | None:
    """Token from config.yaml first, env HF_TOKEN otherwise."""
    return configured or os.environ.get("HF_TOKEN") or None


def default_loader(cfg: ModelConfig) -> Any:
    """Build the text2image pipeline for one config entry (downloads on first use)."""
    from diffusers import AutoPipelineForText2Image

    token = resolve_token(cfg.hf_token)
    device = resolve_device(cfg.device)
    dtype = resolve_dtype(cfg.dtype, device)
    log.info("Loading %s on %s (%s)", cfg.model, device, dtype)
    components: dict[str, Any] = {}
    if cfg.transformer_file:
        components["transformer"] = load_transformer_file(cfg.model, cfg.transformer_file, dtype, token)
    pipe = AutoPipelineForText2Image.from_pretrained(cfg.model, dtype=dtype, token=token, **components)

    names, scales = [], []
    for i, lora in enumerate(cfg.loras):
        name = f"lora_{i}"
        kwargs: dict[str, Any] = {"adapter_name": name, "token": token}
        if lora.weight_name:
            kwargs["weight_name"] = lora.weight_name
        log.info("Loading LoRA %s (scale %s)", lora.repo, lora.scale)
        pipe.load_lora_weights(lora.repo, **kwargs)
        names.append(name)
        scales.append(lora.scale)
    if names:
        pipe.set_adapters(names, adapter_weights=scales)

    if cfg.placement:
        place_components(pipe, cfg.placement, device)
    elif cfg.enable_cpu_offload and device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)
    if cfg.vae_tile_size:
        enable_vae_tiling(pipe.vae, cfg.vae_tile_size)
    return pipe


def load_transformer_file(repo: str, path: str, dtype: torch.dtype, token: str | None) -> Any:
    """The transformer of `repo`, with its weights from a single file (GGUF or safetensors)."""
    import diffusers
    from diffusers import DiffusionPipeline, GGUFQuantizationConfig

    _, class_name = DiffusionPipeline.load_config(repo, token=token)["transformer"]
    kwargs: dict[str, Any] = {"config": repo, "subfolder": "transformer", "dtype": dtype, "token": token}
    if path.endswith(".gguf"):
        kwargs["quantization_config"] = GGUFQuantizationConfig(compute_dtype=dtype)
    log.info("Loading %s from %s", class_name, path)
    return getattr(diffusers, class_name).from_single_file(path, **kwargs)


def enable_vae_tiling(vae: Any, size: int) -> None:
    """Tiles of `size` pixels overlapping by a quarter, for VAEs that take a tile size (Qwen-Image, Wan)."""
    params = inspect.signature(vae.enable_tiling).parameters
    if "tile_sample_min_height" not in params:
        log.warning("%s takes no tile size: using its default tiles", type(vae).__name__)
        vae.enable_tiling()
        return
    stride = size * 3 // 4
    vae.enable_tiling(
        tile_sample_min_height=size,
        tile_sample_min_width=size,
        tile_sample_stride_height=stride,
        tile_sample_stride_width=stride,
    )


def place_components(pipe: Any, placement: dict[str, MaxMemory | str], device: str) -> None:
    """Dispatch each torch module of the pipeline over the devices of its placement entry."""
    from accelerate import cpu_offload_with_hook, dispatch_model, infer_auto_device_map
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    modules = {name: m for name, m in pipe.components.items() if isinstance(m, torch.nn.Module)}
    unknown = set(placement) - set(modules)
    if unknown:
        raise ValueError(f"placement names {sorted(unknown)}, the pipeline only has {sorted(modules)}")
    offloaded = [name for name in modules if placement.get(name) == "offload"]
    hooks = []
    for name in offloaded:
        log.info("Placing %s: RAM, moved to %s while it runs", name, device)
        _, hook = cpu_offload_with_hook(modules[name], device, prev_module_hook=hooks[-1] if hooks else None)
        hooks.append(hook)
    if len(hooks) > 1:
        # Close the loop: each offloaded component sends the previous one back to RAM when it starts, so the
        # first one of the next request also evicts the last one of this request.
        hooks[0].hook.prev_module_hook = hooks[-1]
    for name, module in modules.items():
        max_memory = placement.get(name)
        if max_memory == "offload":
            continue
        if max_memory is None:
            device_map: dict[str, Any] = {"": device}
            main = device
        else:
            device_map = infer_auto_device_map(
                module,
                max_memory=max_memory,
                no_split_module_classes=list(getattr(module, "_no_split_modules", None) or []),
                dtype=getattr(module, "dtype", None),
            )
            main = next(d for d in max_memory if d != "cpu")
        devices = set(device_map.values())
        log.info("Placing %s: %s", name, sorted(str(d) for d in devices))
        if len(devices) == 1:
            # Whole on one device: a plain move plus one hook at the top that brings the inputs there, since the
            # pipeline creates its tensors on whichever device it considers the execution one. dispatch_model
            # would rebuild every parameter, which fails on quantized ones (GGUF).
            target = devices.pop()
            module.to(f"cuda:{target}" if isinstance(target, int) else target)
            add_hook_to_module(module, AlignDevicesHook(execution_device=target, io_same_device=True))
        else:
            dispatch_model(module, device_map, main_device=main, force_hooks=True)


def release_weights(pipe: Any) -> None:
    """Free the memory of a pipeline's modules even while something still references the pipeline.

    Dropping the registry's reference is not enough: the request that just failed, or its caller, still holds
    the pipeline, and loading a fresh copy next to it runs out of memory. The modules are left on the meta
    device (no storage), so a stale reference can no longer be used by mistake either.
    """
    for module in getattr(pipe, "components", {}).values():
        if not isinstance(module, torch.nn.Module):
            continue
        try:
            from accelerate.hooks import remove_hook_from_module

            remove_hook_from_module(module, recurse=True)
            module.to("meta")
        except Exception:
            # Some quantized parameters cannot move to meta: at least get them off the GPU.
            log.warning("Could not release %s on meta, moving it to cpu", type(module).__name__, exc_info=True)
            module.to("cpu")


def default_deriver(kind: Kind, pipe: Any) -> Any:
    """Derive an img2img / inpaint pipeline sharing the weights of a text2image one."""
    from diffusers import AutoPipelineForImage2Image, AutoPipelineForInpainting

    cls = AutoPipelineForImage2Image if kind == "img2img" else AutoPipelineForInpainting
    return cls.from_pipe(pipe)


class ModelRegistry:
    def __init__(
        self,
        config: AppConfig,
        loader: Callable[[ModelConfig], Any] = default_loader,
        deriver: Callable[[Kind, Any], Any] = default_deriver,
    ):
        self._config = config
        self._loader = loader
        self._deriver = deriver
        self._pipes: dict[tuple[str, str], Any] = {}
        self._used: dict[str, None] = {}  # loaded model names, least recently used first
        self.created = int(time.time())
        # Serialises everything that touches the GPU: loading, unloading and pipeline calls. Concurrent requests
        # queue instead of competing for RAM/VRAM, and a model is never unloaded while a request uses it.
        # Reentrant: ImageService holds it around a whole request, which loads then runs.
        self.lock = threading.RLock()

    def names(self) -> list[str]:
        return list(self._config.models)

    def resolve_name(self, name: str | None) -> str:
        name = name or self._config.default_model
        if name not in self._config.models:
            raise ModelNotFound(name)
        return name

    def config(self, name: str) -> ModelConfig:
        return self._config.models[self.resolve_name(name)]

    def is_loaded(self, name: str) -> bool:
        return (self.resolve_name(name), "text2image") in self._pipes

    def describe(self, name: str) -> dict[str, Any]:
        name = self.resolve_name(name)
        cfg = self._config.models[name]
        device = resolve_device(cfg.device)
        return {
            "id": name,
            "created": self.created,
            "repo": cfg.model,
            "device": device,
            "dtype": str(resolve_dtype(cfg.dtype, device)).removeprefix("torch."),
            "loaded": self.is_loaded(name),
        }

    def text2image(self, name: str) -> Any:
        name = self.resolve_name(name)
        with self.lock:
            key = (name, "text2image")
            if key not in self._pipes:
                self._make_room()
                self._pipes[key] = self._load(name)
            self._used.pop(name, None)
            self._used[name] = None
            return self._pipes[key]

    def _load(self, name: str) -> Any:
        try:
            return self._loader(self._config.models[name])
        except torch.OutOfMemoryError:
            pass
        # Outside the except block, so the traceback no longer holds the half-loaded weights.
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise ApiError(f"Not enough GPU memory to load the model '{name}'", status=503, code="insufficient_gpu_memory")

    def _make_room(self) -> None:
        limit = self._config.max_loaded_models
        while limit is not None and len(self._used) >= limit:
            self.unload(next(iter(self._used)))

    def unload(self, name: str) -> None:
        """Drop a model and its derived pipelines; it is loaded again on its next use."""
        with self.lock:
            log.info("Unloading %s", name)
            self._used.pop(name, None)
            for key in [k for k in self._pipes if k[0] == name]:
                release_weights(self._pipes.pop(key))
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def pipeline(self, name: str, kind: str = "text2image") -> Any:
        return self.text2image(name) if kind == "text2image" else self._derived(name, kind)

    def _derived(self, name: str, kind: Kind) -> Any:
        with self.lock:
            base = self.text2image(name)
            key = (name, kind)
            if key not in self._pipes:
                self._pipes[key] = self._deriver(kind, base)
            return self._pipes[key]

    def img2img(self, name: str) -> Any:
        return self._derived(name, "img2img")

    def inpaint(self, name: str) -> Any:
        return self._derived(name, "inpaint")
