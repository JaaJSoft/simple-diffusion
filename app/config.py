"""YAML-driven configuration: which models to serve and how to load them."""

from __future__ import annotations

import os
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class LoraConfig(BaseModel):
    repo: str
    weight_name: str | None = None
    scale: float = 1.0


DEFAULT_MASK_PROMPT = (
    "{prompt}. Image {mask} is image 1 with the area to change highlighted in red: make the change only "
    "inside that red area and keep everything outside it identical to image 1. "
    "The red highlight must not appear in the result."
)
DEFAULT_VARIATION_PROMPT = (
    "Create a new variation of image 1: keep its subject, style and color palette, "
    "but vary the composition, the point of view and the details."
)

# A GPU index or "cpu", mapped to the most memory a component may take there ("9GiB").
MaxMemory = dict[int | Literal["cpu"], str]


class ModelConfig(BaseModel):
    model: str
    # "auto" picks cuda when torch sees a GPU (ROCm builds also report "cuda"), else cpu.
    device: Literal["cpu", "cuda", "auto"] = "auto"
    # "auto" picks float16 on cuda and float32 on cpu.
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    enable_cpu_offload: bool = False
    # Spreads pipeline components (transformer, text_encoder, vae...) over several GPUs and RAM instead of
    # moving the whole pipeline to `device`. Layers placed on cpu stay in RAM and are copied to the first GPU
    # of their map when the component runs. Components not listed go whole on `device`.
    # A component set to "offload" instead lives in RAM and moves whole to `device` when it runs; it goes back
    # to RAM when another "offload" component starts. Two large components that run one after the other
    # (transformer, then the VAE decoding) can then each have the whole GPU, at the cost of moving them.
    placement: dict[str, MaxMemory | Literal["offload"]] = Field(default_factory=dict)
    # Decode images larger than this many pixels per side in overlapping tiles (a quarter of the tile):
    # less VRAM for large outputs. Tiles leave faint seams, so keep them at least as large as the usual
    # output size; the VAE's own defaults (256 px on Qwen-Image) visibly grid a 1024x1024 image.
    vae_tile_size: int | None = Field(None, ge=64)
    hf_token: str | None = None  # overrides the top-level hf_token for this model
    # Single-file transformer replacing the repo's: a quantized GGUF (diffusers dequantizes it on the fly) or a
    # safetensors checkpoint, as a local path or a https://huggingface.co/<repo>/blob/main/<file> URL. The rest of
    # the pipeline, and the transformer's config, still come from `model`.
    transformer_file: str | None = None
    loras: list[LoraConfig] = Field(default_factory=list)
    # Extra kwargs passed to every pipeline call (num_inference_steps, guidance_scale, ...).
    defaults: dict[str, float | int] = Field(default_factory=dict)
    # Pipelines whose text2image call takes `image` (Qwen-Image 2.x, FLUX Kontext...) edit from reference
    # images instead of img2img / inpaint. They have no mask input: one more reference image, numbered
    # {mask}, shows image 1 with the editable area highlighted in red, and the prompt is rewritten with this.
    mask_prompt: str = DEFAULT_MASK_PROMPT
    # Prompt used by /v1/images/variations, which carries none.
    variation_prompt: str = DEFAULT_VARIATION_PROMPT
    # Template around {prompt} for background=transparent; the request is rejected when it is not set.
    transparent_prompt: str | None = None
    # Pipelines with a prefix KV cache (`use_kv_cache`, Qwen-Image 2.x): when a call runs out of GPU memory
    # with it, run it again without (slower, much lighter) before answering insufficient_gpu_memory.
    # To never use the cache, set `use_kv_cache: 0` in `defaults` instead.
    kv_cache_fallback: bool = True

    @model_validator(mode="after")
    def _placement_is_usable(self):
        if not self.placement:
            return self
        if self.device == "cpu":
            raise ValueError("placement spreads a model over GPUs: it needs device cuda or auto")
        if self.enable_cpu_offload:
            raise ValueError("placement and enable_cpu_offload are exclusive")
        for component, max_memory in self.placement.items():
            if max_memory != "offload" and not any(d != "cpu" for d in max_memory):
                raise ValueError(f"placement.{component} needs at least one GPU index")
        return self


class AppConfig(BaseModel):
    # Optional. Env HF_TOKEN is used when neither this nor the model's hf_token is set.
    hf_token: str | None = None
    default_model: str
    models: dict[str, ModelConfig]
    # Most models kept in memory at once; loading another unloads the least recently used first. None keeps
    # every model loaded, which only works when they all fit together.
    max_loaded_models: int | None = Field(None, ge=1)

    @model_validator(mode="after")
    def _default_exists(self):
        if self.default_model not in self.models:
            raise ValueError(f"default_model '{self.default_model}' is not declared in models")
        for m in self.models.values():
            if m.hf_token is None:
                m.hf_token = self.hf_token
        return self


def load_config(path: str | os.PathLike | None = None) -> AppConfig:
    path = path or os.environ.get("IMAGES_API_CONFIG", "config.yaml")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: copy config.example.yaml to config.yaml or set IMAGES_API_CONFIG")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return AppConfig.model_validate(data)
