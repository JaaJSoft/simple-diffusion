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


class ModelConfig(BaseModel):
    model: str
    # "auto" picks cuda when torch sees a GPU (ROCm builds also report "cuda"), else cpu.
    device: Literal["cpu", "cuda", "auto"] = "auto"
    # "auto" picks float16 on cuda and float32 on cpu.
    dtype: Literal["auto", "float32", "float16", "bfloat16"] = "auto"
    enable_cpu_offload: bool = False
    hf_token: str | None = None  # overrides the top-level hf_token for this model
    loras: list[LoraConfig] = Field(default_factory=list)
    # Extra kwargs passed to every pipeline call (num_inference_steps, guidance_scale, ...).
    defaults: dict[str, float | int] = Field(default_factory=dict)


class AppConfig(BaseModel):
    # Optional. Env HF_TOKEN is used when neither this nor the model's hf_token is set.
    hf_token: str | None = None
    default_model: str
    models: dict[str, ModelConfig]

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
