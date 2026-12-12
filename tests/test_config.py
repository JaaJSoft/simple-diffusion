import pytest
from pydantic import ValidationError

from app.config import AppConfig, load_config

MINIMAL = "default_model: a\nmodels:\n  a:\n    model: some/repo\n"


def test_load_minimal_yaml(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(MINIMAL)
    cfg = load_config(p)
    m = cfg.models["a"]
    assert cfg.default_model == "a" and m.model == "some/repo"
    assert m.device == "auto" and m.dtype == "auto" and m.loras == [] and m.defaults == {}


def test_env_var_path(tmp_path, monkeypatch):
    p = tmp_path / "x.yaml"
    p.write_text(MINIMAL)
    monkeypatch.setenv("IMAGES_API_CONFIG", str(p))
    assert load_config().default_model == "a"


def test_default_model_must_exist():
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"default_model": "zz", "models": {"a": {"model": "r"}}})


def test_lora_and_defaults():
    cfg = AppConfig.model_validate({
        "default_model": "a",
        "models": {"a": {"model": "r", "device": "cuda", "dtype": "bfloat16",
                         "loras": [{"repo": "x/y", "weight_name": "w.safetensors", "scale": 0.5}],
                         "defaults": {"num_inference_steps": 4, "guidance_scale": 0.0}}},
    })
    assert cfg.models["a"].loras[0].scale == 0.5 and cfg.models["a"].defaults["num_inference_steps"] == 4


def test_hf_token_from_yaml_propagates_to_models():
    cfg = AppConfig.model_validate({
        "hf_token": "hf_global", "default_model": "a",
        "models": {"a": {"model": "r"}, "b": {"model": "r2", "hf_token": "hf_b"}},
    })
    assert cfg.models["a"].hf_token == "hf_global"
    assert cfg.models["b"].hf_token == "hf_b"


def test_hf_token_absent_is_none():
    cfg = AppConfig.model_validate({"default_model": "a", "models": {"a": {"model": "r"}}})
    assert cfg.hf_token is None and cfg.models["a"].hf_token is None


def test_missing_config_file_names_the_example(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("IMAGES_API_CONFIG", raising=False)
    with pytest.raises(FileNotFoundError, match="config.example.yaml"):
        load_config()


def _model(**fields):
    return AppConfig.model_validate({"default_model": "a", "models": {"a": {"model": "r", **fields}}}).models["a"]


def test_placement_parses_gpu_indexes_and_cpu():
    m = _model(device="cuda", placement={"transformer": {0: "9GiB", 1: "6GiB"}, "text_encoder": {1: "5GiB", "cpu": "64GiB"}})
    assert m.placement["transformer"] == {0: "9GiB", 1: "6GiB"}
    assert m.placement["text_encoder"] == {1: "5GiB", "cpu": "64GiB"}


@pytest.mark.parametrize("fields", [
    {"device": "cpu", "placement": {"transformer": {0: "1GiB"}}},
    {"enable_cpu_offload": True, "placement": {"transformer": {0: "1GiB"}}},
    {"placement": {"text_encoder": {"cpu": "64GiB"}}},
])
def test_placement_rejects_unusable_setups(fields):
    with pytest.raises(ValidationError):
        _model(**fields)


def test_prompt_templates_have_defaults():
    m = _model()
    assert "{prompt}" in m.mask_prompt and "{mask}" in m.mask_prompt
    assert m.variation_prompt and m.transparent_prompt is None and m.vae_tile_size is None



def test_max_loaded_models_and_transformer_file():
    cfg = AppConfig.model_validate({"default_model": "a", "max_loaded_models": 1,
                                    "models": {"a": {"model": "r", "transformer_file": "t.gguf"}}})
    assert cfg.max_loaded_models == 1 and cfg.models["a"].transformer_file == "t.gguf"
    assert AppConfig.model_validate({"default_model": "a", "models": {"a": {"model": "r"}}}).max_loaded_models is None
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"default_model": "a", "max_loaded_models": 0, "models": {"a": {"model": "r"}}})
