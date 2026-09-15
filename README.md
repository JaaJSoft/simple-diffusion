# simple-diffusion

OpenAI-compatible image generation and edit API backed by local diffusers pipelines.
Any OpenAI client works by pointing `base_url` at this server.

Endpoints:

- `GET /v1/models` and `GET /v1/models/{id}` list the configured models. Besides the OpenAI fields they report `repo`, `device`, `dtype` and `loaded` (whether the weights are in memory).
- `POST /v1/images/generations` text to image (JSON body).
- `POST /v1/images/edits` image to image, or inpainting when a `mask` is sent (multipart form).

## Setup

Pick exactly one torch build with an extra:

```bash
uv sync --extra cpu      # CPU only (Windows, Linux, macOS)
uv sync --extra cu130    # NVIDIA, CUDA 13.0 wheels (Windows, Linux)
uv sync --extra rocm     # AMD, ROCm 7.2 wheels (Linux x86_64 only)

export HF_TOKEN=hf_...        # only for gated repos (FLUX.1-dev, private LoRAs); or set hf_token in config.yaml
uv run --extra cpu uvicorn main:app --host 0.0.0.0 --port 8000
```

The extras are declared as conflicting: passing two of them fails on purpose. Passing none installs
torch from PyPI (a transitive dependency of accelerate) without torchvision, so always pass one.
Other CUDA versions exist on the PyTorch index (`cu126`, `cu132`): copy the `cu130` blocks in `pyproject.toml` and change the index URL.

Models are downloaded on first use and kept in memory. Requests are queued: one generation runs at a time.

## Docker

```bash
cp config.example.yaml config.yaml          # fill hf_token if you use gated repos
docker compose up --build                   # CPU image
TORCH_EXTRA=cu130 docker compose up --build # NVIDIA
TORCH_EXTRA=rocm docker compose up --build  # AMD, Linux host
```

`compose.yaml` mounts your `config.yaml` over `/app/config.yaml` and keeps downloaded weights in the
`hf-cache` volume. Uncomment the GPU block matching your card. Without compose:

```bash
docker build --build-arg TORCH_EXTRA=cpu -t simple-diffusion .
docker run -p 8000:8000 -v ./config.yaml:/app/config.yaml:ro -v hf-cache:/data/hf simple-diffusion
```

The image runs standalone on `config.example.yaml` when nothing is mounted.

## Configuration (`config.yaml`)

`config.yaml` is gitignored (it may hold your token). Copy `config.example.yaml` to start.
Override the path with `IMAGES_API_CONFIG=/path/to/config.yaml`.

```yaml
hf_token: hf_xxx                   # optional, falls back to env HF_TOKEN; keep the file private if set
default_model: sd-turbo            # used when the request has no "model"
models:
  sd-turbo:
    model: stabilityai/sd-turbo    # HF repo id or local path
    device: auto                   # cpu | cuda | auto
    dtype: auto                    # auto | float32 | float16 | bfloat16
    enable_cpu_offload: false      # diffusers enable_model_cpu_offload(), cuda only
    hf_token: hf_yyy               # optional, overrides the top-level token for this model
    loras:                         # optional, applied in order
      - repo: some/lora-repo
        weight_name: lora.safetensors
        scale: 1.0
    defaults:                      # extra kwargs for every pipeline call
      num_inference_steps: 4
      guidance_scale: 0.0
```

Device notes:

- `auto` picks `cuda` when torch sees a GPU, else `cpu`.
- ROCm builds of torch expose AMD GPUs as `cuda`, so `device: cuda` works there too.
- `dtype: auto` is float16 on GPU and float32 on CPU.
- `defaults` accepts any keyword of the underlying pipeline, for example `strength` for img2img.

## Usage

```bash
curl http://127.0.0.1:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a red bicycle on a beach", "size": "512x512"}'

curl http://127.0.0.1:8000/v1/images/edits \
  -F prompt="make the sky purple" \
  -F image=@input.png \
  -F mask=@mask.png            # optional; transparent pixels = area to repaint
```

With the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
img = client.images.generate(model="sd-turbo", prompt="a cat astronaut", size="512x512")
print(img.data[0].b64_json[:40])
```

Images are always returned as `b64_json` (`response_format: url` is rejected).
Extra request field: `seed` (int) for reproducible outputs.

Errors follow the OpenAI shape:

```json
{"error": {"message": "The model 'x' does not exist", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}
```

## Tests

```bash
uv run pytest
```

Tests use a fake pipeline: no model is downloaded.
