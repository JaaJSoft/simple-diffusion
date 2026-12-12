# simple-diffusion

OpenAI-compatible image generation and edit API backed by local diffusers pipelines.
Any OpenAI client works by pointing `base_url` at this server.

Endpoints:

- `GET /v1/models` and `GET /v1/models/{id}` list the configured models. Besides the OpenAI fields they report `repo`, `device`, `dtype` and `loaded` (whether the weights are in memory).
- `POST /v1/images/generations` text to image (JSON body).
- `POST /v1/images/edits` edit one or several images, optionally with a `mask` (multipart form).
- `POST /v1/images/variations` variations of one image (multipart form, no prompt).

Two kinds of models are served:

- **Classic pipelines** (Stable Diffusion, SDXL, FLUX.1...): edits run as img2img, or inpainting
  when a mask is sent. One input image.
- **Unified pipelines**, whose text-to-image call also takes reference images (Qwen-Image 2.x, FLUX
  Kontext): edits pass every uploaded image as a reference (Qwen-Image 2.1 takes up to 10), keep their
  alpha channel, and can return transparent images. They have no mask input, so a mask becomes one more
  reference image: the first image with the area to change highlighted in red, named in the prompt.

The kind is detected from the pipeline itself, nothing to configure.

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

### Models larger than one GPU

`placement` spreads the components of a pipeline over several GPUs and RAM, with the most memory each
may take per device. Components not listed go whole on `device`. Layers placed on `cpu` stay in RAM and
are copied to the first GPU of their map each time the component runs: fine for a text encoder, which
runs once per request, slow for the transformer, which runs every step.

```yaml
  qwen-image:
    model: Qwen/Qwen-Image-2.1-Turbo
    device: cuda
    dtype: bfloat16
    vae_tile_size: 1024                  # decode larger images in tiles: needed for 2K on 16 GB cards
    placement:                           # two 16 GB GPUs for a 33 GB pipeline
      transformer: {0: 8GiB, 1: 7GiB}
      text_encoder: {1: 3GiB, cpu: 64GiB}
      vae: {1: 2GiB}
    transparent_prompt: "This is an RGBA image with transparency. {prompt}. The image has alpha channel and the background is transparent."
```

`vae_tile_size` decodes outputs larger than that many pixels per side in overlapping tiles. Tiles leave faint
seams: keep them as large as memory allows (the Qwen-Image VAE's 256 px default grids a 1024x1024 image).

Leave a few GiB free on each GPU for activations: an edit with reference images needs more than a plain
generation (each reference adds tokens), and so does a large output. Pipelines with a prefix KV cache
(Qwen-Image 2.x, `use_kv_cache`) keep the keys and values of every reference for all blocks, several GiB
for a few references: when a call runs out of memory with it, the server runs it again without it, which
is 2-3x slower but much lighter (`kv_cache_fallback: false` turns the retry off; `defaults: {use_kv_cache: 0}`
never uses the cache, which saves the failed first attempt when edits never fit with it). A request that still does not fit gets a 400 `insufficient_gpu_memory`
and the server keeps serving.

### Quantized transformers and several large models

`transformer_file` swaps the repo's transformer for a single file, such as a GGUF quantization, while the
rest of the pipeline and the transformer's config still come from `model`. diffusers dequantizes GGUF
weights layer by layer during the forward pass, on any CUDA GPU. Formats that need specific hardware
(FP8 before Ada, NVFP4 before Blackwell) bring nothing on older cards.

```yaml
max_loaded_models: 1                     # top level: unload the least recently used model before loading another
models:
  qwen-image-q8:
    model: Qwen/Qwen-Image-2.1-Turbo
    transformer_file: https://huggingface.co/abenzerps/Qwen-Image-2.1-Turbo-Quantized/blob/main/qwen-image-2.1-turbo-Q8_0.gguf
    device: cuda
    dtype: bfloat16                      # compute dtype of the dequantized layers
```

A placement entry can also be `offload`: the component lives in RAM, moves whole to `device` when it runs,
and goes back to RAM when another `offload` component starts. On one 16 GB card the Q8_0 transformer (7.7 GB)
fits, but decoding a 1024x1024 image takes the VAE another 6.3 GB on top of it; with both in `offload`, each
one gets the GPU in turn:

```yaml
    placement:
      transformer: offload
      vae: offload
      text_encoder: {0: 2500MiB, cpu: 64GiB}
```

That costs about 8 s of transfers per image (34 s per 1024x1024 generation on an RTX A4000, against 25 s
with the transformer resident) and leaves room for the KV cache in edits (peak 8.8 GiB for a generation,
13.7 GiB for a 2-reference edit, instead of 15.2 GiB for anything).

Without `max_loaded_models`, every model ever requested stays in memory. Loading and unloading wait for
the running request.

### Prompt templates

- `transparent_prompt`: wraps `{prompt}` when a request asks for `background: transparent`. Without it,
  such requests are rejected with `unsupported_background`.
- `mask_prompt`: wraps `{prompt}` for a masked edit on a unified pipeline; `{mask}` is the number of the
  highlighted reference image. The default suits Qwen-Image 2.1.
- `variation_prompt`: the prompt used by `/v1/images/variations`.

## Usage

```bash
curl http://127.0.0.1:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{"prompt": "a red bicycle on a beach", "size": "512x512"}'

curl http://127.0.0.1:8000/v1/images/edits \
  -F prompt="make the sky purple" \
  -F image=@input.png \
  -F mask=@mask.png            # optional; transparent pixels = area to repaint

curl http://127.0.0.1:8000/v1/images/edits \
  -F model=qwen-image \
  -F prompt="put the dragon from image 2 on the sign of image 1" \
  -F "image[]=@sign.png" -F "image[]=@dragon.png"

curl http://127.0.0.1:8000/v1/images/variations -F model=qwen-image -F image=@input.png -F n=2
```

With the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
img = client.images.generate(model="sd-turbo", prompt="a cat astronaut", size="512x512")
print(img.data[0].b64_json[:40])

sticker = client.images.generate(model="qwen-image", prompt="a dragon sticker", background="transparent",
                                 output_format="webp")
edited = client.images.edit(model="qwen-image", image=[open("a.png", "rb"), open("b.png", "rb")],
                            prompt="put the dragon from image 2 on the sign of image 1")
```

Images are always returned as `b64_json` (`response_format: url` is rejected).
Supported gpt-image fields:

- `size`: `WxH` (multiples of 8) or `auto`, which lets the model pick (edits: the input's aspect ratio).
- `background`: `auto`, `opaque` (alpha flattened onto white) or `transparent` (needs `transparent_prompt`).
- `output_format`: `png`, `jpeg` or `webp`; `output_compression` (0-100) is the jpeg / webp quality.

Responses also carry `size`, `output_format` and `background` (`transparent` when the image has
see-through pixels). Fields such as `quality` or `moderation` are accepted and ignored.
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
