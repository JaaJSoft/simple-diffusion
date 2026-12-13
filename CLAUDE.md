# Claude Code Instructions

## Commands

```bash
# Setup - exactly one torch extra: cpu | cu130 | rocm (see pyproject.toml)
uv sync --extra cpu
cp config.example.yaml config.yaml          # then fill hf_token if a gated repo is used

# Run (never :8000 in agent sessions - the user's own server may hold it; pick a free port)
uv run --extra cpu uvicorn main:app --port $port

# Tests (fake pipelines, no model download)
uv run --extra cpu pytest
uv run --extra cpu pytest tests/test_api.py -k edits

# Docker
docker build --build-arg TORCH_EXTRA=cpu -t simple-diffusion .
docker compose up --build
```

## What this is

An OpenAI-compatible Images API (`/v1/images/generations`, `/v1/images/edits`, `/v1/images/variations`, `/v1/models`) over local
diffusers pipelines. Models are declared in `config.yaml`, loaded lazily on first use, and kept in memory.
One generation runs at a time (`ModelRegistry.lock`); requests queue, none is rejected.

## Module Map

| Module | File | Purpose |
|---|---|---|
| `config` | `app/config.py` | Pydantic models for `config.yaml`, `load_config` (path from arg, env `IMAGES_API_CONFIG`, else `config.yaml`) |
| `schemas` | `app/schemas.py` | OpenAI request / response models, `parse_size` |
| `registry` | `app/registry.py` | `ModelRegistry`: lazy load + cache, `default_loader` (diffusers + LoRAs), `place_components` (multi-GPU / RAM `placement` through accelerate), `default_deriver` (img2img / inpaint via `from_pipe`), device / dtype resolution |
| `images` | `app/images.py` | `ImageService`: request -> pipeline kwargs -> encoded image (png / jpeg / webp, background handling); classic vs unified edit paths; mask conversion and highlighting; drops `defaults` the pipeline does not accept |
| `routes` | `app/routes.py` | FastAPI router; `edits` and `variations` parse the multipart form by hand (`image` and `image[]`) |
| `errors` | `app/errors.py` | `ApiError` / `ModelNotFound` rendered as OpenAI error bodies |
| `factory` | `app/factory.py` | `create_app(config, registry)` and the exception handlers; importing it reads nothing |
| `main` | `main.py` | `app = create_app()` for uvicorn only - importing it reads `config.yaml`, so tests import `app.factory` instead |

Issue titles use the module names capitalized (`Registry: ...`, `Routes: ...`), or `Build` for tooling, Docker and CI.

## Invariants worth knowing

- **Only `b64_json`.** `response_format: url` is rejected on purpose - no file storage, no served files.
- **HF token** comes from `config.yaml` (`hf_token`, top level or per model) with env `HF_TOKEN` as fallback. Never hardcode one, never commit `config.yaml` (gitignored; `config.example.yaml` is the tracked template).
- **`device: cuda` covers ROCm** - torch's ROCm builds expose AMD GPUs as `cuda`. `auto` picks cuda when available.
- **`defaults` are filtered** against the pipeline's `__call__` signature, so an entry such as `strength` (img2img only) is safe to declare once per model.
- **Masks** follow OpenAI semantics (transparent = area to repaint) and are converted to diffusers' white-means-edit in `to_inpaint_mask`.
- **Unified pipelines** are detected by an explicit `image` parameter on the text2image `__call__` (`edits_natively`): they take every uploaded image as a reference and are never derived. They have no mask input: `highlight_mask` sends the first image with the editable area tinted red as one more reference. A plain black and white mask is read as an alpha matte by Qwen-Image 2.1 and ruins the output: do not go back to it.
- **Pipelines run under `torch.inference_mode()`** in `ImageService._run`. Diffusers' `__call__` already disables grad, but anything run outside it (e.g. `encode_prompt`) would otherwise keep every activation and every weight streamed in from RAM by `placement`, and run out of VRAM.
- **Out of GPU memory**, `ImageService._call` returns None and releases the memory outside the `except` block (inside it, the traceback keeps the failed call's tensors alive and every later request runs out of memory too). `_run` then retries with `use_kv_cache=False` when the pipeline takes it, before answering 400 `insufficient_gpu_memory`.
- **`placement` goes through `accelerate.dispatch_model(..., force_hooks=True)`** for every torch module of the pipeline, listed or not: the hooks move inputs between GPUs, so a component that fits on one device still needs them.
- **Tests never download**: `ModelRegistry(config, loader=..., deriver=...)` takes fakes (see `tests/conftest.py`). A real end-to-end check uses `hf-internal-testing/tiny-stable-diffusion-torch` (the `tiny` entry in `config.example.yaml`).
- The multipart `edits` route reads `request.form()` directly because OpenAI SDKs send the file as `image` or `image[]`; do not replace it with `File(...)` parameters.

## Workflow

### Git

- Committing on your own initiative (without being asked) is fine, as long as the current branch is not `main`.
- **Forbidden: commit to `main`.** The branch is protected - no direct commits ever, even if explicitly requested. If we're on `main` and a commit is warranted, create a feature branch first (`type/short-subject`, e.g. `feat/model-unload`) and commit there. **Committing to any other branch has no restrictions.**
- Git worktrees are allowed - use one when isolating work from the current workspace is useful. Otherwise work directly on the current branch (creating a feature branch when the current branch is `main`, per the rule above).
- **Stay on the current branch and PR for the whole conversation.** Once a branch has an open PR, every follow-up in the same chat is an iteration on that PR: commit to the same branch, push, and update the existing PR body. Never open a second PR, switch branches, or start a new feature branch on your own initiative - only when the user explicitly asks for a separate PR. A follow-up that looks like "a different topic" is still the user's call, not yours.
- Never mention "Claude", "Claude Code", "CLAUDE.md", or any AI/assistant attribution in commit messages, commit titles, PR titles, or PR descriptions. Commits and PRs must read as if a human wrote them. This includes the trailing "Generated with Claude Code" footer and the "Co-Authored-By: Claude" trailer - omit both. References to project rules cite the rule itself ("per the no-logic-change refactor contract"), not the file ("per CLAUDE.md").
- All commit messages **and** PR titles follow Conventional Commits `type(scope): subject` (e.g. `feat(registry): unload idle models`, `fix(routes): accept image[] from the node sdk`). Allowed types: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `style`, `build`, `ci`, `revert`. Subject is lowercase, imperative mood, no trailing period. Scope is a module name from the map above or `build`.

### Typography

Never use an em-dash or an en-dash in any text: replies, commit messages, PR descriptions, comments, docstrings, docs. Use the regular hyphen `-`, parentheses or a colon instead.

### Issues

Issues use GitHub's native **issue type** field, not a label. Conventional Commits stay on commits and PR titles - an issue title never carries a `type(scope):` prefix.

- **Type** (mandatory, one of three): `Bug` for something that behaves differently from what it should, `Feature` for a capability that doesn't exist yet, `Task` for everything else - refactor, perf, chore, docs, test, build, ci. Set it with `gh issue edit <n> --type Bug`; the templates in `.github/ISSUE_TEMPLATE/` set it automatically for issues opened from the web UI.
- **Title**: `Module: Description`, e.g. `Registry: Unload models idle for more than N minutes`, `Routes: The edits endpoint drops the second image`. The prefix is the module name capitalized (`Build` for tooling, Docker, CI); the description is a sentence, capitalized, no trailing period.
- **One module in the title - the main one.** Secondary modules go in `module:*` labels, never in the prefix.
- **Labels**: one `module:*` per module actually touched. No `type:*` labels - the type field carries that.
- Opening an issue from the CLI bypasses the template's prompts, so pass everything by hand: `gh issue create --type Feature --title "Registry: Unload idle models" --label module:registry --body "..."`. `gh issue create --template Feature` only seeds the body; it still needs `--type`, `--title` and `--label`.

### PR Descriptions

PR descriptions follow the structure of `.github/PULL_REQUEST_TEMPLATE.md` (Summary / Changes / Testing / Notes). GitHub only pre-fills that template when no body is provided, and `gh pr create --body` bypasses it - so when writing a body, reproduce the structure manually. Rules:

- Write for a human reviewer and for whoever reads the PR in a year. Explain intent and impact; never paraphrase the diff line by line - the diff is right below.
- `Summary` is mandatory: 2-5 sentences, outcome first, approach only if non-obvious.
- Every other section is optional - **delete** sections that don't apply, never leave empty headings or "N/A". Small PRs often need only `Summary` and `Testing`.
- `Changes` lists only what a reviewer needs to navigate the diff. Omit mechanical fallout (renames, import updates, generated files, "updated tests accordingly") and process narration.
- `Testing` is factual: suites run with results, what new regression tests pin down, manual checks performed (e.g. a real generation against the `tiny` model). No checklists, no checkmark theater.
- `Notes` only when there is real content: breaking changes, known limitations, deliberate follow-ups, review focus areas.
- The PR is the project's public face: no internal tooling details, no self-congratulation, and (per the attribution rule above) nothing that reads as machine-generated.

### Backward Compatibility

By default, do not preserve backward compatibility. In doubt, ask the user.

Rationale: request fields, config keys and response shapes are not semver'd - no caller outside this project depends on stable contracts, except the OpenAI Images API surface itself, which clients rely on. Shipping a breaking change (renamed config key, stricter validation, removed extension field) is the right call if it simplifies the code: update all call sites and remove the old path - no aliases, shims, deprecated parameters or dual code paths kept "just in case". Preserve compatibility only when:

- The change would break the OpenAI-shaped request or response contract that off-the-shelf clients depend on.
- A production deployment actively depends on the old config key or behavior.
- You're explicitly unsure whether a caller exists - ask the user before breaking it.

### Refactoring & Optimization

Before any refactor or optimization, verify that at least one test covers the code being touched. If no test exists, **write the test first** (it must pass against the current code), then start the refactor. The test acts as a safety net to guarantee the behavior is preserved.

### Bug Fixes

Every bug fix ships with a regression test. Write the test alongside the fix and **verify it fails against the buggy code** (e.g. by stashing the fix, running the test, then re-applying), so you have evidence the test actually pins the bug down rather than accidentally passing for unrelated reasons. Without this proof the test is decorative: a future regression of the same bug would slip through CI.

### Code Comments

Comment only when it helps someone understand the code when re-reading it cold in 6 months - never to explain the change to the PR reviewer. "Now uses X", "moved from Y", "replaces the old Z", justifications of why the change is correct: that context belongs in the commit message and PR description, and becomes noise the moment the PR merges. Prefer making the code self-explanatory through names over adding a comment; a comment that paraphrases what the code already says is noise to delete. The comments worth writing state what the code cannot: an invariant, a non-obvious constraint, a gotcha, why the seemingly simpler approach doesn't work.

## Testing

- Tests live in the `tests/` package, one `test_<module>.py` per module of the map, plus `test_api.py` for HTTP-level checks through `TestClient`. Files follow `test_*.py` (never `tests_*.py`).
- Shared fakes and fixtures live in `tests/conftest.py`: `FakePipeline` records every kwarg it receives and returns solid images sized from `width` / `height` (or the input image); `FakeLoader` records loaded repos; `fake_deriver` tags the pipeline kind. Assert on `pipe.calls[...]` to check what reached diffusers.
- A test must never download a model or touch the network. Anything that needs the real loader is a manual check, not a test.
- CI (`.github/workflows/tests.yml`) runs the suite with the `cpu` extra on every push and PR; the Docker workflow builds the image and smoke-tests `/v1/models`.

## Conventions

### Prefer the standard library over hand-rolled collection plumbing

We target Python 3.14, so reach for a stdlib primitive before writing manual loops over lists/sets: `itertools.batched` (chunking), `itertools.pairwise` (adjacent pairs), `itertools.chain.from_iterable` (flattening), `collections.Counter` (counting), `collections.defaultdict` (grouping), `dict.fromkeys` (order-preserving dedup), plus `math.prod` / `itertools.accumulate` / `statistics`.

Favour clarity, not cleverness: leave a loop explicit when it carries per-iteration side effects, and mind the Refactoring & Optimization rule (a test must cover the code first; the swap must preserve behavior). `itertools.batched` yields **tuples** and wants an explicit `strict=`.

### Multi-type except clauses - unparenthesized is the house style (PEP 758)

We target Python 3.14, where `except ValueError, TypeError:` is valid without parentheses (as long as there is no `as` capture). Use that form; parentheses stay mandatory with `as`. If it raises `SyntaxError` at import, the interpreter is older than 3.14: fix the environment, not the code.

### Diffusers specifics

- Load through `AutoPipelineForText2Image` and derive the other two with `from_pipe` so the three pipelines share weights. Never load a second copy of a model for edits.
- Everything that talks to torch or diffusers is imported lazily inside `default_loader` / `default_deriver`, so importing the app stays cheap and tests stay independent of the installed torch build.
- Pass a CPU `torch.Generator` for seeds: it is valid for every device and keeps outputs reproducible across machines.
