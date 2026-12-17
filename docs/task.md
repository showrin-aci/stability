# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Branch context

`feat/self-hosted-sdxl` is an **orphan branch** (no shared history with `main`). It holds only a standalone SDXL 1.0 image-generation microservice. 
## Commands

```bash
# Docker (needs an NVIDIA GPU host with the container toolkit)
cp .env.example .env          # set SDXL_API_TOKEN
docker compose up -d --build

# Native Python
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu124 torch   # install torch from the CUDA index first
pip install -r requirements.txt
export SDXL_API_TOKEN=change-me
uvicorn server:app --host 0.0.0.0 --port 8009 --workers 1

# Smoke test
curl -fsS http://localhost:8009/health
```

There is no test suite, linter config or build step. Always run with `--workers 1`: each worker loads its own copy of the model into VRAM.

## Architecture

Everything is in `server.py`: one FastAPI app that **imitates parts of the Stability AI REST API**. The StyleGenAI backend on `main` can then point `STABILITY_API_HOST` at this service and keep its existing Stability client code. Request and response shapes are a compatibility contract with these callers in the main backend: `stability_service.py`, `production_render_service.py`, `image_generator.py`, `concept_render_agent.py` and `design_edit_agent.py`. Each endpoint's docstring names its callers. Do not change field names, form-vs-JSON encoding or response formats without checking those callers.

- **v2beta core** (`/v2beta/stable-image/generate/core`): multipart form in, raw image bytes out. Size comes from `aspect_ratio` via the `ASPECT_RATIOS` table of SDXL-native ~1 MP sizes. Steps and CFG are fixed to the env defaults.
- **v1 text-to-image**: JSON body in, JSON `{"artifacts":[{"base64",...}]}` out.
- **v1 image-to-image and masking**: multipart in. Prompts arrive as `text_prompts[i][text|weight]` form keys, parsed by `_parse_v1_form_prompts`. JSON artifacts out.
- **Prompt weights**: a negative `weight` routes that text to `negative_prompt`. Positive texts are joined with commas; no real weighting is applied.
- **img2img strength is inverted**: Stability's `image_strength` is how much of the input to keep. diffusers' `strength` is how much to change. The code converts with `1 - image_strength`, clamped to [0.05, 0.99].
- **Inpainting**: `MASK_IMAGE_BLACK` inverts the mask. The image and mask are resized to multiples of 64 (`_round_to_64`, clamped to 512–1536).

**Model lifecycle**: `lifespan` loads the pipeline once at startup. It uses the fp16-fixed VAE (`SDXL_VAE_ID`) and loads the `fp16` variant on GPU and MPS. The img2img and inpaint pipelines are built with `from_pipe`, so all three share the same weights. Device choice: CUDA, then MPS, then CPU (fp32, very slow). On CUDA with less than 11 GB of VRAM it uses `enable_model_cpu_offload()` instead of `.to("cuda")`. `/health` reports `"loading"` until the pipeline is ready. The Docker healthcheck allows a 180 s start period for this.

**Concurrency**: every inference call holds the global `threading.Lock` (`gpu_lock`), so generations run one at a time. Keep new pipeline calls inside `with gpu_lock, torch.inference_mode():`.

**Auth**: if `SDXL_API_TOKEN` is set, every endpoint except `/health` requires `Authorization: Bearer <token>`, checked in constant time with `hmac.compare_digest`. If it is empty, auth is off. The main backend sends this token as `STABILITYAI_API_KEY_1`.

**Seeds**: a missing seed, an empty seed or `0` means random (no generator). A CUDA generator is used only when the runtime device is CUDA.

## Configuration

Env vars (see `.env.example`): `SDXL_MODEL_ID`, `SDXL_VAE_ID`, `SDXL_API_TOKEN`, `SDXL_DEFAULT_STEPS`, `SDXL_DEFAULT_CFG`, `SDXL_PORT` (host port only; the container always listens on 8009), `LOG_LEVEL`. In Docker, model weights are cached in the `hf_cache` volume.

## Behavioral guidelines

These guidelines bias toward caution over speed. For trivial tasks, use judgment.

### 1. Think before coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

### 2. Simplicity first

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

### 3. Surgical changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: every changed line should trace directly to the user's request.

### 4. Goal-driven execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.
