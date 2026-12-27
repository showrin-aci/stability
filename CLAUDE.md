# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Docker (NVIDIA GPU host with the container toolkit)
cp .env.example .env          # set SDXL_API_TOKEN; the server refuses to start without it
docker compose up -d --build

# Native Python
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch   # first; Blackwell GPUs need cu128
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8009 --workers 1

# End-to-end smoke test (health, auth, v2beta, v1)
HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 SDXL_API_TOKEN=test-secret \
  .venv/bin/python benchmarks/smoke_test.py

# Batching, /batch error isolation and /metrics
HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 SDXL_API_TOKEN=bench-token \
  .venv/bin/python benchmarks/bench_batching.py
```

There is no unit test suite, linter or build step. The smoke test runs the app in-process through `TestClient`, so it needs no running server, but it does load the real model and needs a CUDA GPU. The scripts in `benchmarks/` are standalone; run one directly to exercise one area. Their images and logs go to the gitignored `benchmarks/outputs/` and `benchmarks/logs/`; `benchmarks/results.csv` is the tracked record of results.

Always use `--workers 1`: each worker loads its own copy of the model into VRAM, and the queue is in-process.

Triton stack: `docker compose -f docker-compose.triton.yml up -d --build`, then `benchmarks/smoke_triton.py` against the running API.

## Architecture

The whole service is `server.py`, a FastAPI app that imitates parts of the Stability AI REST API so that the separate StyleGenAI backend can point `STABILITY_API_HOST` at it and keep its existing client code.

**The API is a compatibility contract.** Do not change field names, form-vs-JSON encoding or response formats on the Stability endpoints without checking the callers named in each endpoint's docstring; they live in the StyleGenAI repo.

- `/v2beta/stable-image/generate/core`: multipart form in, raw image bytes out. Size comes from `ASPECT_RATIOS`; steps and CFG are fixed to the env defaults.
- `/v1/generation/{engine_id}/text-to-image`: JSON in, base64 PNG `artifacts` out. `engine_id` does not select a model. Dimensions are clamped to 512–1536 and rounded to multiples of 64. Negative-weight prompts become the negative prompt; other weight values are ignored.
- `/batch`: not a Stability endpoint. Returns per-item results, so an invalid item does not fail the request, but a 499 or 503 on any item does.
- `/health` and `/metrics` are unauthenticated.

**Request flow:** endpoint → `_generate_images` → `_BatchScheduler.submit` → worker loop on the event loop → `_infer_batch_sync` in a thread → the caller's future resolves → Pillow encoding in another thread.

- Priority 0 (`/v2beta`, `/v1`) is dequeued before priority 1 (`/batch`). `/batch` submits in waves of `SDXL_MAX_BATCH_SIZE` so live traffic can get in between waves.
- Jobs share a GPU pass only if `shape_key` matches: width, height, steps, CFG and CLIP chunk count. Any new parameter that applies to the whole pipeline call must be added to `shape_key`, or jobs will silently run with the first job's value.
- `_infer_batch_sync` hands single jobs to `_infer_sync`, so inference changes usually need to be made in both. If a multi-job batch fails, each job is retried solo.
- Both paths give sample `i` its own generator seeded with `seed + i`; the responses report those seeds, so keep the two in step.
- `state.pending*` and `SDXL_MAX_QUEUE_DEPTH` count images, not requests. `submit` reserves slots before its first `await`.
- Scheduler queues and `state.pending*` are touched only on the event loop. Pipeline calls belong inside `with gpu_lock, torch.inference_mode():`, off the event loop.

**Triton backend (`SDXL_BACKEND=triton`, `docker-compose.triton.yml`):** the API process keeps auth, queueing and batching, and `_infer_batch_sync` sends each GPU pass to Triton over gRPC. `triton_models/sdxl/1/model.py` imports `server.py` and calls the same function in `local` mode, so there is one inference path. A new job field must be added to `_TRITON_JOB_FIELDS`. The compute cap comes from NVIDIA MPS, not Triton, and protects only models on the same MPS server.

**Long prompts:** `_encode_long_prompt_batch` splits prompts into 75-token chunks for both CLIP encoders and passes embeddings to the pipeline. Passing raw prompt strings instead would bring back 77-token truncation.

**Model lifecycle:** `lifespan` starts `_load_pipeline` in a background thread, so the port opens before the model is ready. `/health` returns 503 while loading, 200 when ready and 500 on a load error. On CUDA the order is device placement (CPU offload under 11 GB VRAM), QKV fusion, channels_last and VAE tiling/slicing, quantization, then `torch.compile` and its warm-up. Quantization and compile are skipped off CUDA.

**FP8 + compile (the default):** only the UNet's repeated transformer blocks are compiled, with `dynamic=True`, so new resolutions, batch sizes and prompt lengths do not recompile. Compiling the whole UNet is faster solo (1.41 s against 2.16 s) but takes minutes per graph on a cold cache. Uncompiled W8A8 layers are very slow, so `_unet_large_linear_filter` must quantize only layers inside those blocks. Compile needs `gcc` at runtime, which is why the Dockerfile installs `g++`.

**Seeds:** a missing, empty, `0` or negative seed means random. Responses report random seeds as `0`.

## Configuration

Settings are env vars read once when `server.py` is imported; the readme has the full table. `.env` is loaded before `torch` is imported so that `CUDA_VISIBLE_DEVICES` takes effect, and it never overrides variables that are already set. Keep that import order.

In Docker, the host GPU is chosen by `device_ids` in `docker-compose.yml` (currently GPU 1), not by `CUDA_VISIBLE_DEVICES`, which compose sets to `0` inside the container. `SDXL_PORT` changes only the host port.

## Docs

`docs/architecture.md` has the diagrams and design decisions; `docs/knowledge.md` has the ML theory and experiment analysis. `docs/task.md` is an earlier CLAUDE.md for this service and is out of date: it describes img2img and inpainting endpoints that no longer exist, optional auth, and the cu124 torch index.

`paper_bundle/` (untracked) is the generated technical-report bundle: LaTeX sources, built PDFs and the benchmark/sample images they embed. It is an output, not something to edit by hand.

`.gitignore` drops all generated images except `docs/assets/*.jpg`, which is the one image path kept in git (the readme and docs reference it). Put any new committed image there.
