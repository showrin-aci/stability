# Self-Hosted SDXL Image Generation Microservice

A standalone, low-VRAM **SDXL text-to-image microservice** built with FastAPI and Diffusers that acts as a drop-in replacement for the Stability AI REST API.

Point your StyleGenAI backend's `STABILITY_API_HOST` at this service to replace paid Stability AI cloud calls (~\$0.03/image) with **\$0 marginal-cost** local GPU inference — using **`5.02 GB` peak VRAM** and **`2.36 s`** end-to-end latency on an NVIDIA RTX PRO 6000 Blackwell GPU.

### Highlights
- **Drop-in Stability AI contract** for text-to-image + bulk batching:
  - `POST /v2beta/stable-image/generate/core` — multipart form in → raw JPEG/PNG/WebP bytes out (trend images & core renders)
  - `POST /v1/generation/{engine_id}/text-to-image` — JSON in → `{"artifacts": [{"base64": "..."}]}` out (concept renders)
  - `POST /batch` — lower-priority multi-prompt JSON batch endpoint with per-item error isolation
  - `GET /health` — unauthenticated readiness probe (`503` while loading, `200` when ready, `500` on load error)
  - `GET /metrics` — Prometheus-compatible queue, inference, batch-size, encode-time, and VRAM metrics
- **Best free low-VRAM quality**: Defaults to `SG161222/RealVisXL_V5.0` + `madebyollin/sdxl-vae-fp16-fix` with **DPM++ 2M Karras** (25 steps, CFG `6.0`).
- **50% less peak VRAM (INT8 or Blackwell FP8)**: `torchao` **FP8 W8A8 + regional `torch.compile`** (default: `5.06 GB` peak VRAM, `2.16 s` solo, **`1.37 s/img`** batched, compiled during startup, any resolution) or **INT8 Weight-Only** (`SDXL_QUANTIZATION=int8_weight_only`, `SDXL_COMPILE=false`: `5.02 GB`, `2.34 s`, zero warmup).
- **Priority queue, optional micro-batching & non-blocking I/O**: Runs at `SDXL_MAX_BATCH_SIZE=1` by default for lowest solo latency (`~2.2 s`) and zero batch-wait overhead (raise `SDXL_MAX_BATCH_SIZE` to `2` or `4` to coalesce concurrent shape-compatible requests within `SDXL_BATCH_WAIT_MS=25`), prioritizes live `/v2beta` and `/v1` traffic ahead of bulk `/batch` waves, isolates batch failures via solo fallback, and runs Pillow image encoding off the event loop.
- **No 77-token prompt truncation**: Built-in batched dual-CLIP encoder preserves 100+ token fashion prompts (lighting, framing, fabric weave) without extra packages.
- **Production guards**: Required fail-closed API key loaded from `.env` (`Authorization: Bearer <key>` or `X-API-Key: <key>`, verified with `hmac.compare_digest`), optional fail-loud `SDXL_REQUIRE_CUDA=true`, `--workers 1`, bounded async queue (`SDXL_MAX_QUEUE_DEPTH=16` images), disconnect check before GPU work, and non-blocking background startup.

---

## Architecture & Quantization Pipeline

![Self-Hosted SDXL Architecture & Low-VRAM Quantization Pipeline](docs/assets/architecture_pipeline.jpg)

Detailed Mermaid sequence diagrams and deep-dive theory are in [docs/architecture.md](docs/architecture.md) and [docs/knowledge.md](docs/knowledge.md).

---

## How to Run

### Option 1: Docker Compose (Recommended)
Requires an NVIDIA GPU host with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
cp .env.example .env          # set a strong SDXL_API_TOKEN (e.g. openssl rand -hex 32)
docker compose up -d --build
curl -fsS http://localhost:8009/health
```

- `docker-compose.yml` pins host **GPU 1** (`device_ids: ["1"]`), persists Hugging Face weights in the `hf_cache` volume, and waits up to 180 s for `/health` to flip from `503 {"status": "loading"}` to `200 {"status": "ok"}`.
- To use a different GPU, edit `device_ids` in [docker-compose.yml](docker-compose.yml).

### Option 2: Native Python (NVIDIA Blackwell / CUDA 12.8+)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch   # install CUDA torch first
pip install -r requirements.txt

cp .env.example .env          # set SDXL_API_TOKEN (auto-loaded from .env on startup)
export HF_HOME="$HOME/.cache/huggingface"

# Always run with --workers 1 so only one copy of the model loads into VRAM
uvicorn server:app --host 0.0.0.0 --port 8009 --workers 1
```

### Option 3: Triton, sharing one GPU with the VTON models

`docker-compose.triton.yml` runs SDXL inside NVIDIA Triton and caps it at 20% of the GPU's compute. The API, auth and port do not change. Use it instead of `docker-compose.yml`, not alongside it.

```bash
docker compose -f docker-compose.triton.yml up -d --build
SDXL_API_TOKEN=<your key> .venv/bin/python benchmarks/smoke_triton.py
```

| Container | Role |
|---|---|
| `gpu-mps` | NVIDIA MPS server that enforces the compute cap |
| `sdxl-triton` | Triton with the SDXL model (`triton_models/sdxl`) |
| `sdxl-api` | `server.py` with `SDXL_BACKEND=triton`; uses no GPU |

- **The Docker host must allow `gpu-mps`.** On the 3-GPU server, the Docker authorization policy currently rejects it, so an administrator has to approve it first. The cap has not been tested inside this stack yet.
- **The VTON containers must join the same MPS server**, or the cap does not protect them. `docker-compose.vton-mps.yml` is the override for that; it restarts both VTON services.
- **Models on one MPS server share GPU faults**: a fatal GPU error in one can bring down the others.

The cap was measured with SDXL running directly on GPU 1 (1024x1024, 25 steps), using a second SDXL process as the busy neighbour:

| Setup | SDXL per image | Neighbour per image |
|---|---|---|
| SDXL at 100%, alone | 2.46 s | - |
| SDXL at 20%, alone | 5.82 s | - |
| SDXL at 20%, neighbour on the same MPS server | 6.89 s | 2.46 s -> 2.74 s |
| SDXL at 20%, neighbour not on MPS | 10.42 s | 2.61 s -> 3.86 s |

### Connecting StyleGenAI
Set these environment variables on your StyleGenAI backend (no trailing slash on the host URL):

```bash
STABILITY_API_HOST=http://<sdxl-host>:8009
STABILITYAI_API_KEY_1=<same-value-as-SDXL_API_TOKEN>
```

*(Keep only 1 key configured against a self-hosted server so slow bursts don't trigger multi-key retry storms.)*

---

## Example Input & Actual Output

### Input
- **Endpoint**: `POST /v2beta/stable-image/generate/core`
- **Model**: `SG161222/RealVisXL_V5.0` (`INT8 Weight-Only` + `VAE tiling/slicing`)
- **Parameters**: `aspect_ratio=2:3` (`832×1216`), `output_format=jpeg`, `steps=25`, `cfg=6.0`, `seed=42`

```bash
curl -X POST http://localhost:8009/v2beta/stable-image/generate/core \
  -H "Authorization: Bearer change-me" \
  -F "prompt=Deep royal indigo-blue long-sleeve open-knit floral crochet lace midi dress with boat neckline, intricate handmade openwork botanical crochet texture across the bodice and sleeves, flattering symmetrical side waist cut-outs exposing the midriff sides, flowing crochet-knit A-line skirt, editorial golden-hour coastal fashion photography on blonde model, ultra detailed yarn stitchwork, sharp focus" \
  -F "negative_prompt=blurry, low quality, deformed, distorted anatomy, extra limbs, bad hands, watermark, text" \
  -F "aspect_ratio=2:3" \
  -F "output_format=jpeg" \
  -F "seed=42" \
  --output sample_output.jpg
```

### Actual Output (`2.36 s` steady-state, `5.02 GB` peak VRAM, `349 KB` JPEG)

![Sample output generated by RealVisXL V5.0 INT8 + VAE Tiling](docs/assets/sample_output.jpg)

### v1 Text-to-Image Example (`POST /v1/generation/{engine_id}/text-to-image`)

```bash
curl -X POST http://localhost:8009/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image \
  -H "Authorization: Bearer change-me" \
  -H "Content-Type: application/json" \
  -d '{
    "text_prompts": [
      {"text": "Minimalist tailored navy wool coat on studio model, editorial fashion", "weight": 1.0},
      {"text": "blurry, deformed, watermark", "weight": -1.0}
    ],
    "width": 1024,
    "height": 1024,
    "steps": 25,
    "cfg_scale": 6.0,
    "samples": 1,
    "seed": 123456
  }'
```

### Bulk Batch Example (`POST /batch`)

```bash
curl -X POST http://localhost:8009/batch \
  -H "Authorization: Bearer change-me" \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {"prompt": "Tailored camel wool trench coat, Parisian autumn street editorial", "aspect_ratio": "2:3", "seed": 42},
      {"prompt": "Emerald silk charmeuse slip gown, minimalist studio fashion editorial", "aspect_ratio": "2:3", "seed": 43}
    ]
  }'
```

*(Runs at lower priority than live `/v2beta` and `/v1` requests, coalesces compatible items on the GPU up to `SDXL_MAX_BATCH_SIZE`, and isolates per-item validation/inference errors. Scrape `GET /metrics` for Prometheus queue, batch-size, inference, and VRAM metrics.)*

---

## Benchmark Summary (GPU 1 — NVIDIA RTX PRO 6000 Blackwell)

All rows below were measured on the **same royal-blue crochet dress prompt** (`832×1216`, `2:3`, seed `42`). Full dataset: [benchmarks/results.csv](benchmarks/results.csv).

### FP8 vs. INT8 vs. BF16 & Batching (Idle GPU 1, VAE Tiling/Slicing Enabled)

| Configuration | Peak VRAM | Steady Render / Amortized | Notes |
|---|---:|---:|---|
| BF16 + VAE Tiling | 8.42 GB | 1.85 s | Reference fidelity |
| **FP8 W8A8 + regional `torch.compile`** *(default)* | **5.06 GB** | 2.16 s | No recompiles on new shapes; closest to BF16 (`27.9 dB`) |
| **FP8 W8A8 + regional compile, Batch (`BS=4`)** | 5.61 GB | **1.37 s/img** (`5.46 s` / 4) | `-31%` vs INT8 WO at the same batch size |
| **INT8 WO (ALL + Tiling)** | **5.03 GB** | 2.34 s | Best zero-warmup low-VRAM fidelity (`26.4 dB` PSNR vs BF16) |
| FP8 WO (ALL + Tiling) | 5.04 GB | 2.51 s | Slightly slower & lower fidelity (`22.1 dB`) than INT8 WO in eager mode |
| FP8 W8A8 PerRow + whole-UNet `torch.compile` | **5.04 GB** | **1.41 s** | Fastest solo, but not used by the server: 144 s and 363 s to compile the first two resolutions on a cold cache |
| INT8 WO Dynamic Batch (`BS=4`) | 5.62 GB | **1.98 s/img** (`7.92 s` / 4) | `+16%` throughput; 4 concurrent `/v2beta` requests coalesce into 1 GPU pass |
| INT8 WO Dynamic Batch (`BS=8`) | 6.81 GB | **1.96 s/img** (`15.69 s` / 8) | `+19%` throughput |

![GPU VRAM Usage Across Configurations (NVIDIA RTX PRO 6000 Blackwell)](docs/assets/benchmark_vram.jpg)

![Inference Latency and Efficiency Trade-Off (NVIDIA RTX PRO 6000 Blackwell)](docs/assets/benchmark_latency.jpg)



### Reproducing Benchmarks & Smoke Test

```bash
# End-to-end API smoke test (/health, auth, v2beta Core, v1 txt2img)
HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 SDXL_API_TOKEN=test-secret \
  .venv/bin/python benchmarks/smoke_test.py

# Individual benchmarks
HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/bench_long_prompt.py
HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/bench_models.py
HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/bench_int8.py
HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/bench_fp8_vs_int8.py
HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/bench_v2beta_endpoint.py
HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 SDXL_API_TOKEN=bench-token \
  .venv/bin/python benchmarks/bench_batching.py
HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 SDXL_API_TOKEN=bench-token \
  .venv/bin/python benchmarks/bench_regional_compile.py fp8   # or int8, bf16
```

---

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `SDXL_MODEL_ID` | `SG161222/RealVisXL_V5.0` | Hugging Face SDXL checkpoint ID |
| `SDXL_VAE_ID` | `madebyollin/sdxl-vae-fp16-fix` | fp16-safe VAE checkpoint |
| `SDXL_API_TOKEN` | *(required)* | API key in `.env` required on generation endpoints via `Authorization: Bearer <key>` or `X-API-Key: <key>` (also accepts `SDXL_API_KEY` alias; server refuses startup if unset) |
| `SDXL_DEFAULT_STEPS` | `25` | Default denoising steps (fixed for v2beta Core) |
| `SDXL_DEFAULT_CFG` | `6.0` | Default CFG scale (fixed for v2beta Core) |
| `SDXL_QUANTIZATION` | `fp8_w8a8` | Quantization mode: `int8_weight_only`, `fp8_weight_only`, `fp8_w8a8`, or `none` |
| `SDXL_COMPILE` | `true` | `torch.compile` the UNet transformer blocks and warm them up before `/health` reports ready. Needed for `fp8_w8a8`; set `false` with `int8_weight_only`. Needs a C compiler (`gcc`/`g++`) at runtime |
| `SDXL_REQUIRE_CUDA` | `false` (`true` in Docker) | Fail `/health` with `500` instead of silently falling back to CPU when no GPU is visible |
| `SDXL_MAX_BATCH_SIZE` | `1` | Maximum images combined into a single GPU UNet pass (`1` = solo lowest-latency default; `2` or `4` enables burst coalescing) |
| `SDXL_BATCH_WAIT_MS` | `25` | Dynamic micro-batching collection window in ms (`0` disables extra waiting) |
| `SDXL_MAX_QUEUE_DEPTH` | `16` | Maximum queued + active images (a request with `samples=4` counts as 4) before returning HTTP `503` |
| `SDXL_BACKEND` | `local` | `local` runs the model in the API process; `triton` sends it to a Triton server |
| `SDXL_TRITON_URL` | `localhost:8001` | Triton gRPC address when `SDXL_BACKEND=triton` |
| `SDXL_TRITON_TIMEOUT_S` | `300` | Seconds to wait for one Triton GPU pass |
| `SDXL_GPU_ID` | `1` | Triton stack only: host GPU to use |
| `SDXL_GPU_PERCENT` | `20` | Triton stack only: SDXL's maximum share of GPU compute |
| `SDXL_VRAM_LIMIT_GB` | `9` | Triton stack only: PyTorch VRAM cap for SDXL |
| `SDXL_PORT` | `8009` | Host port mapped by Docker Compose (container listens on `8009`) |
| `CUDA_VISIBLE_DEVICES` | `1` | Host GPU index for native Python runs |
| `LOG_LEVEL` | `INFO` | Python log level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## Further Documentation
- [docs/architecture.md](docs/architecture.md) — Mermaid system, concurrency, and inference pipeline diagrams
- [docs/knowledge.md](docs/knowledge.md) — Full ML theory, quantization guide (FP8/INT8/BF16), Triton/TensorRT notes, and experiment analysis
- [benchmarks/results.csv](benchmarks/results.csv) — Raw benchmark metrics CSV
