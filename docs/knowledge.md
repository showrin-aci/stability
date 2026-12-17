# Self-Hosted SDXL Microservice — Theory & Engineering Knowledge Base

This document explains the **ML theory**, **GPU performance engineering**, **FastAPI concurrency architecture**, and **StyleGenAI API contract** behind [server.py](../server.py).

## Repository Structure

```text
stability-1/
├── server.py                        # FastAPI self-hosted SDXL microservice
├── requirements.txt                 # Python deps (install PyTorch cu128 first)
├── Dockerfile                       # Python 3.12 + PyTorch cu128 container image
├── docker-compose.yml               # GPU 1 reservation, hf_cache volume, 180s healthcheck
├── .dockerignore                    # Excludes .env, .venv, logs, outputs from Docker context
├── .env.example                     # Config template (copy to .env)
├── .gitignore                       # Ignores .env, .venv, *.log, generated images
├── readme.md                        # Project README
├── docs/
│   ├── task.md                      # Original specification & working guidelines
│   ├── architecture.md              # Mermaid system, concurrency, and pipeline diagrams
│   └── knowledge.md                 # This theory & engineering reference
└── benchmarks/
    ├── results.csv                  # Master CSV with all measured experiments
    ├── bench_long_prompt.py         # Exp 1: 77-token truncated vs. chunked long prompts
    ├── bench_models.py              # Exp 2: SDXL 1.0 vs. RealVisXL V5.0 vs. Lightning
    ├── bench_int8.py                # Exp 3: BF16 vs. INT8 (W8A16 / W8A8 / torch.compile)
    ├── bench_v2beta_endpoint.py     # Exp 4: Live v2beta Core HTTP benchmark (INT8 + tiling)
    ├── smoke_test.py                # End-to-end /health, auth, v2beta, and v1 verifier
    ├── logs/                        # Raw run logs (gitignored via *.log)
    └── outputs/                     # Rendered comparison JPEGs/PNGs (gitignored)
```

---

## 1. System Architecture & Stability AI Compatibility Contract

### Why imitate the Stability AI REST API?
Instead of rewriting every AI caller in the StyleGenAI backend, `server.py` exposes the **same HTTP routes, request formats, and response shapes** as Stability AI. Pointing `STABILITY_API_HOST` at this service swaps out paid cloud inference (~\$0.03/image) for free local GPU inference (\$0 marginal API cost) with zero backend code changes.

### Why we only keep 2 generation endpoints (Txt2Img)
StyleGenAI's generation needs split cleanly by endpoint:

| Endpoint | Purpose in StyleGenAI | Request Format | Response Format | Sizing & Controls |
|---|---|---|---|---|
| `POST /v2beta/stable-image/generate/core` | Trend images (`trends.py` → `image_generator.py`), `stability_service.py`, `production_render_service.py` | `multipart/form-data` (`prompt`, `negative_prompt`, `aspect_ratio`, `output_format`, optional `seed`) | Raw image bytes (`image/jpeg`, `png`, `webp`) | `aspect_ratio` mapped via `ASPECT_RATIOS`; steps & CFG fixed to server defaults |
| `POST /v1/generation/{engine_id}/text-to-image` | Prompt-based concept renders (`concept_render_agent.py`) | `application/json` (`text_prompts`, `width`, `height`, `steps`, `cfg_scale`, `samples`, `seed`) | JSON `{"artifacts": [{"base64": "..."}]}` | Explicit pixel dimensions, steps, CFG, and sample count |
| `GET /health` | Docker healthcheck & readiness probe | None (unauthenticated) | JSON (`503` loading / `200` ok / `500` error) | Exposes model, device, dtype, GPU name, and `pending` queue depth |

Because we do not edit images with Stability, we intentionally omit `img2img` and `masking` (no `Img2Img`/`Inpaint` pipelines, no `image_strength` inversion, no mask handling).

### Authentication & Timing Attacks
- When `SDXL_API_TOKEN` is set, every generation endpoint requires `Authorization: Bearer <token>`. When empty, auth is disabled for local testing.
- `/health` is **always unauthenticated** so container orchestrators and healthchecks can probe it without secrets.
- **Why `hmac.compare_digest(a, b)` instead of `a == b`?** Normal string equality exits on the *first* mismatched byte, so comparing tokens leaks how many prefix characters matched via microsecond timing differences (a **timing side-channel attack**). `hmac.compare_digest` always checks every byte in constant time.

---

## 2. How Latent Diffusion & SDXL Work (ML Theory)

An SDXL text-to-image generation transforms text into pixels in **four stages**:

```text
Text Prompt + Negative Prompt
        │
        ▼
[1. Dual CLIP Text Encoders]  ──► Token embeddings [1, 77*N, 2048] + Pooled [1, 1280]
        │
        ▼
Random Gaussian Noise Latent [1, 4, H/8, W/8]  (seeded by torch.Generator)
        │
        ▼
[2. UNet + Scheduler Loop (N steps)]  ◄── Cross-Attention to text + Classifier-Free Guidance (CFG)
        │
        ▼
Clean Latent [1, 4, H/8, W/8]
        │
        ▼
[3. VAE Decoder (AutoencoderKL)]  ──► RGB Image [H, W, 3]
        │
        ▼
[4. Pillow Encoder]  ──► JPEG (quality=92, 4:4:4) / PNG bytes
```

### 2.1 Dual CLIP Text Encoders & the 77-Token Problem
Unlike SD 1.5 (one CLIP encoder), SDXL uses **two** text encoders in parallel:
1. **`text_encoder` (CLIP ViT-L/14)**: outputs 768-dim token vectors.
2. **`text_encoder_2` (OpenCLIP ViT-bigG/14)**: outputs 1280-dim token vectors **plus** a single 1280-dim **pooled embedding** summarizing the whole prompt.

Diffusers takes the **penultimate hidden layer (`hidden_states[-2]`)** from each encoder (the final layer is overly specialized for image-text contrastive matching, whereas the second-to-last layer preserves richer spatial/attribute detail) and concatenates them along the feature dimension: `768 + 1280 = 2048`.

#### Why 77 tokens breaks fashion prompts
CLIP's positional embeddings have a hard limit of **77 tokens**: `[BOS] + 75 content tokens + [EOS]`. Standard `StableDiffusionXLPipeline(prompt=...)` silently truncates everything after token 77.

In our real test on a 106-token fashion prompt, CLIP threw away the last 29 tokens (`"full-length front view on fashion model standing naturally, bright clean outdoor daylight editorial fashion photography, ultra detailed fabric weave, sharp focus"`), turning an outdoor daylight lookbook shot into a dim indoor studio shot.

#### How `_encode_long_prompt` fixes it
1. Tokenize without special tokens (`add_special_tokens=False`).
2. Slice token IDs into chunks of **75**, wrapping each chunk as `[BOS] + chunk + [EOS]` and padding to 77 (`_chunk_token_ids`).
3. Compute `num_chunks = max(chunks_pos_1, chunks_pos_2, chunks_neg_1, chunks_neg_2)` so positive and negative embeddings always have identical sequence length `77 × num_chunks` (required for CFG batching).
4. Run all chunks through each text encoder in **one batched GPU forward pass**, reshape `[num_chunks, 77, dim]` → `[1, num_chunks * 77, dim]`, and concatenate both encoders to `[1, num_chunks * 77, 2048]`.
5. Take `pooled_prompt_embeds` from chunk 0 of `text_encoder_2`. If `negative_prompt` is empty and `force_zeros_for_empty_prompt=True`, use `torch.zeros_like(...)` to match stock SDXL behavior.

### 2.2 Latent Space, VAE & Why Dimensions Must Be Multiples of 64
Running diffusion directly on raw `832×1216×3` pixels (~3 million values) is prohibitively slow. Instead, **Latent Diffusion** works in compressed latent space:
- The **VAE (`AutoencoderKL`)** compresses height and width by **8×** (`832×1216×3` pixels → `104×152×4` latents — **64× fewer spatial locations**).
- Inside the UNet, downsampling blocks divide spatial dimensions by another **8×** (`8 × 8 = 64`). That is why `width` and `height` should be **multiples of 64** (`_round_to_64`), and why SDXL works best near its ~1-megapixel training area (`ASPECT_RATIOS`: `1:1` = `1024×1024`, `2:3` = `832×1216`, `16:9` = `1344×768`).
- **Why `madebyollin/sdxl-vae-fp16-fix`?** Standard SDXL's VAE produces intermediate activations larger than `float16`'s maximum finite value (`65,504`), overflowing to `NaN` and producing solid black images. The fp16-fix VAE was fine-tuned with rescaled activations so 16-bit decoding never overflows.

### 2.3 UNet Denoising & Cross-Attention
Diffusion starts from pure random Gaussian noise $x_T$ and iteratively removes noise over $N$ steps until reaching a clean latent $x_0$:
- Inside the UNet, **Self-Attention** lets image patches coordinate globally (symmetry, proportions, lighting), while **Cross-Attention** lets image queries attend to text keys/values (binding *"royal indigo-blue"* to *"crochet dress"*).
- **Seeds & determinism**: Passing a `torch.Generator` seeded with `seed` makes the starting noise $x_T$ reproducible. Missing, empty, or `0` means random (`generator=None`). A CUDA generator is only created when running on CUDA (otherwise CPU).

### 2.4 Classifier-Free Guidance (`cfg_scale`)
At every step, the UNet runs **two** predictions (batched together):
- $\epsilon_{\text{cond}}$: noise predicted *with* your positive prompt.
- $\epsilon_{\text{uncond}}$: noise predicted *with* the negative (or empty) prompt.

CFG extrapolates away from the negative/unconditional prediction and toward the positive prompt:

$$\epsilon_{\text{guided}} = \epsilon_{\text{uncond}} + s \cdot (\epsilon_{\text{cond}} - \epsilon_{\text{uncond}})$$

where $s$ is `cfg_scale`:
- **Too low (`1–3` on standard SDXL)**: washed out, ignores prompt details.
- **Sweet spot (`5–7.5` on standard SDXL / RealVisXL)**: strong prompt adherence with natural lighting and texture.
- **Too high (`10+`)**: oversaturated colors, harsh fried contrast, artifacts.
- **Distilled Lightning models (`1.5–2.0`)**: CFG is baked into the distilled weights during training; sending CFG `7` over-fries the image.

### 2.5 Schedulers (Euler vs. DPM++ 2M Karras vs. DDIM)
The UNet only predicts noise; the **scheduler** solves the reverse-time differential equation to compute the next denoised latent $x_{t-1}$:
- **Euler (stock SDXL default)**: Simple 1st-order solver; usually needs 30–40 steps for crisp micro-texture.
- **DPM++ 2M Karras** (`DPMSolverMultistepScheduler` with `use_karras_sigmas=True`): A 2nd-order multistep solver paired with Karras noise spacing (larger steps at high noise, finer steps near low noise where fabric weaves and facial details form). Converges cleanly in **20–25 steps** with sharper results than Euler at 30 steps.
- **Distilled schedulers (DDIM / Trailing)**: Used by 4–6 step Lightning checkpoints trained to jump across large noise intervals in a handful of steps.

### 2.6 Base vs. Fine-Tuned vs. Distilled Checkpoints (and SDXL's Ceiling)
All SDXL checkpoints share the exact same architecture (~2.6B UNet + two CLIP encoders + VAE), so they use the **same VRAM and same per-step speed**:
- **Base (`stabilityai/stable-diffusion-xl-base-1.0`)**: Generalist foundation model; softer textures and studio bias.
- **Photorealistic Fine-Tune (`SG161222/RealVisXL_V5.0`)**: Fine-tuned on high-aesthetic photography — dramatically sharper skin, golden-hour lighting, and yarn/fabric detail at the exact same latency (~2.17 s).
- **Step-Distilled (`SG161222/RealVisXL_V5.0_Lightning`)**: Distilled to 4–6 steps (~4× faster, ~0.55 s), trading away some lighting coherence and fine detail, and requiring low CFG (`1.5–2.0`).
- **SDXL's architectural ceiling**: Even with long-prompt chunking, CLIP + UNet struggles with intricate multi-part spatial constraints (e.g., open *symmetrical side waist cut-outs* tended to render as a horizontal sheer midriff band across all 3 SDXL checkpoints). Larger DiT + T5 architectures (FLUX / SD 3.5) follow complex spatial garment specs better, at ~2.5× the VRAM (~22–26 GB).

---

## 3. GPU Hardware, Precision & Performance Engineering

### 3.1 Floating-Point Precision: `fp32` vs. `fp16` vs. `bfloat16`

| Format | Bits | Exponent Bits | Mantissa Bits | Max Value | Behavior on SDXL |
|---|---:|---:|---:|---:|---|
| `float32` | 32 | 8 | 23 | ~3.4 × 10³⁸ | Accurate, 2× VRAM, slow (CPU fallback) |
| `float16` | 16 | 5 | 10 | 65,504 | Fast, 2× smaller, overflows in vanilla SDXL VAE |
| **`bfloat16`** | 16 | **8** | 7 | **~3.4 × 10³⁸** | Same dynamic range as `fp32` (no overflow) + full Tensor Core speed on Ampere/Ada/Blackwell |

- **Why download `variant="fp16"` even when running in `bfloat16`?** Hugging Face SDXL repos store half-precision safetensors under `variant="fp16"` (~6.6 GB instead of ~13 GB `fp32`). Passing `torch_dtype=torch.bfloat16` with `variant="fp16"` downloads half as much data and casts cleanly to `bfloat16` in memory. If a community checkpoint doesn't publish `fp16` filenames, our `except ValueError` fallback loads its default safetensors.

### 3.2 Quantization: What Happens If We Convert Weights to `FP8` or `INT8`?

Right now our downloaded SDXL weights are stored in `fp16` (2 bytes/parameter) and run in `bfloat16`. **Quantization** compresses each parameter down to **8 bits (1 byte/parameter)** — cutting UNet weights roughly in half (~5.1 GB → ~2.6 GB). However, **FP8** and **INT8** behave very differently in quality, speed, and engineering effort:

| Aspect | `bfloat16` / `fp16` *(current)* | `FP8` (`E4M3`) | `INT8` (Signed Integer) |
|---|---|---|---|
| **Bit layout** | 16-bit float (`1s + 8e + 7m` for bf16) | 8-bit float (`1s + 4e + 3m`) + scale factor | 8-bit integer (`-128..127`) + linear scale |
| **Distribution fit** | Exact full dynamic range | **Non-uniform (logarithmic)** — keeps exponent, handles outlier weights/activations well | **Uniform (linear)** — activation outliers force coarse rounding everywhere else |
| **SDXL UNet VRAM** | ~5.1 GB (total peak ~10.1 GB) | ~2.6 GB (total peak ~7.5 GB) | ~2.6 GB (total peak ~7.5 GB) |
| **Speed (Weight-Only, e.g. `bitsandbytes` / `quanto`)** | Baseline (**2.17 s**) | **Often slower** (dequantizes FP8 → BF16 on the fly) | **Usually slower** (dequantizes INT8 → BF16 on the fly) |
| **Speed (True W8A8 Compute: `torchao + torch.compile` or TensorRT)** | Baseline (**2.17 s**) | **~25–45% faster** (~1.3–1.6 s) on Blackwell native FP8 Tensor Cores | **~25–40% faster**, but needs calibration + TensorRT engine build |
| **Fashion / Fine Texture Quality** | Reference (100%) | **Near-lossless** (~98–99%; occasional tiny softening on micro-lace if naive per-tensor scaling is used) | **Noticeable risk** without SmoothQuant / calibration (color shift, grain, mushier fine yarn/eyelet) |
| **Setup Complexity** | Minimal (built into `diffusers`) | Medium (`torchao` + `torch.compile` warmup, or TensorRT) | High (calibration dataset + SmoothQuant/TensorRT) |

#### Critical Rules When Quantizing Diffusion Models
1. **Only quantize the UNet (never the VAE)**:
   - The **UNet** is ~80% of VRAM and ~95% of inference time — it's where quantization actually pays off.
   - **Never quantize the VAE (`AutoencoderKL`)** to FP8/INT8: it is tiny (~170 MB), runs only once per image, and quantizing it causes visible color banding, washed-out skin tones, and blurred crochet/eyelet textures.
   - **CLIP text encoders** run once (< 20 ms); quantizing them saves ~0.8 GB VRAM with almost zero speedup and can degrade prompt adherence.
2. **Weight-only quantization ≠ faster**:
   - A very common mistake is loading a model in INT8/FP8 via `bitsandbytes` expecting a 2× speedup. **Weight-only** quantization only shrinks VRAM — during each matmul, the GPU must unpack 8-bit weights back to `bf16`/`fp16` before multiplying, which often makes SDXL **slower** than native `bf16` on fast GPUs.
   - To actually run **faster**, both weights **and** activations must run in 8-bit (**W8A8**) on Blackwell's native FP8 Tensor Cores (via `torchao` + `torch.compile`, or NVIDIA TensorRT).
3. **Why FP8 beats INT8 for SDXL on Blackwell**:
   - Diffusion UNets have wide activation ranges across denoising timesteps. Because FP8 (`E4M3`) keeps a 4-bit exponent, it represents both tiny and large numbers accurately without needing an offline calibration dataset.
   - INT8 uses rigid uniform steps, so getting good visual quality requires calibration (e.g., SmoothQuant / PTQ) to tame outlier channels.

#### Final Low-VRAM Choice in `server.py`
Because our deployment priority order is **1. Free (commercial) → 2. Less VRAM → 3. Quality → 4. Generation Time**, `server.py` enables **INT8 Weight-Only (`torchao`)** across all `nn.Linear` layers (UNet, both CLIP encoders, VAE) **plus** `pipe.vae.enable_tiling()` and `pipe.vae.enable_slicing()`:
- Cuts model VRAM from `7.81 GB` → **`4.41 GB`** and peak VRAM from `10.12 GB` → **`5.02 GB`** (**50.4% less VRAM**, fitting even on an 8 GB GPU).
- Keeps visual quality indistinguishable from full `bfloat16` (because `torchao` leaves VAE `nn.Conv2d` layers untouched and tiled decoding introduces zero visible seams).
- Runs end-to-end over HTTP in **`2.36 s`** steady-state — only `+0.26 s` slower than `bfloat16` (`2.10 s`) and ~25× faster than StyleGenAI's 60 s timeout.
- *(Note: If you later adopt larger 20–30 GB DiT models like `FLUX.2` or `SD 3.5 Large`, native Blackwell **FP8 (`E4M3` W8A8)** + `torch.compile` becomes the better speed+VRAM option.)*

### 3.3 Blackwell (`sm_120`) & CUDA 12.8
The `3x` server has **3× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM each)**. Blackwell is compute capability `sm_120`, which requires **CUDA 12.8+ (`cu128`)** wheels (PyTorch 2.7+). Older `cu124` PyTorch builds lack `sm_120` kernels and crash at runtime.

### 3.4 Zero-Warmup Speedups Built Into `server.py`
1. **TF32 (`allow_tf32 = True`)**: Uses 19-bit TensorFloat-32 on Tensor Cores for any internal `fp32` matmul/convolution ops — free speedup with negligible precision change.
2. **QKV Projection Fusion (`pipe.fuse_qkv_projections()`)**: Attention normally runs three separate linear projections ($Q = xW_Q$, $K = xW_K$, $V = xW_V$). Fusing them into a single wider matmul reduces GPU kernel launch overhead and improves memory bandwidth utilization.
3. **`channels_last` (`NHWC`) memory layout**: PyTorch defaults to `NCHW` (batch, channels, height, width), while NVIDIA Tensor Core convolutions prefer `NHWC`. Converting `pipe.unet` to `channels_last` avoids hidden layout transposes every step.
4. **`torch.inference_mode()`**: Stronger than `torch.no_grad()` — skips both autograd graph tracking *and* tensor version-counter bookkeeping, cutting overhead and VRAM.
5. **JPEG Chroma Subsampling (`quality=92, subsampling=0`)**: Default JPEG uses `4:2:0` chroma subsampling (halving color resolution horizontally and vertically), which blurs fine colored yarn/lace threads. `subsampling=0` (`4:4:4`) keeps full color resolution at minimal file-size cost (~340 KB).

### 3.5 VRAM Anatomy & Multi-GPU Pinning
- **Why does a 6.6 GB model use ~10.1 GB peak VRAM?**
  - Loaded weights in `bfloat16`: ~6.6 GB (UNet ~5.1 GB + Text Encoder 2 ~1.4 GB + Text Encoder 1 ~0.25 GB + VAE ~0.17 GB).
  - Inference activations (attention maps + VAE decode buffer at `832×1216`): ~3.5 GB.
  - Total peak: **~10.1 GB** (~10.5% of one 96 GB GPU).
  - On GPUs with `< 11 GB` total VRAM, `server.py` automatically falls back to `pipe.enable_model_cpu_offload()`, which shuttles one sub-model at a time onto the GPU (lower VRAM, slower).
- **Why `CUDA_VISIBLE_DEVICES=1` instead of hardcoding `cuda:1`?** Setting `CUDA_VISIBLE_DEVICES=1` in the environment exposes only physical GPU 1 to the process, mapped as logical `cuda:0` (`"cuda"`). Python stays portable across single-GPU and multi-GPU machines.
- **Shared cache gotcha on `3x` server**: The host environment sets `HF_HOME=/office/shared_cache/.cache/huggingface`, whose `token` file is unreadable by other users (`PermissionError`). Setting `HF_HOME="$HOME/.cache/huggingface"` keeps downloads and cache cleanly under your own user.

### 3.6 Compilers & Serving Runtimes: OpenAI Triton vs. TensorRT vs. NVIDIA Triton
- **OpenAI Triton** *(installed automatically with PyTorch as `triton`)*: A GPU kernel compiler used under the hood by `torch.compile` to fuse multiple small PyTorch ops into a single custom GPU kernel (fewer kernel launches and VRAM round-trips → ~15% speedup on `RealVisXL V5.0`: `2.10 s` → `1.79 s`).
- **NVIDIA TensorRT**: Ahead-of-time C++ inference compiler that exports models into hardware-specific `.engine` binaries tuned for a specific GPU (`sm_120`) and image shape. Fastest possible BF16/FP8/INT8 execution, at the cost of heavier build/maintenance complexity.
- **NVIDIA Triton Inference Server** *(different tool from OpenAI Triton)*: A C++ multi-model serving platform over KServe v2 HTTP/gRPC with dynamic batching and multi-GPU scheduling. **Not used here**: Triton does not speak Stability AI's REST API (you would still need a FastAPI gateway in front of it), and a single `server.py` on GPU 1 already delivers ~1,600 images/hour (`2.10 s`/image). Only worth revisiting if hosting 5+ distinct GPU models under heavy burst concurrency.

---

## 4. FastAPI Concurrency, Async vs. Threads & Timeout Safety

### 4.1 Why `--workers 1` is Mandatory
Each uvicorn worker is a separate OS process. Running `--workers 4` would load **4 separate copies** of SDXL into VRAM (4× startup time, 4× VRAM). For GPU inference, always run `--workers 1` per GPU.

### 4.2 Event Loop vs. Worker Threads
FastAPI runs on Python's single-threaded `asyncio` event loop:
- **Never block the event loop**: Calling `state.pipe(...)` directly inside an `async def` blocks the entire server — `/health` freezes until generation finishes, causing Docker/load-balancer healthchecks to fail.
- **Our pattern**:
  - `lifespan` starts `_load_pipeline()` via `asyncio.create_task(asyncio.to_thread(_load_pipeline))` and `yield`s immediately. Port `8009` opens right away, `/health` genuinely reports `503 {"status": "loading"}` while loading, and flips to `200 {"status": "ok"}` once ready.
  - Every generation runs `_infer_sync(...)` inside `await asyncio.to_thread(...)`, keeping the event loop completely responsive to `/health` and incoming requests.

### 4.3 Two-Layer Locking (`queue_lock` + `gpu_lock`) & Timeout Protection
StyleGenAI's HTTP clients enforce a **60-second timeout** and rotate/retry on failure. To prevent timeout pileups and GPU crashes:

1. **Bounded queue (`MAX_QUEUE_DEPTH = 4`)**: If 4 requests are already active/waiting, a 5th gets an immediate `503` instead of stalling past 60 s.
2. **`queue_lock = asyncio.Lock()`**: Queues waiting requests *asynchronously* on the event loop without parking OS threads.
3. **Disconnect check (`await request.is_disconnected()`)**: Executed immediately after a request reaches the front of `queue_lock` and *before* touching the GPU. If StyleGenAI already timed out while waiting, the server skips the work (returning `499`) instead of wasting GPU time on an abandoned request.
4. **`gpu_lock = threading.Lock()`**: Wraps the actual `state.pipe(...)` call inside `_infer_sync` to guarantee strict mutual exclusion (diffusers pipelines mutate internal scheduler state and are not thread-safe).
5. **Single API key in StyleGenAI**: Set only `STABILITYAI_API_KEY_1` (not 20 keys) when targeting a self-hosted server so a single slow request doesn't trigger 20 immediate retries.

---

## 5. Measured Benchmarks on `3x` Server (GPU 1 — RTX PRO 6000 Blackwell)

Master comparison spreadsheet: **[benchmarks/results.csv](../benchmarks/results.csv)** · All outputs: `benchmarks/outputs/` · Raw logs: `benchmarks/logs/`

All runs below used `832×1216` (`2:3`), `bfloat16`, `TF32`, QKV fusion, `channels_last`, and seed `42`.

### Experiment 1: Effect of Fixing 77-Token Truncation (106-Token Sundress Prompt)
Script: [benchmarks/bench_long_prompt.py](../benchmarks/bench_long_prompt.py) · Outputs: `benchmarks/outputs/sundress_test.jpg`, `benchmarks/outputs/sundress_test_long.jpg`

- **Truncated (`SDXL 1.0 Base`, 25 steps)**: `2.18 s` — lost the last 29 tokens (`outdoor daylight`, `full-length`, `fabric weave`), producing a cropped indoor studio photo.
- **Long-prompt chunking (`SDXL 1.0 Base`, 25 steps)**: `2.16 s` steady-state — full 106 tokens reached CLIP, producing bright outdoor architectural daylight and crisp scalloped eyelet embroidery with **zero speed penalty**.

### Experiment 2: 3-Way Comparison of ~7 GB VRAM SDXL Models (Royal-Blue Crochet Dress Prompt)
Script: [benchmarks/bench_models.py](../benchmarks/bench_models.py) · Log: [benchmarks/logs/bench_models.log](../benchmarks/logs/bench_models.log) · Outputs: `benchmarks/outputs/bench_{sdxl_base,realvis_v5,realvis_v5_lightning}.jpg`

| Model | Steps / CFG | Scheduler | 1st Render | Steady-State Render | Peak VRAM | Quality Notes |
|---|---|---|---:|---:|---:|---|
| `stabilityai/stable-diffusion-xl-base-1.0` | 25 / 7.0 | DPM++ 2M Karras | 2.48 s | **2.18 s** | 10.12 GB | Good silhouette & color; dull brush background, softer yarn detail |
| **`SG161222/RealVisXL_V5.0`** | 25 / 6.0 | DPM++ 2M Karras | 2.18 s | **2.17 s** | 10.13 GB | **Best overall**: real coastal golden-hour water, crisp hand-crochet stitchwork, natural hands & lighting; 100% drop-in for StyleGenAI |
| `SG161222/RealVisXL_V5.0_Lightning` | 6 / 2.0 | DDIM (default) | 0.56 s | **0.55 s** | 10.13 GB | **4× faster**, but rocky flat background, slight hair halo, flatter lace texture; needs low CFG (`1.5–2.0`) |

### Experiment 3: BF16 vs. INT8 Quantization (`RealVisXL V5.0`, `torchao`, 25 steps, CFG `6.0`)
Script: [benchmarks/bench_int8.py](../benchmarks/bench_int8.py) · Log: [benchmarks/logs/bench_int8.log](../benchmarks/logs/bench_int8.log)

| Configuration | Quantize Time | Model VRAM | Peak VRAM | 1st Render | Steady-State Render | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **BF16 Baseline** | — | 7.81 GB | 10.12 GB | 2.91 s | **2.10 s** | Fast, simple, zero warmup |
| **BF16 + `torch.compile`** | — | 7.82 GB | 10.12 GB | 85.82 s | **1.79 s** | **Fastest (-15%)**, zero quality loss (one-time ~86 s compile) |
| **INT8 Weight-Only (UNet)** | 0.40 s | 5.10 GB | 7.40 GB | 2.67 s | **2.66 s** | Saves 2.72 GB VRAM, but **27% slower** (on-the-fly INT8→BF16 dequant) |
| **INT8 Weight-Only (ALL: UNet+CLIP+VAE)** | 0.45 s | 4.43 GB | 6.73 GB | 2.69 s | **2.69 s** | Saves 3.39 GB VRAM, **28% slower**; quality stays clean because `torchao` only quantizes `nn.Linear` (VAE is mostly `nn.Conv2d`) |
| **INT8 W8A8 Dynamic (UNet, eager)** | 0.33 s | 5.10 GB | 7.40 GB | 23.22 s | **23.19 s** | **11× slower** without fusion (un-fused dynamic activation quantization) |
| **INT8 W8A8 Dynamic (UNet + compile)** | 0.33 s | 5.10 GB | — | Error | — | Fails with `self.size(0) needs to be > 16, got 2`: SDXL's small CFG batch-2 conditioning `Linear` layers (`time_embedding`/`add_embedding`) break compiled `_int_mm` unless filtered out |

**Takeaway**: For raw speed alone, `BF16` (`2.10 s`) or `BF16 + torch.compile` (`1.79 s`) is fastest. When **low VRAM** is prioritized ahead of speed, **INT8 Weight-Only (ALL) + VAE tiling/slicing** (Experiment 4 below) cuts peak VRAM in half (`10.12 GB` → `5.02 GB`) for only `+0.26 s`.

### Experiment 4: Live `v2beta Core` HTTP Endpoint (`INT8 Weight-Only ALL + VAE Tiling/Slicing`)
Script: [benchmarks/bench_v2beta_endpoint.py](../benchmarks/bench_v2beta_endpoint.py) · Log: [benchmarks/logs/bench_v2beta_endpoint.log](../benchmarks/logs/bench_v2beta_endpoint.log) · Output: `benchmarks/outputs/bench_v2beta_int8_tiled.jpg`

- **Model VRAM**: **`4.41 GB`** | **Peak VRAM**: **`5.02 GB`** (**50.4% lower** than the `10.12 GB` BF16 baseline)
- **End-to-end HTTP render** (`POST /v2beta/stable-image/generate/core`, `832×1216`, 25 steps, CFG `6.0`, seed `42`): `2.83 s` first run / **`2.36 s` steady-state** (only +0.26 s over full BF16)
- **Visual quality**: Indistinguishable from full BF16 (`bench_bf16_base.jpg`), with zero VAE tiling seams.

### Broader Open-Weight Model Ranking (Priority: 1. Free → 2. Less VRAM → 3. Quality → 4. Speed)

| Rank | Model | 1. Free Commercial | 2. Peak VRAM | 3. Quality | 4. Gen Time |
|---|---|---|---:|---|---:|
| **#1 Winner** | **`SG161222/RealVisXL_V5.0` (`INT8 Weight-Only + VAE tiling`)** *(deployed)* | Open RAIL++-M (\$0) | **5.02 GB** *(measured)* | High (crisp fabric, natural lighting, chunked long prompts) | **2.36 s** *(measured)* |
| **#2** | **`FLUX.2 [klein]` (4B)** / **`Tongyi-MAI/Z-Image-Turbo`** | Apache 2.0 (\$0) | ~12–16 GB BF16 (~8–10 GB INT8) | Very High (better complex garment cut-outs & native long prompts) | ~1–2 s |
| **#3** | **`SG161222/RealVisXL_V5.0_Lightning` (`INT8 + tiling`)** | Open RAIL++-M (\$0) | ~5.0 GB | Medium-High (flatter lighting, minor halos) | ~0.6–0.7 s |
| *Eliminated* | `FLUX.2 [dev]` / `FLUX.1 [dev]` | Non-commercial | ~24–32 GB | Highest raw realism | ~4–7 s |
| *Eliminated* | `SD 3.5 Large` | Community (< \$1M rev cap) | ~20–24 GB | Very High | ~5–7 s |

### Cost & Speed Context vs. Stability AI Cloud
- **Stability AI Cloud (`v2beta Core`)**: ~\$30 per 1,000 images, ~3–8 s network latency.
- **Self-hosted `RealVisXL V5.0` (`INT8 + tiling`) on GPU 1**: **\$0 API cost**, **2.36 s** end-to-end HTTP render (~25× faster than StyleGenAI's 60 s timeout), using **`5.02 GB`** peak VRAM (~5.2% of GPU 1's 96 GB).

---

## 6. Dockerization & Deployment

Files: [Dockerfile](../Dockerfile), [docker-compose.yml](../docker-compose.yml), [.dockerignore](../.dockerignore)

- **Base image (`python:3.12-slim`)**: Keeps the image lean because PyTorch `cu128` wheels bundle their own CUDA 12.8 runtime libraries (only the host NVIDIA driver + NVIDIA Container Toolkit are needed).
- **Layer caching**: Installs `torch` (`cu128`) and `requirements.txt` before copying `server.py`, so code-only edits rebuild in ~1 second.
- **GPU 1 pinning**: `docker-compose.yml` reserves `device_ids: ["1"]` via the NVIDIA runtime, exposing physical GPU 1 as `cuda:0` inside the container.
- **Persistent weights (`hf_cache` volume)**: Mounts `hf_cache:/root/.cache/huggingface` so the ~6.9 GB model download is cached across container restarts and rebuilds.
- **Healthcheck (`start_period: 180s`)**: Runs `curl -fsS http://localhost:8009/health`. While loading, `/health` returns `503` (ignored during the 180 s start period) and switches to `200` as soon as the model is ready.
- **Single worker**: Always starts `uvicorn server:app --host 0.0.0.0 --port 8009 --workers 1` so only one model copy lives in VRAM.
- **Run commands**:
  ```bash
  cp .env.example .env          # set SDXL_API_TOKEN
  docker compose up -d --build
  curl -fsS http://localhost:8009/health
  ```
