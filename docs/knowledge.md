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
│   ├── knowledge.md                 # This theory & engineering reference
│   ├── index.html                   # Interactive HTML project & benchmark guide
│   ├── sdxl_architecture_report.tex # Publication-grade LaTeX model architecture report (TikZ)
│   └── sdxl_architecture_report.pdf # Compiled 10-page PDF architecture report
└── benchmarks/
    ├── results.csv                  # Master CSV with all measured experiments
    ├── bench_long_prompt.py         # Exp 1: 77-token truncated vs. chunked long prompts
    ├── bench_models.py              # Exp 2: SDXL 1.0 vs. RealVisXL V5.0 vs. Lightning
    ├── bench_int8.py                # Exp 3: BF16 vs. INT8 (W8A16 / W8A8 / torch.compile)
    ├── bench_v2beta_endpoint.py     # Exp 4: Live v2beta Core HTTP benchmark (INT8 + tiling)
    ├── bench_fp8_vs_int8.py         # Exp 5: BF16 vs. INT8 WO vs. FP8 WO vs. FP8 W8A8 (eager & compiled)
    ├── bench_batching.py            # Exp 6: Batch scaling (BS 1..8), parity, HTTP burst, /batch & /metrics
    ├── smoke_test.py                # End-to-end /health, auth, v2beta, and v1 verifier
    ├── logs/                        # Raw run logs (gitignored via *.log)
    └── outputs/                     # Rendered comparison JPEGs/PNGs (gitignored)
```

---

## 1. System Architecture & Stability AI Compatibility Contract

### Why imitate the Stability AI REST API?
Instead of rewriting every AI caller in the StyleGenAI backend, `server.py` exposes the **same HTTP routes, request formats, and response shapes** as Stability AI. Pointing `STABILITY_API_HOST` at this service swaps out paid cloud inference (~\$0.03/image) for free local GPU inference (\$0 marginal API cost) with zero backend code changes.

### Endpoints & API Contract
StyleGenAI's generation needs plus bulk batching and observability map cleanly by endpoint:

| Endpoint | Purpose | Request Format | Response Format | Priority & Controls |
|---|---|---|---|---|
| `POST /v2beta/stable-image/generate/core` | Trend images (`trends.py` → `image_generator.py`), `stability_service.py`, `production_render_service.py` | `multipart/form-data` (`prompt`, `negative_prompt`, `aspect_ratio`, `output_format`, optional `seed`) | Raw image bytes (`image/jpeg`, `png`, `webp`) | Priority `0` (interactive); `aspect_ratio` mapped via `ASPECT_RATIOS`; steps & CFG fixed to server defaults |
| `POST /v1/generation/{engine_id}/text-to-image` | Prompt-based concept renders (`concept_render_agent.py`) | `application/json` (`text_prompts`, `width`, `height`, `steps`, `cfg_scale`, `samples`, `seed`) | JSON `{"artifacts": [{"base64": "..."}]}` | Priority `0` (interactive); explicit pixel dimensions, steps, CFG, and sample count (`1–4`) |
| `POST /batch` | Bulk / catalog multi-prompt generation | `application/json` (`items`: up to 32 prompts with per-item sizing/seed/format) | JSON `{"total", "succeeded", "failed", "elapsed_ms", "results": [...]}` | Priority `1` (bulk, submitted in waves of `SDXL_MAX_BATCH_SIZE`); upfront validation & per-item error isolation |
| `GET /health` | Docker healthcheck & readiness probe | None (unauthenticated) | JSON (`503` loading / `200` ok / `500` error) | Exposes model, device, dtype, quantization, compile flag, GPU name, queue depths, and VRAM |
| `GET /metrics` | Prometheus scraping | None (unauthenticated) | Prometheus text exposition (`0.0.4`) | Request counters, batch counters, queue/infer/encode histograms, pending gauges, and GPU VRAM |

Because we do not edit images with Stability, we intentionally omit `img2img` and `masking` (no `Img2Img`/`Inpaint` pipelines, no `image_strength` inversion, no mask handling).

### Authentication & Timing Attacks
- `SDXL_API_TOKEN` (or `SDXL_API_KEY` alias) is **required fail-closed**: `server.py` refuses to start if it is unset, and every generation endpoint (`/v2beta/...`, `/v1/...`, `/batch`) requires `Authorization: Bearer <token>` or `X-API-Key: <token>`.
- `/health` and `/metrics` are **always unauthenticated** so container orchestrators, healthchecks, and Prometheus can probe them without secrets.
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

### 2.7 Exact Parameter Breakdown & Measured Forward-Pass FLOPs (`RealVisXL V5.0`)
Detailed layer-by-layer tensor dimensions and standalone U-Net diagrams are documented in [sdxl_architecture_report.pdf](sdxl_architecture_report.pdf) ([source](sdxl_architecture_report.tex)). Measured directly from `SG161222/RealVisXL_V5.0` + `madebyollin/sdxl-vae-fp16-fix` via PyTorch's `FlopCounterMode` (1 MAC = 2 FLOPs, batch size $B=1$, 1 prompt chunk = 77 tokens):

| Module | Active Parameters | Share | FLOPs (`832×1216`, `2:3`) | FLOPs (`1024×1024`, `1:1`) | Notes |
|---|---:|---:|---:|---:|---|
| Text Encoder 1 (`CLIP ViT-L/14`) | 123,060,480 | 3.58% | 0.027 T (pos+neg) | 0.027 T (pos+neg) | 12 layers, $d=768$, 12 heads |
| Text Encoder 2 (`OpenCLIP ViT-bigG/14`) | 694,659,840 | 20.22% | 0.196 T (pos+neg) | 0.196 T (pos+neg) | 32 layers, $d=1280$, 20 heads + pooled proj |
| Denoising U-Net (`1 pass`, `BS=1`, no CFG) | 2,567,463,684 | 74.75% | 6.500 T / pass | 6.761 T / pass | 3 levels `[320, 640, 1280]`, 70 Transformer blocks, 9 skips |
| Denoising U-Net (`25 steps`, `BS=2` CFG) | — | — | **325.000 T (96.9%)** | **338.050 T (96.9%)** | Cond + uncond doubled each step |
| VAE Decoder + `post_quant_conv` | 49,490,199 | 1.44% | 10.084 T (3.0%) | 10.470 T (3.0%) | Full VAE is 83.65M; encoder unused in txt2img |
| **Total Active Inference** | **3,434,674,203** | **100.0%** | **335.306 TFLOPs** | **348.742 TFLOPs** | Linear in batch size $B$ (`BS=4` ≈ 1,341 TFLOPs) |

**Achieved effective compute on RTX PRO 6000 Blackwell (`832×1216`, `335.3 TFLOPs`):**
- `INT8 Weight-Only` solo (`2.34 s`): **143 TFLOP/s**
- `INT8 Weight-Only` batched `BS=4` (`1.98 s/img`): **169 TFLOP/s**
- `BF16` + VAE tiling (`1.85 s`): **181 TFLOP/s**
- **`FP8 W8A8 PerRow + whole-UNet torch.compile` (`1.41 s`)**: **238 TFLOP/s**
- **`FP8 W8A8 + regional compile` (default), batched `BS=4` (`1.37 s/img`)**: **246 TFLOP/s**

Because a single SDXL image already performs ~335 trillion FLOPs (~97% inside the UNet), PyTorch already saturates the GPU at `BS=1–4`—unlike sub-millisecond vision detectors (e.g., SCRFD/ArcFace at ~1–2 ms) that are launch-bound unless packed into C++ batches of 32–64.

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
1. **The UNet is where quantization pays off; keep the VAE's `Conv2d` layers unquantized**:
   - The **UNet** is ~80% of VRAM and ~95% of inference time — it's where quantization actually pays off.
   - **Never quantize the VAE's `nn.Conv2d` layers** to FP8/INT8: the VAE is tiny (~170 MB), runs once per image, and quantizing its convolutions causes color banding, washed-out skin tones and blurred crochet/eyelet textures. `server.py` does call `quantize_` on the VAE, which is safe because `torchao` only converts `nn.Linear` and the VAE is almost entirely `Conv2d`.
   - **CLIP text encoders** run once (< 20 ms); quantizing them saves ~0.8 GB VRAM with almost zero speedup and can degrade prompt adherence.
2. **Weight-only quantization ≠ faster**:
   - A very common mistake is loading a model in INT8/FP8 via `bitsandbytes` expecting a 2× speedup. **Weight-only** quantization only shrinks VRAM — during each matmul, the GPU must unpack 8-bit weights back to `bf16`/`fp16` before multiplying, which often makes SDXL **slower** than native `bf16` on fast GPUs.
   - To actually run **faster**, both weights **and** activations must run in 8-bit (**W8A8**) on Blackwell's native FP8 Tensor Cores (via `torchao` + `torch.compile`, or NVIDIA TensorRT).
3. **Why FP8 beats INT8 for SDXL on Blackwell**:
   - Diffusion UNets have wide activation ranges across denoising timesteps. Because FP8 (`E4M3`) keeps a 4-bit exponent, it represents both tiny and large numbers accurately without needing an offline calibration dataset.
   - INT8 uses rigid uniform steps, so getting good visual quality requires calibration (e.g., SmoothQuant / PTQ) to tame outlier channels.

#### Quantization Options in `server.py` (`INT8 Weight-Only` vs. `FP8 W8A8 + torch.compile`)
`server.py` exposes `SDXL_QUANTIZATION` (`int8_weight_only`, `fp8_weight_only`, `fp8_w8a8`, `none`) and `SDXL_COMPILE` (`false` / `true`) alongside `vae.enable_tiling()` and `vae.enable_slicing()`:
- **Fallback without FP8 Tensor Cores or a C compiler (`SDXL_QUANTIZATION=int8_weight_only`, `SDXL_COMPILE=false`)**: Cuts model VRAM from `7.81 GB` → **`4.43 GB`** and peak VRAM from `10.12 GB` → **`5.02 GB`** (**50.4% less VRAM**, not measured on an 8 GB card: below 11 GB total VRAM the server switches to CPU offload, which is slower), zero warmup, close to BF16 (`PSNR 26.4 dB`), at **`2.34 s`** steady-state.
- **Default (`SDXL_QUANTIZATION=fp8_w8a8`, `SDXL_COMPILE=true`)**: Applies `Float8DynamicActivationFloat8WeightConfig` (`PerRow`, with `set_inductor_config=False` to avoid slow `max_autotune` stalls) to the Linear layers inside the UNet transformer blocks, plus `Float8WeightOnlyConfig` on CLIP & VAE, then compiles those blocks (Section 3.6). Measured: **`2.16 s`** solo, **`1.37 s/img`** at `BS=4`, **`5.06 GB`** peak VRAM, `PSNR 27.9 dB` vs BF16 (Experiment 7).
- **Why `torchao` INT8 cannot export directly to ONNX/TensorRT**: `torchao` replaces `nn.Linear` weights with custom PyTorch `AffineQuantizedTensor` subclasses that `torch.onnx.export` cannot serialize. Using ONNX + TensorRT for INT8/FP8 requires exporting the FP16/BF16 UNet to ONNX and quantizing/compiling via NVIDIA ModelOpt (`QDQ`) + `trtexec` with dynamic shape profiles for all 9 aspect ratios. Because pure PyTorch `FP8 W8A8` with regional compile already runs every aspect ratio at about `2.2 s` solo and `1.37 s/img` batched in `~5 GB`, ONNX/TensorRT is unnecessary unless squeezing the last ~10–15% at fixed resolutions.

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

### 3.6 Dynamic Shapes, `torch.compile` Warmup & Aspect-Ratio Bucketing

#### What "Dynamic Shapes" Mean in SDXL
Every UNet forward pass receives two tensors whose dimensions vary between requests:
- **Latent tensor**: `[2 × B, 4, H/8, W/8]` (the `2×` is CFG cond + uncond)
- **Text context tensor**: `[2 × B, 77 × N, 2048]`

Three user-driven axes change tensor shapes dynamically:
1. **Prompt length (`77 × N`)**: Short prompt (≤75 tokens → `77`), medium (76–150 → `154`), long (151–225 → `231`).
2. **Resolution / aspect ratio (`H/8, W/8`)**: `2:3` (`152×104`), `1:1` (`128×128`), `16:9` (`96×168`), plus arbitrary `/v1` sizes (`512–1536`).
3. **Batch size (`B`)**: Solo (`B=1` → UNet `2`) vs. coalesced burst (`B=4` → UNet `8`).

#### Is `torch.compile` Warmup Per Generation or Universal?
- **Not per generation**: Once compiled for a given shape, every subsequent generation with that shape runs immediately at **`1.41 s`** (zero warmup) for the lifetime of the server.
- **Not universal across arbitrary shapes**: With static `torch.compile`, each unseen `(B, H/8, W/8, 77×N)` tuple triggers a one-time compile (~15–20 s with warm disk cache, ~1–2 min cold).
- **Why changing aspect ratios hurts `FP8 W8A8` specifically**: FP8 itself does *not* care about aspect ratios, **but `FP8 W8A8` requires `torch.compile` to be fast** (`1.41 s` compiled vs. `5.80 s` eager, 2.5× slower than INT8 WO). PyTorch's default `torch._dynamo.config.cache_size_limit` is **`8`**: once a server sees >8 distinct shapes across resolutions/batch sizes/chunks, PyTorch stops compiling and **silently falls back to `5.80 s` eager FP8**. *(Measured later with whole-UNet compile on PyTorch 2.11: after the second resolution compiled, the third (`1344×768`) ran without another compile, so PyTorch can generalize resolution by itself. New batch sizes and prompt lengths were not measured that way.)*
- **Contrast with `INT8 Weight-Only` (`SDXL_COMPILE=false`)**: Runs in eager mode at `2.34 s` on every shape with **0 s** compile warmup and **zero fallback risk**.

#### The Fix in `server.py`: Regional Compile
`pipe.unet.compile_repeated_blocks(dynamic=True)` compiles only the 70 `BasicTransformerBlock`s, where all the FP8 W8A8 layers are:
1. **Two graphs instead of one per shape**: the blocks come in two widths (640 and 1280) and share compiled code. Batch size, resolution and prompt chunks stay symbolic, so new shapes do not recompile and `/v1` can keep accepting any multiple of 64. No bucket snapping or resizing is needed.
2. **Only compiled layers are quantized to W8A8**: `proj_in`/`proj_out` sit outside the blocks, and eager W8A8 is slow, so `_unet_large_linear_filter` leaves them in BF16.
3. **Warm-up before ready**: `_warm_up_compiled_unet` runs two 1-step passes (one with CFG, one at `cfg_scale=1.0`, which runs the UNet at batch 1) before `/health` returns `200`, so no user waits for a compile.
4. **A C compiler is required at runtime**: `torch.compile` builds small kernel launchers, so the Docker image installs `g++`. Without it the model fails to load.

The trade-off is solo latency: `2.16 s` instead of the `1.41 s` of a whole-UNet compile (Experiment 7). An earlier proposal, **not implemented**, was to keep whole-UNet compile and snap every request to a fixed set of aspect-ratio buckets, resizing afterwards; it needs minutes of compilation per graph on a cold cache.

### 3.7 Compilers, ONNX & Serving Runtimes: OpenAI Triton vs. ONNX/TensorRT vs. NVIDIA Triton
- **OpenAI Triton** *(bundled with PyTorch as `triton`)*: GPU kernel compiler used under the hood by `torch.compile` to fuse PyTorch ops and FP8 activation quantization into single Blackwell Tensor Core kernels (`1.41 s` FP8 W8A8, `1.79 s` BF16).
- **ONNX + ONNX Runtime (`CUDAExecutionProvider`) — Not recommended for SDXL**:
  - Offers **no speedup** over PyTorch `FP8 W8A8 + torch.compile` (`1.41 s`).
  - Requires exporting 4 separate ONNX graphs (with `>2 GB` external UNet weights), loses Diffusers' built-in VAE tiling/slicing and 1-line model swaps, and cannot export `torchao` INT8/FP8 subclasses directly.
  - On a shared GPU, ORT's `BFCAllocator` adds a **second independent CUDA caching allocator** competing with PyTorch/TensorRT allocators, increasing cross-model OOM risk.
- **ONNX → NVIDIA TensorRT (`.engine`) — High cost for small gain on SDXL**:
  - Even with 8 fixed aspect ratios, SDXL's latent grid spans `H/8 ∈ [80, 168]` and `W/8 ∈ [96, 192]`. Using **1 wide dynamic profile** reserves TensorRT activation workspace for the worst-case bounding box (`168×192` = `1344×1536`, **2× more pixels than any real 1 MP SDXL image**), wasting shared VRAM; using **8 separate optimization profiles** requires 15–45 min builds per checkpoint/LoRA change and explicit profile management.
  - Out-of-range shapes (e.g., a 3-chunk `231`-token prompt) cause hard runtime errors; VAE tiling, 75-token CLIP chunking, and the 25-step DPM++ 2M Karras loop still require Python anyway.
  - `.engine` binaries are locked to one exact GPU (`sm_120`) and TensorRT version, for only ~`0.15–0.30 s` speedup over `1.41 s` PyTorch FP8 (`~1.1–1.25 s`). *(Note: If TensorRT is ever used, **FP8 beats INT8** inside TensorRT as well, because FP8 needs minimal calibration while INT8 needs SmoothQuant/PTQ across timesteps to avoid texture degradation.)*
- **NVIDIA Triton Inference Server** *(different tool from OpenAI Triton)*: A C++ multi-model serving platform over KServe v2 gRPC/HTTP with priority queues, dynamic batching, and explicit model load/unload. Overkill for a standalone 1-model server, **but the right unified GPU coordinator when co-locating SDXL with FluxRT, Live VTON, and Fashion VTON on the same GPU** (see Section 7).

---

## 4. FastAPI Concurrency, Async vs. Threads & Timeout Safety

### 4.1 Why `--workers 1` is Mandatory
Each uvicorn worker is a separate OS process. Running `--workers 4` would load **4 separate copies** of SDXL into VRAM (4× startup time, 4× VRAM). For GPU inference, always run `--workers 1` per GPU.

### 4.2 Event Loop, Worker Threads & Off-Loop Encoding
FastAPI runs on Python's single-threaded `asyncio` event loop:
- **Never block the event loop**: Calling `state.pipe(...)` or CPU-heavy Pillow PNG encoding directly inside an `async def` stalls `/health`, `/metrics`, and incoming requests.
- **Our pattern**:
  - `lifespan` starts `batch_scheduler.start()` and `_load_pipeline()` via `asyncio.create_task(asyncio.to_thread(_load_pipeline))` and `yield`s immediately. Port `8009` opens right away, `/health` genuinely reports `503 {"status": "loading"}` while loading, and flips to `200 {"status": "ok"}` once ready (or `500` if `SDXL_REQUIRE_CUDA=true` and no GPU is visible).
  - GPU inference (`_infer_batch_sync`) runs inside `await asyncio.to_thread(...)`.
  - Pillow JPEG/PNG/WebP encoding (`_encode_image_async`) **also** runs inside `await asyncio.to_thread(...)` *after* the GPU batch finishes, so CPU encoding overlaps with the next GPU batch and never stalls the event loop.

### 4.3 Priority Dynamic Micro-Batching (`_BatchScheduler`), Error Isolation & Backpressure
StyleGenAI's HTTP clients enforce a **60-second timeout** and rotate/retry on failure. To maximize throughput without risking timeout pileups or cross-request failures:

1. **Bounded queue (`SDXL_MAX_QUEUE_DEPTH = 16`)**: Counted in **images**, so a request with `samples=4` takes 4 slots. If it would push active + waiting images past 16, it gets an immediate `503` instead of stalling past 60 s. An idle server always accepts one request. Slots are reserved before the first `await`, so a burst cannot slip past the limit.
2. **Two priority lanes**: Interactive Stability routes (`/v2beta`, `/v1`) run at priority `0`; bulk `POST /batch` requests run at priority `1` in waves of up to `SDXL_MAX_BATCH_SIZE` images, yielding between waves so bulk jobs never starve live StyleGenAI traffic.
3. **Shape-compatible dynamic micro-batching**: `_BatchScheduler` pops the highest-priority live job and coalesces compatible queued jobs matching `(width, height, steps, cfg_scale, num_chunks)` up to `SDXL_MAX_BATCH_SIZE` (default `4`) within `SDXL_BATCH_WAIT_MS` (default `25 ms`). Including `num_chunks` in the shape key keeps batched CLIP embeddings identical in length to solo runs, and each sample receives its own `torch.Generator` seeded with `seed + i`, in solo and batched runs alike.
4. **Disconnect checks (`await request.is_disconnected()`)**: Checked both when draining the queue and immediately before starting GPU work; abandoned requests return `499` and consume zero GPU time.
5. **Batch error isolation**: Inputs are validated before enqueueing. If a multi-item GPU batch fails (e.g., OOM), the scheduler clears CUDA cache and retries each job individually so one bad request never fails other callers in the same batch.
6. **`gpu_lock = threading.Lock()`**: Guarantees strict mutual exclusion around `state.pipe(...)` (diffusers schedulers mutate internal state and are not thread-safe).
7. **Horizontal multi-GPU scaling**: Because a single SDXL instance saturates one GPU cleanly at ~`5 GB` VRAM, scaling past 1 GPU is done by running 1 container per GPU (`device_ids: ["0"]`, `["1"]`, `["2"]`) behind nginx for linear 3× throughput without code complexity.
8. **Single API key in StyleGenAI**: Set only `STABILITYAI_API_KEY_1` (not 20 keys) when targeting a self-hosted server so a single slow request doesn't trigger 20 immediate retries.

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

### Experiment 5: FP8 vs. INT8 vs. BF16 (`RealVisXL V5.0` + VAE Tiling/Slicing, Idle GPU 1)
Script: [benchmarks/bench_fp8_vs_int8.py](../benchmarks/bench_fp8_vs_int8.py) · Log: [benchmarks/logs/bench_fp8_vs_int8.log](../benchmarks/logs/bench_fp8_vs_int8.log)

| Configuration | Quantize Time | Model VRAM | Peak VRAM | 1st Render | Steady Render | MAE vs BF16 | PSNR vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 + VAE Tiling | — | 7.81 GB | 8.42 GB | 2.29 s | 1.85 s | 0.00 | ∞ |
| **INT8 WO (ALL + Tiling)** | 0.43 s | 4.43 GB | **5.03 GB** | 2.35 s | 2.34 s | **5.82** | **26.4 dB** |
| FP8 WO (ALL + Tiling) | 0.30 s | 4.44 GB | 5.04 GB | 2.52 s | 2.51 s | 9.96 | 22.1 dB |
| FP8 W8A8 PerRow (eager) | 0.33 s | 4.43 GB | 5.04 GB | 5.82 s | 5.80 s | 13.16 | 19.9 dB |
| **FP8 W8A8 PerRow + `torch.compile`** | 0.32 s | **4.43 GB** | **5.04 GB** | 17.67 s *(warm cache)* | **1.41 s** | 12.99 | 20.1 dB |

- **Takeaway**: In eager mode, **INT8 Weight-Only** beats FP8 on both speed (`2.34 s` vs `2.51 s`) and BF16 fidelity (`26.4 dB` vs `22.1 dB`). With `torch.compile` (`set_inductor_config=False`), **FP8 W8A8 PerRow** activates Blackwell's native FP8 Tensor Cores and drops latency to **`1.41 s`** (**-40% vs INT8 WO**, **-24% vs BF16**) at the same **`5.04 GB`** peak VRAM.

### Experiment 6: Dynamic Batching Throughput, VRAM & Parity (`INT8 WO + VAE Tiling`)
Script: [benchmarks/bench_batching.py](../benchmarks/bench_batching.py) · Log: [benchmarks/logs/bench_batching.log](../benchmarks/logs/bench_batching.log)

| Batch Size | Wall Time | Amortized `s/img` | Throughput | Peak VRAM | Parity vs Solo (`seed=42`) |
|---:|---:|---:|---:|---:|---|
| 1 | 2.33 s | 2.33 s | 0.43 img/s | 5.02 GB | reference |
| 2 | 4.05 s | 2.02 s | 0.49 img/s (+14%) | 5.03 GB | MAE 6.87, 26.2 dB |
| **4** | 7.92 s | **1.98 s** | **0.50 img/s (+16%)** | **5.62 GB** | MAE 6.64, 26.5 dB |
| 8 | 15.69 s | 1.96 s | 0.51 img/s (+19%) | 6.81 GB | MAE 3.68, 30.5 dB |

- **Live HTTP burst (4 parallel `/v2beta` requests)**: Automatically coalesced into 1 GPU batch of 4 (`queue_ms=0–2 ms`, `7.99 s` wall = `2.00 s/img`).
- **`POST /batch` (3 valid + 1 invalid prompt)**: Upfront validation isolated the empty prompt error and ran the 3 valid prompts in 1 GPU batch (`6.24 s`, `succeeded=3, failed=1`).
- **Why +16–19% rather than 2–4×?** Unlike tiny sub-millisecond detectors (which are launch/memory-bound at batch 1), SDXL's 2.6B UNet at `832×1216` is already compute-bound at batch 1; batching still yields +16–19% throughput with modest VRAM growth (`5.02 → 5.62 GB` at BS=4).

### Experiment 7: Deployed FP8 (`FP8 W8A8 PerRow + Regional torch.compile`) vs. INT8 WO vs. BF16
Script: [benchmarks/bench_regional_compile.py](../benchmarks/bench_regional_compile.py). Loads the model through `server.py`; same prompt, seed `42`, `832×1216`, idle GPU, VAE tiling on.

| Configuration | Load + warm-up | BS=1 | BS=2 | BS=4 | BS=8 | Peak VRAM (BS=1 / BS=4) | PSNR vs BF16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FP8 W8A8 + regional compile** *(default)* | 18.3 s *(warm kernel cache)* | 2.16 s | 2.88 s | **5.46 s (1.37 s/img)** | 11.05 s | **5.06 / 5.61 GB** | **27.9 dB** |
| INT8 WO | 8.8 s | 2.33 s | 4.13 s | 7.93 s (1.98 s/img) | 15.74 s | 5.02 / 5.62 GB | 26.4 dB |
| BF16 | 8.3 s | **1.84 s** | 3.38 s | 6.32 s (1.58 s/img) | 12.79 s | 8.42 / 9.03 GB | reference |

- **vs. INT8 WO**: 7% faster solo, **31% faster at BS=4**, same VRAM, and closer to BF16.
- **Zero recompiles** after warm-up across `1:1`, `16:9`, `21:9`, `9:21`, `960×1088`, `512×512`, batch 1–8, 1–3 prompt chunks and `cfg_scale` 0–6.
- **Solo is not GPU-bound**: `512×512` takes 2.01 s against 2.16 s for `832×1216`, so most of the solo time is Python and kernel-launch overhead of the uncompiled outer UNet. That is why batching gains +58% here but only +16% with INT8, and why BF16 is still faster for a single image.
- **Whole-UNet compile** (Experiment 5) reaches `1.41 s` solo, but with a cold cache the first resolution took 144 s and the second 363 s to compile, and one `dynamic=True` whole-UNet graph had not finished after about 9 minutes. Regional compile took about 15 s cold.

### Broader Open-Weight Model Ranking (Priority: 1. Free → 2. Less VRAM → 3. Quality → 4. Speed)

| Rank | Model | 1. Free Commercial | 2. Peak VRAM | 3. Quality | 4. Gen Time |
|---|---|---|---:|---|---:|
| **#1 Winner** | **`SG161222/RealVisXL_V5.0` (`FP8 W8A8 + regional compile + VAE tiling`)** *(deployed)* | Open RAIL++-M (\$0) | **5.06 GB** *(measured)* | High (crisp fabric, natural lighting, chunked long prompts) | **2.16 s**, `1.37 s/img` batched *(measured)* |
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

---

## 7. Multi-Model Shared-VRAM Architecture (Triton + FluxRT + VTON + SDXL)

When deploying SDXL alongside **FluxRT**, **Live VTON**, and **Fashion VTON** in the **same GPU VRAM** (e.g., a shared 96 GB RTX PRO 6000 Blackwell), cutting SDXL to **`~5.02–5.04 GB`** peak VRAM leaves ~90 GB for the other models—but introduces two system-level hazards: **CUDA allocator hoarding (cross-model OOMs)** and **SM compute contention (tail-latency spikes on real-time Live VTON / FluxRT)**.

### 7.1 Recommended Multi-Model Serving Blueprint
Use **NVIDIA Triton's multi-backend repository**—do **not** force SDXL into ONNX or TensorRT just because FluxRT uses TensorRT:

```text
StyleGenAI (/v2beta, /v1, /batch) ──► Thin FastAPI Adapter (CPU: auth, form/JSON, Pillow encode)
                                                    │ gRPC
                                                    ▼
                    ┌────────────────────────────────────────────────────────┐
                    │         NVIDIA Triton Inference Server (Blackwell)     │
                    │  • Compute shares set by NVIDIA MPS, not by Triton     │
                    │    (Triton priorities only apply within one model)     │
                    │  • Explicit Model Control (load/unload if VRAM tight)  │
                    │  • Unified Prometheus /metrics + /v2/health/ready      │
                    ├──────────────────┬──────────────────┬──────────────────┤
                    │ flux_rt          │ live_vton &      │ sdxl_realvis     │
                    │ (TensorRT        │ fashion_vton     │ (Python Backend: │
                    │  backend)        │ (TRT / Python)   │  PyTorch + FP8   │
                    │                  │                  │  or INT8, ~5 GB) │
                    └──────────────────┴──────────────────┴──────────────────┘
```

### 7.2 Shared-VRAM & Compute Contention Safeguards
1. **Prevent PyTorch allocator hoarding**: Set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` in every PyTorch service and enforce per-model VRAM ceilings (`torch.cuda.set_per_process_memory_fraction`, e.g., `~7.5 GB` cap for SDXL on 96 GB). Always leave **10–15% (~10–14 GB) free VRAM headroom** for per-process CUDA contexts (`~0.5–1.0 GB` each), TensorRT workspaces, and simultaneous activation spikes.
2. **Protect real-time p99 latency on Live VTON & FluxRT**: During live benchmarks on GPU 1, a competing 100%-util GPU workload slowed SDXL **2.3×** (`2.34 s → 5.41 s`, `1.85 s → 4.42 s`). Mitigate contention by:
   - Not relying on **Triton priority queues** for this: they order requests within one model, not between models, and Triton has no GPU-percentage setting.
   - Keeping **`SDXL_MAX_BATCH_SIZE=2`** when tightly co-located (`5.03 GB` peak — only `+0.01 GB` over solo, +14% throughput, and `~4 s` GPU hold time instead of `7.9–15.7 s`).
   - Using the default **`FP8 W8A8 + regional compile`**: at `BS=2` it holds the GPU for `2.88 s` against `4.13 s` for `INT8 WO`.
   - Using **NVIDIA MPS** (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`) with every model on the same MPS server (with SDXL at 20%, a busy neighbour slowed 11% on the shared server and 48% outside it), or placing real-time models (FluxRT + Live VTON) on separate GPUs from batch models (SDXL + Fashion VTON) across the 3-GPU host.

### 7.3 Final Design Decision Matrix: What Wins vs. What Breaks

| Choice | Verdict | Why / What Breaks |
|---|---|---|
| **Thin FastAPI → Triton (Python Backend) + `FP8 W8A8 PerRow + regional torch.compile` + VAE tiling** | **★ Best Production Choice** | **`2.16 s`** solo, **`1.37 s/img`** at `BS=4`, **`5.06 GB`** peak VRAM, no stalls after the startup warm-up, any resolution (`compile_repeated_blocks(dynamic=True)`, `set_inductor_config=False`). `server.py` runs this model configuration today; the Triton layer is in `docker-compose.triton.yml` (SDXL only; the VTON models stay in their own containers). |
| **Same Triton Python Backend + `INT8 Weight-Only` (eager, no compile)** | **★ Best Fallback** | **`2.34 s`** (`1.98 s/img` @ `BS=4`), **`5.02 GB`**, `26.4 dB` PSNR vs BF16, **0 s** compile warmup: best if Triton frequently unloads/reloads SDXL, or on GPUs without FP8 Tensor Cores. |
| `INT8 W8A8` (PyTorch / `torchao`) | **Breaks** | Eager is **11× slower (`23.19 s`)**; compiled **crashes** (`size(0) needs > 16, got 2`) on CFG batch-2 conditioning layers and risks texture degradation without SmoothQuant calibration. |
| Eager `FP8 WO` / Eager `FP8 W8A8` (no compile) | **Dominated** | Eager `FP8 WO` is slower (`2.51 s`) and lower fidelity (`22.1 dB`) than `INT8 WO`; eager `FP8 W8A8` is **2.5× slower (`5.80 s`)** without kernel fusion. |
| `torchao` with default `set_inductor_config=True` + compile | **Breaks** | Enables `max_autotune` across 700+ UNet layers, stalling compilation for 5–15+ minutes. Always pass `set_inductor_config=False`. |
| `torchao` INT8/FP8 → `.onnx` | **Breaks** | `torch.onnx.export` cannot serialize `torchao` tensor subclasses (`AffineQuantizedTensor`/`Float8Tensor`). |
| ONNX Runtime (`CUDAExecutionProvider`) in Triton | **Avoid** | No speedup over `1.41 s` PyTorch FP8, loses Diffusers VAE tiling, and introduces a competing CUDA `BFCAllocator` on shared VRAM. |
| TensorRT `.engine` for SDXL on shared GPU | **Avoid** | Requires 4 FP16 ONNX exports + ModelOpt QDQ + 15–45 min `sm_120` builds; wide profiles hoard worst-case bounding-box VRAM (`168×192`), out-of-range shapes crash, Python is still needed for scheduler/tiling, and speedup is only ~`0.2 s`. |
| Unquantized `BF16` (`10.12 GB`) | **Avoid** | Wastes ~5 GB of shared VRAM needed by FluxRT/VTON while being slower than compiled `FP8 W8A8` when batched (`1.58` vs `1.37 s/img`). It is still the fastest option in use for a single image (`1.84 s`). |
| Triton alone (no FastAPI adapter) or no priority/VRAM caps | **Breaks** | Breaks StyleGenAI's `/v2beta` & `/v1` REST contracts; unprioritized SDXL batches spike Live VTON/FluxRT latency by >2× under contention. |

### 7.4 Transferable Production Patterns Applied to `server.py`
Seven general high-throughput inference serving patterns verified in production GPU systems are implemented directly in [server.py](../server.py):
1. **Shape-keyed dynamic micro-batching** (`_BatchScheduler`: `(W, H, steps, cfg, num_chunks)` within `25 ms`).
2. **Off-loop CPU post-processing** (`_encode_image_async` via `asyncio.to_thread` so Pillow never stalls `/health` and overlaps with the next GPU pass).
3. **Fail-loud GPU guard** (`SDXL_REQUIRE_CUDA=true` in Docker fails `/health` with `500` instead of hanging on CPU).
4. **Batch blast-radius isolation** (upfront validation + solo retry fallback if a multi-item GPU batch fails).
5. **Priority workload isolation** (live `/v2beta` & `/v1` at priority `0`; bulk `/batch` waves at priority `1`).
6. **Queue vs. compute observability** (`GET /metrics` Prometheus histograms for queue, GPU infer, and CPU encode durations + batch counters).
7. **Solo-vs-batched numerical parity verification** (`benchmarks/bench_batching.py` verifies `seed=42` solo vs. batched PSNR `26.2–30.5 dB`).
