# Self-Hosted SDXL Architecture

This document shows the end-to-end architecture of [server.py](../server.py) configured for **low-VRAM (Blackwell `FP8 W8A8 + regional torch.compile` or `INT8 Weight-Only`, + VAE tiling/slicing) text-to-image generation with priority dynamic micro-batching**, compatible with StyleGenAI.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    subgraph Clients["Callers"]
        S1["StyleGenAI Live Traffic\ntrends.py / image_generator.py\nstability_service.py / production_render_service.py"]
        S2["StyleGenAI Concept Renders\nconcept_render_agent.py"]
        S3["Bulk Batch Callers\nOffline / Catalog Jobs"]
        PROM["Prometheus / Healthcheck"]
    end

    subgraph Server["Self-Hosted SDXL Service (uvicorn --workers 1, port 8009)"]
        AUTH["verify_token()\nBearer / X-API-Key + hmac.compare_digest"]
        V2["POST /v2beta/stable-image/generate/core\nmultipart/form-data -> raw JPEG/PNG/WebP bytes"]
        V1["POST /v1/generation/{engine_id}/text-to-image\nJSON -> base64 PNG artifacts"]
        BATCH["POST /batch\nJSON multi-prompt -> per-item results"]
        HEALTH["GET /health (503/200/500)\nGET /metrics (Prometheus)"]
        SCHED["_BatchScheduler (Bounded Queue MAX=16)\nPriority 0: /v2beta & /v1 | Priority 1: /batch\nCoalesce up to 4 images within 25 ms\nby (W, H, steps, cfg, num_chunks) + disconnect check"]
        GPU["Worker Thread (asyncio.to_thread)\n_infer_batch_sync() + gpu_lock\n+ solo fallback on batch failure"]
        ENC["Off-Loop CPU Encode (asyncio.to_thread)\n_encode_image_async() (Pillow)"]
    end

    subgraph GPU1["GPU 1 (CUDA_VISIBLE_DEVICES=1, RTX PRO 6000 Blackwell)"]
        PIPE["RealVisXL V5.0 (SDXL)\nFP8 W8A8 + regional compile (5.06 GB, 2.16 s)\nor INT8 Weight-Only (5.02 GB, 2.34 s)\nDPM++ 2M Karras + QKV Fusion\nchannels_last + VAE Tiling/Slicing"]
    end

    S1 -- "multipart form" --> AUTH
    S2 -- "JSON body" --> AUTH
    S3 -- "JSON batch" --> AUTH
    AUTH --> V2
    AUTH --> V1
    AUTH --> BATCH
    V2 -- "priority 0" --> SCHED
    V1 -- "priority 0" --> SCHED
    BATCH -- "priority 1 (waves)" --> SCHED
    SCHED --> GPU
    GPU --> PIPE
    GPU --> ENC
    PROM -. "instant (event loop)" .-> HEALTH
```

---

## 2. Startup, Dynamic Micro-Batching & Concurrency Lifecycle

```mermaid
sequenceDiagram
    participant Client as StyleGenAI / Batch Client
    participant Loop as FastAPI Event Loop
    participant Sched as _BatchScheduler Task
    participant Thread as Worker Thread (GPU 1)

    Note over Loop,Thread: Startup (lifespan)
    Loop->>Sched: batch_scheduler.start()
    Loop->>Thread: create_task(to_thread(_load_pipeline))
    Loop-->>Client: Port 8009 open immediately
    Client->>Loop: GET /health
    Loop-->>Client: 503 {"status": "loading"}
    Thread-->>Loop: state.ready = True (~4.41 GB model VRAM)
    Client->>Loop: GET /health
    Loop-->>Client: 200 {"status": "ok", "vram_allocated_gb": 4.41}

    Note over Loop,Thread: Batched Inference Request
    Client->>Loop: Concurrent POST /v2beta, /v1, or /batch
    Loop->>Loop: verify_token() + validate inputs + pending < 16 check
    Loop->>Sched: submit(priority=0 interactive / priority=1 bulk)
    Sched->>Sched: Pop highest-priority live job; coalesce matching shape up to 4 images within 25 ms
    Sched->>Sched: Filter disconnected clients (499)
    Sched->>Thread: asyncio.to_thread(_infer_batch_sync, live_batch)
    Thread->>Thread: with gpu_lock, torch.inference_mode() (solo retry fallback on error)
    Thread-->>Sched: list[list[PIL.Image]] (GPU immediately free for next batch)
    Sched-->>Loop: Resolve each caller's Future
    Loop->>Thread: asyncio.to_thread(_encode_image) (off-loop Pillow)
    Loop-->>Client: Raw bytes (v2beta) or JSON base64 (v1 / batch)
```

---

## 3. Low-VRAM Batched Inference Pipeline (Inside `_infer_batch_sync`)

```mermaid
flowchart TD
    P["Batch of B Prompts + Negative Prompts\n(matching W, H, steps, cfg, num_chunks)"] --> TOK["Batched Chunked CLIP Tokenization\n75-token blocks -> [B * N, 77]"]
    TOK --> ENC["Dual CLIP Encoders (INT8 / FP8 Linear)\nCLIP ViT-L/14 (768) + OpenCLIP bigG (1280)"]
    ENC --> EMB["Concatenated Embeddings\n[B, 77*N, 2048] + Pooled [B, 1280]"]
    SEED["Per-Item Seeds\nlist[torch.Generator] (CUDA)"] --> NOISE["Gaussian Latent Noise\n[B, 4, H/8, W/8]"]
    EMB --> UNET["SDXL UNet (FP8 W8A8 + regional compile or INT8 WO)\nchannels_last, QKV fused\nDPM++ 2M Karras (25 steps, CFG 6.0)"]
    NOISE --> UNET
    UNET --> VAE["fp16-fix VAE Decoder\n(tiling + slicing enabled)"]
    VAE --> IMG["Off-Loop Pillow Encoder\nJPEG (q=92, 4:4:4) / PNG / WebP"]
```

---

## 4. Key Architecture Decisions

| Layer | Choice | Why |
|---|---|---|
| **Model** | `SG161222/RealVisXL_V5.0` + `madebyollin/sdxl-vae-fp16-fix` | Best fashion/textile realism in benchmarks; 100% compatible with StyleGenAI's CFG & steps |
| **Quantization & VRAM** | `FP8 W8A8 PerRow + regional torch.compile` (default: `5.06 GB` peak, `2.16 s` solo, **`1.37 s/img`** at `BS=4`) or `INT8 Weight-Only` (`5.02 GB` peak, `2.34 s`, zero warmup) + `vae.enable_tiling()` / `enable_slicing()` | Cuts peak VRAM by 50% vs BF16 (`10.12 GB` → `~5.03 GB`); `FP8 W8A8 + compile` unlocks native Blackwell FP8 Tensor Cores (-31% vs INT8 WO at `BS=4`), and compiling only the transformer blocks avoids recompiles on new shapes |
| **Long Prompts** | `_encode_long_prompt_batch()` (75-token chunking) | Prevents CLIP truncation past 77 tokens and encodes an entire batch in one GPU CLIP pass |
| **Dynamic Batching** | `_BatchScheduler` (`SDXL_MAX_BATCH_SIZE=4`, `SDXL_BATCH_WAIT_MS=25`, shape-keyed by `(W, H, steps, cfg, num_chunks)`) | Coalesces concurrent bursts (+58% throughput at `BS=4` with the FP8 default, `1.37 s/img`; +16% with INT8) while keeping output parity with solo runs |
| **Workload Isolation** | Priority `0` (`/v2beta`, `/v1`) ahead of Priority `1` (`/batch` waves) + solo-retry batch error fallback | Bulk `/batch` jobs yield between waves so live StyleGenAI requests never starve, and one failing item cannot poison other callers |
| **Non-Blocking I/O** | `--workers 1`, `asyncio.to_thread` for GPU inference **and** Pillow `_encode_image_async` | One model copy in VRAM; `/health` and `/metrics` never block; CPU image encoding overlaps with the next GPU batch |
| **Fail-Loud Safety** | Fail-closed `SDXL_API_TOKEN` (`hmac.compare_digest`) + `SDXL_REQUIRE_CUDA=true` in Docker | Rejects unauthenticated calls (`401`) and fails `/health` (`500`) instead of silently falling back to CPU |
| **Observability** | `GET /metrics` (Prometheus text format) + `GET /health` | Tracks queue wait vs. GPU infer vs. CPU encode histograms, batch sizes, fallbacks, request counters, and GPU VRAM |
