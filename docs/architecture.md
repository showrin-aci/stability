# Self-Hosted SDXL Architecture

This document shows the end-to-end architecture of [server.py](../server.py) configured for **low-VRAM (`INT8 Weight-Only` + VAE tiling/slicing) text-to-image generation** compatible with StyleGenAI.

---

## 1. High-Level System Architecture

```mermaid
flowchart LR
    subgraph StyleGenAI["StyleGenAI Backend"]
        S1["trends.py / image_generator.py\nstability_service.py\nproduction_render_service.py"]
        S2["concept_render_agent.py"]
    end

    subgraph Server["Self-Hosted SDXL Service (uvicorn --workers 1, port 8009)"]
        AUTH["verify_token()\nBearer + hmac.compare_digest"]
        V2["POST /v2beta/stable-image/generate/core\nmultipart/form-data -> raw JPEG/PNG bytes"]
        V1["POST /v1/generation/{engine_id}/text-to-image\nJSON -> base64 PNG artifacts"]
        HEALTH["GET /health\nunauthenticated 503/200/500"]
        Q["Bounded Async Queue\nMAX_QUEUE_DEPTH=4 + queue_lock\n+ request.is_disconnected()"]
        GPU["Worker Thread (asyncio.to_thread)\ngpu_lock + torch.inference_mode()"]
    end

    subgraph GPU1["GPU 1 (CUDA_VISIBLE_DEVICES=1, RTX PRO 6000 Blackwell)"]
        PIPE["RealVisXL V5.0 (SDXL)\nBF16 + INT8 Weight-Only (Linear)\nDPM++ 2M Karras + QKV Fusion\nchannels_last + VAE Tiling/Slicing"]
    end

    S1 -- "multipart form" --> AUTH
    S2 -- "JSON body" --> AUTH
    AUTH --> V2
    AUTH --> V1
    V2 --> Q
    V1 --> Q
    Q --> GPU
    GPU --> PIPE
    HEALTH -. "instant (event loop)" .-> Server
```

---

## 2. Startup & Request Concurrency Lifecycle

```mermaid
sequenceDiagram
    participant Client as StyleGenAI / Docker
    participant Loop as FastAPI Event Loop
    participant Thread as Worker Thread (GPU 1)

    Note over Loop,Thread: Startup (lifespan)
    Loop->>Thread: create_task(to_thread(_load_pipeline))
    Loop-->>Client: Port 8009 open immediately
    Client->>Loop: GET /health
    Loop-->>Client: 503 {"status": "loading"}
    Thread-->>Loop: state.ready = True (~4.4 GB model VRAM)
    Client->>Loop: GET /health
    Loop-->>Client: 200 {"status": "ok", "vram_allocated_gb": 4.43}

    Note over Loop,Thread: Inference Request
    Client->>Loop: POST /v2beta/... or /v1/... (Bearer token)
    Loop->>Loop: verify_token() + pending < 4 check
    Loop->>Loop: acquire queue_lock (async, non-blocking)
    Loop->>Loop: check request.is_disconnected()
    Loop->>Thread: asyncio.to_thread(_infer_sync)
    Thread->>Thread: with gpu_lock, torch.inference_mode()
    Thread-->>Loop: PIL Image(s)
    Loop-->>Client: Raw JPEG bytes (v2beta) or JSON base64 PNG (v1)
```

---

## 3. Low-VRAM Inference Pipeline (Inside `_infer_sync`)

```mermaid
flowchart TD
    P["Prompt + Negative Prompt\n(arbitrary length)"] --> TOK["Chunked CLIP Tokenization\n75-token blocks -> [BOS] + 75 + [EOS]"]
    TOK --> ENC["Dual CLIP Encoders (INT8 Linear)\nCLIP ViT-L/14 (768) + OpenCLIP bigG (1280)"]
    ENC --> EMB["Concatenated Embeddings\n[1, 77*N, 2048] + Pooled [1, 1280]"]
    SEED["Optional Seed\ntorch.Generator (CUDA)"] --> NOISE["Gaussian Latent Noise\n[1, 4, H/8, W/8]"]
    EMB --> UNET["SDXL UNet (INT8 Linear, channels_last, QKV fused)\nDPM++ 2M Karras (25 steps, CFG 6.0)"]
    NOISE --> UNET
    UNET --> VAE["fp16-fix VAE Decoder\n(tiling + slicing enabled)"]
    VAE --> IMG["Pillow Encoder\nJPEG (q=92, 4:4:4) or PNG"]
```

---

## 4. Key Architecture Decisions

| Layer | Choice | Why |
|---|---|---|
| **Model** | `SG161222/RealVisXL_V5.0` + `madebyollin/sdxl-vae-fp16-fix` | Best fashion/textile realism in benchmarks; 100% compatible with StyleGenAI's CFG & steps |
| **Memory Footprint** | `INT8 Weight-Only` (`torchao`) + `vae.enable_tiling()` + `vae.enable_slicing()` | Cuts model VRAM from `7.81 GB` → `~4.43 GB` and peak VRAM from `10.12 GB` → `~5.5–6.7 GB` with BF16-identical image quality |
| **Long Prompts** | `_encode_long_prompt()` (75-token chunking) | Prevents CLIP from truncating lighting, framing, and fabric-weave instructions past 77 tokens |
| **Scheduler** | `DPMSolverMultistepScheduler` (`use_karras_sigmas=True`) | Crisp micro-detail in 25 steps (`~2.6–2.7 s`/image on GPU 1) |
| **Concurrency** | `--workers 1` + `queue_lock` (`asyncio.Lock`) + `gpu_lock` (`threading.Lock`) | One model copy in VRAM, `/health` never blocks, abandoned timed-out requests skip GPU work |
| **Auth** | `Authorization: Bearer` via `hmac.compare_digest` | Constant-time token check on all generation routes; `/health` stays open for probes |
