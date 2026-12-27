import asyncio
import base64
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hmac
import io
import json
import logging
import os
from pathlib import Path
import secrets
import threading
import time
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv

# Load local .env before importing torch so CUDA_VISIBLE_DEVICES and SDXL_API_TOKEN
# work in native uvicorn runs without overriding explicit process/Docker env vars.
load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

from diffusers import (
    AutoencoderKL,
    DPMSolverMultistepScheduler,
    StableDiffusionXLPipeline,
)
from fastapi import Depends, FastAPI, Form, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
import numpy as np
from PIL import Image
from pydantic import BaseModel, Field
import torch
from torchao.quantization import (
    Float8DynamicActivationFloat8WeightConfig,
    Float8WeightOnlyConfig,
    Int8WeightOnlyConfig,
    PerTensor,
    quantize_,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


SDXL_MODEL_ID = os.getenv("SDXL_MODEL_ID", "SG161222/RealVisXL_V5.0")
SDXL_VAE_ID = os.getenv("SDXL_VAE_ID", "madebyollin/sdxl-vae-fp16-fix")
SDXL_API_TOKEN = (os.getenv("SDXL_API_TOKEN") or os.getenv("SDXL_API_KEY") or "").strip()
SDXL_DEFAULT_STEPS = int(os.getenv("SDXL_DEFAULT_STEPS", "25"))
SDXL_DEFAULT_CFG = float(os.getenv("SDXL_DEFAULT_CFG", "6.0"))
SDXL_QUANTIZATION = os.getenv("SDXL_QUANTIZATION", "fp8_w8a8").strip().lower()
SDXL_COMPILE = _env_bool("SDXL_COMPILE", True)
SDXL_REQUIRE_CUDA = _env_bool("SDXL_REQUIRE_CUDA", False)
SDXL_MAX_QUEUE_DEPTH = max(1, int(os.getenv("SDXL_MAX_QUEUE_DEPTH", "16")))
SDXL_MAX_BATCH_SIZE = max(1, int(os.getenv("SDXL_MAX_BATCH_SIZE", "1")))
SDXL_BATCH_WAIT_MS = max(0, int(os.getenv("SDXL_BATCH_WAIT_MS", "25")))
# "local" runs the pipeline in this process; "triton" sends each GPU pass to an NVIDIA Triton server.
SDXL_BACKEND = os.getenv("SDXL_BACKEND", "local").strip().lower()
SDXL_TRITON_URL = os.getenv("SDXL_TRITON_URL", "localhost:8001")
SDXL_TRITON_TIMEOUT_S = float(os.getenv("SDXL_TRITON_TIMEOUT_S", "300"))
if SDXL_BACKEND not in ("local", "triton"):
    raise ValueError(f"Unsupported SDXL_BACKEND={SDXL_BACKEND!r}; expected 'local' or 'triton'")
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

# Backwards-compatible alias
MAX_QUEUE_DEPTH = SDXL_MAX_QUEUE_DEPTH

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("sdxl-server")


# ---------------------------------------------------------------------------
# Shared runtime state, locks & metrics
# ---------------------------------------------------------------------------

@dataclass
class _ModelState:
    pipe: Any = None
    device: str = "cpu"
    dtype: str = "float32"
    quantization: str = "none"
    compiled: bool = False
    gpu_name: str | None = None
    ready: bool = False
    load_error: str | None = None
    pending: int = 0
    pending_interactive: int = 0
    pending_bulk: int = 0


_DURATION_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


class _Histogram:
    def __init__(self, buckets: tuple[float, ...] = _DURATION_BUCKETS) -> None:
        self.buckets = buckets
        self.counts = [0] * (len(buckets) + 1)  # last slot is +Inf
        self.total = 0.0
        self.count = 0

    def observe(self, value: float) -> None:
        self.total += value
        self.count += 1
        for i, upper in enumerate(self.buckets):
            if value <= upper:
                self.counts[i] += 1
        self.counts[-1] += 1

    def render(self, name: str, help_text: str) -> list[str]:
        lines = [f"# HELP {name} {help_text}", f"# TYPE {name} histogram"]
        for i, upper in enumerate(self.buckets):
            lines.append(f'{name}_bucket{{le="{upper}"}} {self.counts[i]}')
        lines.append(f'{name}_bucket{{le="+Inf"}} {self.counts[-1]}')
        lines.append(f"{name}_sum {self.total:.6f}")
        lines.append(f"{name}_count {self.count}")
        return lines


class _Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total: dict[tuple[str, str], int] = {}
        self.batches_total = 0
        self.batch_images_total = 0
        self.batch_fallbacks_total = 0
        self.queue_duration = _Histogram()
        self.infer_duration = _Histogram()
        self.encode_duration = _Histogram()

    def inc_request(self, endpoint: str, status: str) -> None:
        with self._lock:
            key = (endpoint, status)
            self.requests_total[key] = self.requests_total.get(key, 0) + 1

    def observe_batch(self, batch_images: int, infer_s: float, had_fallback: bool = False) -> None:
        with self._lock:
            self.batches_total += 1
            self.batch_images_total += batch_images
            if had_fallback:
                self.batch_fallbacks_total += 1
            self.infer_duration.observe(infer_s)

    def observe_queue(self, queue_s: float) -> None:
        with self._lock:
            self.queue_duration.observe(queue_s)

    def observe_encode(self, encode_s: float) -> None:
        with self._lock:
            self.encode_duration.observe(encode_s)

    def render_prometheus(self) -> str:
        lines: list[str] = []
        with self._lock:
            lines.append("# HELP sdxl_requests_total Total generation requests by endpoint and status")
            lines.append("# TYPE sdxl_requests_total counter")
            for (ep, st), val in sorted(self.requests_total.items()):
                lines.append(f'sdxl_requests_total{{endpoint="{ep}",status="{st}"}} {val}')

            lines.append("# HELP sdxl_batches_total Total GPU inference batches executed")
            lines.append("# TYPE sdxl_batches_total counter")
            lines.append(f"sdxl_batches_total {self.batches_total}")

            lines.append("# HELP sdxl_batch_images_total Total images generated across all GPU batches")
            lines.append("# TYPE sdxl_batch_images_total counter")
            lines.append(f"sdxl_batch_images_total {self.batch_images_total}")

            lines.append("# HELP sdxl_batch_fallbacks_total Multi-item batches that fell back to solo retries")
            lines.append("# TYPE sdxl_batch_fallbacks_total counter")
            lines.append(f"sdxl_batch_fallbacks_total {self.batch_fallbacks_total}")

            lines.extend(self.queue_duration.render(
                "sdxl_queue_duration_seconds", "Time requests waited in the batch queue before GPU execution"
            ))
            lines.extend(self.infer_duration.render(
                "sdxl_infer_duration_seconds", "GPU batch inference execution duration"
            ))
            lines.extend(self.encode_duration.render(
                "sdxl_encode_duration_seconds", "Off-loop CPU image encoding duration"
            ))

        lines.append("# HELP sdxl_pending_requests Current queued/active images by priority lane")
        lines.append("# TYPE sdxl_pending_requests gauge")
        lines.append(f'sdxl_pending_requests{{priority="interactive"}} {state.pending_interactive}')
        lines.append(f'sdxl_pending_requests{{priority="bulk"}} {state.pending_bulk}')

        lines.append("# HELP sdxl_ready Whether the SDXL model pipeline is ready (1=ready, 0=not ready)")
        lines.append("# TYPE sdxl_ready gauge")
        lines.append(f"sdxl_ready {1 if state.ready else 0}")

        if state.device == "cuda" and torch.cuda.is_available():
            lines.append("# HELP sdxl_gpu_vram_allocated_bytes Current PyTorch allocated GPU VRAM in bytes")
            lines.append("# TYPE sdxl_gpu_vram_allocated_bytes gauge")
            lines.append(f"sdxl_gpu_vram_allocated_bytes {torch.cuda.memory_allocated()}")
            lines.append("# HELP sdxl_gpu_vram_max_allocated_bytes Peak PyTorch allocated GPU VRAM in bytes")
            lines.append("# TYPE sdxl_gpu_vram_max_allocated_bytes gauge")
            lines.append(f"sdxl_gpu_vram_max_allocated_bytes {torch.cuda.max_memory_allocated()}")

        return "\n".join(lines) + "\n"


state = _ModelState()
metrics = _Metrics()
gpu_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def verify_token(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> None:
    """Require a valid API key (Bearer token or X-API-Key) on all generation endpoints."""
    if not SDXL_API_TOKEN:
        raise HTTPException(
            status_code=503,
            detail="Server misconfigured: SDXL_API_TOKEN is not set",
        )

    provided: str | None = None
    if authorization:
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise HTTPException(status_code=401, detail="Invalid Authorization header")
        provided = token.strip()
    elif x_api_key:
        provided = x_api_key.strip()

    if not provided:
        raise HTTPException(status_code=401, detail="Missing API key")
    if not hmac.compare_digest(provided, SDXL_API_TOKEN):
        raise HTTPException(status_code=401, detail="Invalid API key")


# ---------------------------------------------------------------------------
# Model lifecycle (low-VRAM FP8/INT8 + VAE tiling)
# ---------------------------------------------------------------------------

def _unet_large_linear_filter(mod: torch.nn.Module, fqn: str) -> bool:
    """Pick the UNet Linear layers for W8A8: only those inside the compiled transformer blocks.

    Uncompiled W8A8 layers are slow, so proj_in/proj_out stay in BF16 along with the tiny
    CFG batch-2 time/add conditioning layers.
    """
    if not isinstance(mod, torch.nn.Linear):
        return False
    if any(part in fqn for part in ("time_embedding", "add_embedding", "proj_in", "proj_out")):
        return False
    return mod.in_features >= 320 and mod.out_features >= 320


def _select_device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    if SDXL_REQUIRE_CUDA:
        raise RuntimeError(
            "CUDA GPU is required (SDXL_REQUIRE_CUDA=true) but torch.cuda.is_available() is False"
        )
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def _apply_quantization(pipe: StableDiffusionXLPipeline, mode: str) -> str:
    """Apply configured torchao quantization across pipeline modules."""
    if mode in ("none", "bf16", "fp16", "off", ""):
        return "none"
    if mode in ("int8", "int8_wo", "int8_weight_only"):
        cfg = Int8WeightOnlyConfig(set_inductor_config=False)
        quantize_(pipe.unet, cfg)
        quantize_(pipe.text_encoder, cfg)
        quantize_(pipe.text_encoder_2, cfg)
        quantize_(pipe.vae, cfg)
        return "int8_weight_only"
    if mode in ("fp8", "fp8_wo", "fp8_weight_only"):
        cfg = Float8WeightOnlyConfig(set_inductor_config=False)
        quantize_(pipe.unet, cfg)
        quantize_(pipe.text_encoder, cfg)
        quantize_(pipe.text_encoder_2, cfg)
        quantize_(pipe.vae, cfg)
        return "fp8_weight_only"
    if mode in ("fp8_w8a8", "fp8_dynamic"):
        w8a8_cfg = Float8DynamicActivationFloat8WeightConfig(set_inductor_config=False)
        wo_cfg = Float8WeightOnlyConfig(set_inductor_config=False)
        quantize_(pipe.unet, w8a8_cfg, filter_fn=_unet_large_linear_filter)
        quantize_(pipe.text_encoder, wo_cfg)
        quantize_(pipe.text_encoder_2, wo_cfg)
        quantize_(pipe.vae, wo_cfg)
        return "fp8_w8a8"
    raise ValueError(
        f"Unsupported SDXL_QUANTIZATION={mode!r}; expected one of "
        "'int8_weight_only', 'fp8_weight_only', 'fp8_w8a8', 'none'"
    )


def _warm_up_compiled_unet() -> None:
    """Trigger every torch.compile graph before /health reports ready."""
    t0 = time.monotonic()
    # With CFG the UNet batch is at least 2; cfg_scale <= 1 runs it at batch 1, which is its own graph.
    for cfg_scale in (SDXL_DEFAULT_CFG, 1.0):
        _infer_sync("warm up", None, 832, 1216, 1, cfg_scale, 1, None)
    logger.info("torch.compile warm-up done in %.1fs", time.monotonic() - t0)


def _load_pipeline() -> None:
    """Load SDXL txt2img once at startup with low-VRAM quantization and VAE tiling."""
    t0 = time.monotonic()
    try:
        device, dtype = _select_device_and_dtype()
        logger.info(
            "Loading SDXL model=%s vae=%s on %s (%s, quant=%s, compile=%s)",
            SDXL_MODEL_ID,
            SDXL_VAE_ID,
            device,
            dtype,
            SDXL_QUANTIZATION,
            SDXL_COMPILE,
        )

        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        vae = None
        if SDXL_VAE_ID:
            vae = AutoencoderKL.from_pretrained(SDXL_VAE_ID, torch_dtype=dtype)

        load_kwargs: dict[str, Any] = {
            "torch_dtype": dtype,
            "use_safetensors": True,
        }
        if vae is not None:
            load_kwargs["vae"] = vae

        if dtype != torch.float32:
            try:
                pipe = StableDiffusionXLPipeline.from_pretrained(
                    SDXL_MODEL_ID, variant="fp16", **load_kwargs
                )
            except ValueError:
                pipe = StableDiffusionXLPipeline.from_pretrained(SDXL_MODEL_ID, **load_kwargs)
        else:
            pipe = StableDiffusionXLPipeline.from_pretrained(SDXL_MODEL_ID, **load_kwargs)

        # DPM++ 2M Karras gives sharper fabric detail and converges well in 20-25 steps.
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
        )
        pipe.set_progress_bar_config(disable=True)

        gpu_name = None
        quantization = "none"
        compiled = False
        if device == "cuda":
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_gb = props.total_memory / (1024 ** 3)
            if vram_gb < 11.0:
                logger.info("VRAM %.1f GB < 11 GB; enabling CPU offload", vram_gb)
                pipe.enable_model_cpu_offload()
            else:
                pipe.to("cuda")

            pipe.fuse_qkv_projections()
            pipe.unet.to(memory_format=torch.channels_last)
            pipe.vae.enable_tiling()
            pipe.vae.enable_slicing()

            quantization = _apply_quantization(pipe, SDXL_QUANTIZATION)
            if SDXL_COMPILE:
                # Regional compile: the 70 transformer blocks share two graphs (640 and 1280 wide), and
                # dynamic=True keeps batch size, resolution and prompt chunks symbolic, so new shapes
                # do not recompile. Compiling the whole UNet takes minutes per graph.
                pipe.unet.compile_repeated_blocks(dynamic=True)
                compiled = True
            torch.cuda.empty_cache()
        else:
            pipe.to(device)

        state.pipe = pipe
        state.device = device
        state.dtype = str(dtype).removeprefix("torch.")
        state.quantization = quantization
        state.compiled = compiled
        state.gpu_name = gpu_name
        if compiled:
            _warm_up_compiled_unet()
        state.load_error = None
        state.ready = True

        alloc_msg = ""
        if device == "cuda":
            alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            alloc_msg = f", model_vram={alloc_gb:.2f} GB"
        logger.info(
            "SDXL pipeline ready in %.1fs (%s, %s, compile=%s%s)",
            time.monotonic() - t0,
            gpu_name or device,
            quantization,
            compiled,
            alloc_msg,
        )
    except Exception as exc:
        state.load_error = str(exc)
        state.ready = False
        logger.exception("Failed to load SDXL pipeline")


# ---------------------------------------------------------------------------
# Prompt, seed, image & batched inference helpers
# ---------------------------------------------------------------------------

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "16:9": (1344, 768),
    "21:9": (1536, 640),
    "2:3": (832, 1216),
    "3:2": (1216, 832),
    "4:5": (896, 1152),
    "5:4": (1152, 896),
    "9:16": (768, 1344),
    "9:21": (640, 1536),
}


def _round_to_64(value: int, low: int = 512, high: int = 1536) -> int:
    clamped = max(low, min(high, value))
    return round(clamped / 64) * 64


def _split_v1_prompts(text_prompts: list[dict[str, Any]]) -> tuple[str, str | None]:
    """Route negative-weight items to negative_prompt and join positive items with commas."""
    positive: list[str] = []
    negative: list[str] = []
    for item in text_prompts:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        weight = float(item.get("weight", 1.0))
        if weight < 0:
            negative.append(text)
        else:
            positive.append(text)
    if not positive:
        raise HTTPException(status_code=400, detail="At least one positive prompt is required")
    return ", ".join(positive), (", ".join(negative) if negative else None)


def _needed_chunks(tok: Any, text: str) -> int:
    if not text:
        return 1
    n = len(tok(text, add_special_tokens=False, verbose=False)["input_ids"])
    return max(1, (n + tok.model_max_length - 3) // (tok.model_max_length - 2))


def _count_prompt_chunks(prompt: str, negative_prompt: str | None) -> int:
    """Count CLIP 75-token chunks needed for (prompt, negative_prompt)."""
    pipe = state.pipe
    if pipe is None:
        return 1
    neg_text = negative_prompt or ""
    return max(
        _needed_chunks(pipe.tokenizer, prompt),
        _needed_chunks(pipe.tokenizer_2, prompt),
        _needed_chunks(pipe.tokenizer, neg_text),
        _needed_chunks(pipe.tokenizer_2, neg_text),
    )


def _chunk_token_ids(tokenizer: Any, text: str, num_chunks: int) -> torch.Tensor:
    """Split text into `num_chunks` CLIP blocks of [BOS] + 75 tokens + [EOS] (padded to 77)."""
    max_len = tokenizer.model_max_length
    chunk_size = max_len - 2
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos

    raw_ids = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"] if text else []
    rows: list[list[int]] = []
    for i in range(num_chunks):
        chunk = raw_ids[i * chunk_size : (i + 1) * chunk_size]
        row = [bos, *chunk, eos]
        row.extend([pad] * (max_len - len(row)))
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)


def _encode_long_prompt_batch(
    items: list[tuple[str, str | None]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-encode arbitrary-length prompts across both SDXL CLIP encoders without truncation."""
    pipe = state.pipe
    device = pipe._execution_device
    batch_size = len(items)
    pos_texts = [p for p, _ in items]
    neg_texts = [n or "" for _, n in items]

    num_chunks = 1
    for p, n in zip(pos_texts, neg_texts):
        num_chunks = max(
            num_chunks,
            _needed_chunks(pipe.tokenizer, p),
            _needed_chunks(pipe.tokenizer_2, p),
            _needed_chunks(pipe.tokenizer, n),
            _needed_chunks(pipe.tokenizer_2, n),
        )

    def _encode_texts(texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        ids_1 = torch.cat(
            [_chunk_token_ids(pipe.tokenizer, t, num_chunks) for t in texts], dim=0
        ).to(device)
        ids_2 = torch.cat(
            [_chunk_token_ids(pipe.tokenizer_2, t, num_chunks) for t in texts], dim=0
        ).to(device)
        out_1 = pipe.text_encoder(ids_1, output_hidden_states=True)
        out_2 = pipe.text_encoder_2(ids_2, output_hidden_states=True)
        emb_1 = out_1.hidden_states[-2].reshape(
            batch_size, num_chunks * pipe.tokenizer.model_max_length, -1
        )
        emb_2 = out_2.hidden_states[-2].reshape(
            batch_size, num_chunks * pipe.tokenizer_2.model_max_length, -1
        )
        pooled = out_2[0].reshape(batch_size, num_chunks, -1)[:, 0, :]
        return torch.cat([emb_1, emb_2], dim=-1), pooled

    prompt_embeds, pooled = _encode_texts(pos_texts)

    force_zeros = getattr(pipe.config, "force_zeros_for_empty_prompt", True)
    if force_zeros and all(not n for n in neg_texts):
        neg_embeds = torch.zeros_like(prompt_embeds)
        neg_pooled = torch.zeros_like(pooled)
    else:
        neg_embeds, neg_pooled = _encode_texts(neg_texts)
        if force_zeros:
            for i, n in enumerate(neg_texts):
                if not n:
                    neg_embeds[i].zero_()
                    neg_pooled[i].zero_()

    return prompt_embeds, neg_embeds, pooled, neg_pooled


def _encode_long_prompt(
    prompt: str,
    negative_prompt: str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a single arbitrary-length prompt across both SDXL CLIP encoders."""
    return _encode_long_prompt_batch([(prompt, negative_prompt)])


def _parse_seed(raw: int | str | None) -> int | None:
    """Missing, empty, or 0 means random (None)."""
    if raw is None or raw == "":
        return None
    try:
        seed = int(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid seed: {raw!r}") from exc
    return seed if seed > 0 else None


def _make_generator(seed: int | None) -> torch.Generator | None:
    if seed is None:
        return None
    gen_device = "cuda" if state.device == "cuda" else "cpu"
    return torch.Generator(device=gen_device).manual_seed(seed)


def _validate_output_format(output_format: str) -> str:
    fmt = output_format.lower().strip()
    if fmt not in ("jpeg", "jpg", "png", "webp"):
        raise HTTPException(status_code=400, detail=f"Unsupported output_format: {output_format!r}")
    return fmt


def _encode_image(image: Image.Image, output_format: str) -> tuple[bytes, str]:
    """Encode a PIL Image to bytes and return (data, media_type)."""
    fmt = _validate_output_format(output_format)
    buf = io.BytesIO()
    if fmt in ("jpeg", "jpg"):
        image.convert("RGB").save(buf, format="JPEG", quality=92, subsampling=0)
        return buf.getvalue(), "image/jpeg"
    if fmt == "png":
        image.save(buf, format="PNG")
        return buf.getvalue(), "image/png"
    image.save(buf, format="WEBP", quality=92)
    return buf.getvalue(), "image/webp"


async def _encode_image_async(image: Image.Image, output_format: str) -> tuple[bytes, str]:
    """Run CPU-bound Pillow encoding off the asyncio event loop."""
    t0 = time.monotonic()
    result = await asyncio.to_thread(_encode_image, image, output_format)
    metrics.observe_encode(time.monotonic() - t0)
    return result


def _infer_sync(
    prompt: str,
    negative_prompt: str | None,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    samples: int,
    seed: int | None,
) -> list[Image.Image]:
    """Run single-request SDXL txt2img synchronously under gpu_lock and torch.inference_mode."""
    # One generator per sample (seed + i), matching _infer_batch_sync and the seeds reported to callers.
    generators = [_make_generator(seed + i) for i in range(samples)] if seed is not None else None
    with gpu_lock, torch.inference_mode():
        prompt_embeds, neg_embeds, pooled, neg_pooled = _encode_long_prompt(prompt, negative_prompt)
        result = state.pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_embeds,
            pooled_prompt_embeds=pooled,
            negative_pooled_prompt_embeds=neg_pooled,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=cfg_scale,
            num_images_per_prompt=samples,
            generator=generators,
        )
        return list(result.images)


# ---------------------------------------------------------------------------
# Priority Dynamic Micro-Batcher (B2 + B7 + B8)
# ---------------------------------------------------------------------------

@dataclass
class _BatchJob:
    request: Request
    endpoint: str
    prompt: str
    negative_prompt: str | None
    width: int
    height: int
    steps: int
    cfg_scale: float
    samples: int
    seed: int | None
    num_chunks: int
    priority: int  # 0 = interactive (/v2beta, /v1), 1 = bulk (/batch)
    enqueued_at: float
    future: asyncio.Future[tuple[list[Image.Image], int, int, int]]

    @property
    def shape_key(self) -> tuple[int, int, int, float, int]:
        return (self.width, self.height, self.steps, self.cfg_scale, self.num_chunks)


# ---------------------------------------------------------------------------
# NVIDIA Triton backend (SDXL_BACKEND=triton); the model side is triton_models/sdxl/1/model.py
# ---------------------------------------------------------------------------

_TRITON_JOB_FIELDS = (
    "prompt", "negative_prompt", "width", "height", "steps", "cfg_scale", "samples", "seed"
)
_triton_client: Any = None


def _triton_infer(jobs: list[_BatchJob]) -> tuple[np.ndarray, dict[str, Any]]:
    from tritonclient.grpc import InferInput

    payload = json.dumps({"jobs": [{f: getattr(j, f) for f in _TRITON_JOB_FIELDS} for j in jobs]})
    tensor = InferInput("request", [1], "BYTES")
    tensor.set_data_from_numpy(np.array([payload.encode()], dtype=object))
    result = _triton_client.infer("sdxl", [tensor], client_timeout=SDXL_TRITON_TIMEOUT_S)
    return result.as_numpy("images"), json.loads(result.as_numpy("info")[0])


def _infer_batch_triton(jobs: list[_BatchJob]) -> list[list[Image.Image]]:
    images, _ = _triton_infer(jobs)
    expected = sum(j.samples for j in jobs)
    if len(images) != expected:
        raise RuntimeError(f"Triton returned {len(images)} images, expected {expected}")
    pil_images = iter([Image.fromarray(a) for a in images])
    return [[next(pil_images) for _ in range(j.samples)] for j in jobs]


def _connect_triton() -> None:
    """Once Triton serves the model, load the tokenizers (to count prompt chunks) and model info."""
    from transformers import CLIPTokenizer

    _, info = _triton_infer([])
    state.pipe = SimpleNamespace(
        tokenizer=CLIPTokenizer.from_pretrained(SDXL_MODEL_ID, subfolder="tokenizer"),
        tokenizer_2=CLIPTokenizer.from_pretrained(SDXL_MODEL_ID, subfolder="tokenizer_2"),
    )
    state.device = "triton"
    state.dtype = info["dtype"]
    state.quantization = info["quantization"]
    state.compiled = info["compiled"]
    state.gpu_name = info["gpu_name"]
    logger.info("Connected to Triton at %s: %s", SDXL_TRITON_URL, info)


async def _watch_triton() -> None:
    """Keep state.ready in step with Triton, so /health follows Triton restarts."""
    global _triton_client
    from tritonclient.grpc import InferenceServerClient

    _triton_client = InferenceServerClient(SDXL_TRITON_URL)
    while True:
        try:
            ready = await asyncio.to_thread(_triton_client.is_model_ready, "sdxl", client_timeout=5)
            if ready and not state.ready:
                await asyncio.to_thread(_connect_triton)
        except Exception as exc:
            ready = False
            logger.info("Waiting for Triton at %s: %s", SDXL_TRITON_URL, exc)
        state.ready = ready
        await asyncio.sleep(5 if ready else 2)


def _infer_batch_sync(jobs: list[_BatchJob]) -> list[list[Image.Image]]:
    """Run a homogeneous batch of SDXL jobs in one GPU UNet pass."""
    if SDXL_BACKEND == "triton":
        return _infer_batch_triton(jobs)
    if len(jobs) == 1:
        j = jobs[0]
        return [
            _infer_sync(
                j.prompt,
                j.negative_prompt,
                j.width,
                j.height,
                j.steps,
                j.cfg_scale,
                j.samples,
                j.seed,
            )
        ]

    first = jobs[0]
    gen_device = "cuda" if state.device == "cuda" else "cpu"
    any_seed = any(j.seed is not None for j in jobs)

    with gpu_lock, torch.inference_mode():
        prompt_embeds, neg_embeds, pooled, neg_pooled = _encode_long_prompt_batch(
            [(j.prompt, j.negative_prompt) for j in jobs]
        )

        counts = [j.samples for j in jobs]
        if any(c != 1 for c in counts):
            rep = torch.tensor(counts, dtype=torch.long, device=prompt_embeds.device)
            prompt_embeds = prompt_embeds.repeat_interleave(rep, dim=0)
            neg_embeds = neg_embeds.repeat_interleave(rep, dim=0)
            pooled = pooled.repeat_interleave(rep, dim=0)
            neg_pooled = neg_pooled.repeat_interleave(rep, dim=0)

        generators: list[torch.Generator] | None = None
        if any_seed:
            generators = []
            for j in jobs:
                for s in range(j.samples):
                    seed_val = (j.seed + s) if j.seed is not None else secrets.randbits(63)
                    generators.append(torch.Generator(device=gen_device).manual_seed(seed_val))

        result = state.pipe(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=neg_embeds,
            pooled_prompt_embeds=pooled,
            negative_pooled_prompt_embeds=neg_pooled,
            width=first.width,
            height=first.height,
            num_inference_steps=first.steps,
            guidance_scale=first.cfg_scale,
            num_images_per_prompt=1,
            generator=generators,
        )
        all_images = list(result.images)

    grouped: list[list[Image.Image]] = []
    offset = 0
    for j in jobs:
        grouped.append(all_images[offset : offset + j.samples])
        offset += j.samples
    return grouped


class _BatchScheduler:
    """Priority dynamic micro-batcher with disconnect checks and per-item error isolation."""

    def __init__(self) -> None:
        self._high_q: deque[_BatchJob] = deque()
        self._low_q: deque[_BatchJob] = deque()
        self._wakeup: asyncio.Event | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._stopping = False

    def start(self) -> None:
        self._high_q.clear()
        self._low_q.clear()
        self._stopping = False
        self._wakeup = asyncio.Event()
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        self._stopping = True
        if self._wakeup is not None:
            self._wakeup.set()
        if self._worker_task is not None:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None
        # Fail any remaining queued jobs cleanly on shutdown.
        for q in (self._high_q, self._low_q):
            while q:
                job = q.popleft()
                if not job.future.done():
                    job.future.set_exception(HTTPException(status_code=503, detail="Server shutting down"))
        self._wakeup = None
        state.pending = 0
        state.pending_interactive = 0
        state.pending_bulk = 0

    # Pending counters are in images, not requests, so samples > 1 takes its real share of the queue.
    def _inc_pending(self, priority: int, samples: int) -> None:
        state.pending += samples
        if priority == 0:
            state.pending_interactive += samples
        else:
            state.pending_bulk += samples

    def _dec_pending(self, priority: int, samples: int) -> None:
        state.pending = max(0, state.pending - samples)
        if priority == 0:
            state.pending_interactive = max(0, state.pending_interactive - samples)
        else:
            state.pending_bulk = max(0, state.pending_bulk - samples)

    async def submit(
        self,
        request: Request,
        endpoint: str,
        prompt: str,
        negative_prompt: str | None,
        width: int,
        height: int,
        steps: int,
        cfg_scale: float,
        samples: int,
        seed: int | None,
        priority: int = 0,
    ) -> tuple[list[Image.Image], int, int, int]:
        if state.load_error:
            metrics.inc_request(endpoint, "500")
            raise HTTPException(status_code=500, detail=f"Model failed to load: {state.load_error}")
        if not state.ready:
            metrics.inc_request(endpoint, "503")
            raise HTTPException(status_code=503, detail="Model is still loading")
        # An idle server always accepts, so samples > SDXL_MAX_QUEUE_DEPTH is not rejected forever.
        if state.pending > 0 and state.pending + samples > SDXL_MAX_QUEUE_DEPTH:
            metrics.inc_request(endpoint, "503")
            raise HTTPException(status_code=503, detail="Server busy, try again shortly")

        # Reserve the slots before the first await so a burst cannot slip past the limit.
        self._inc_pending(priority, samples)
        try:
            # Count CLIP chunks off the hot GPU path for shape-compatible parity batching.
            num_chunks = await asyncio.to_thread(_count_prompt_chunks, prompt, negative_prompt)

            loop = asyncio.get_running_loop()
            job = _BatchJob(
                request=request,
                endpoint=endpoint,
                prompt=prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                steps=steps,
                cfg_scale=cfg_scale,
                samples=samples,
                seed=seed,
                num_chunks=num_chunks,
                priority=priority,
                enqueued_at=time.monotonic(),
                future=loop.create_future(),
            )

            if priority == 0:
                self._high_q.append(job)
            else:
                self._low_q.append(job)
            if self._wakeup is not None:
                self._wakeup.set()
            return await job.future
        finally:
            self._dec_pending(priority, samples)

    async def _pop_live_head(self) -> _BatchJob | None:
        for q in (self._high_q, self._low_q):
            while q:
                job = q.popleft()
                if await job.request.is_disconnected():
                    logger.info("Skipping %s generation: client disconnected while queued", job.endpoint)
                    metrics.inc_request(job.endpoint, "499")
                    if not job.future.done():
                        job.future.set_exception(HTTPException(status_code=499, detail="Client disconnected"))
                    continue
                return job
        return None

    async def _drain_compatible(
        self,
        batch: list[_BatchJob],
        shape_key: tuple[int, int, int, float, int],
        total_images: int,
    ) -> int:
        """Pull compatible queued jobs (interactive first, then bulk) up to SDXL_MAX_BATCH_SIZE."""
        for q in (self._high_q, self._low_q):
            kept: deque[_BatchJob] = deque()
            while q:
                cand = q.popleft()
                if total_images + cand.samples <= SDXL_MAX_BATCH_SIZE and cand.shape_key == shape_key:
                    if await cand.request.is_disconnected():
                        logger.info("Skipping %s generation: client disconnected while queued", cand.endpoint)
                        metrics.inc_request(cand.endpoint, "499")
                        if not cand.future.done():
                            cand.future.set_exception(HTTPException(status_code=499, detail="Client disconnected"))
                        continue
                    batch.append(cand)
                    total_images += cand.samples
                else:
                    kept.append(cand)
            q.extend(kept)
        return total_images

    async def _execute_batch(self, batch: list[_BatchJob]) -> None:
        # Final disconnect filter right before GPU work.
        live_batch: list[_BatchJob] = []
        for job in batch:
            if await job.request.is_disconnected():
                logger.info("Skipping %s generation: client disconnected before GPU run", job.endpoint)
                metrics.inc_request(job.endpoint, "499")
                if not job.future.done():
                    job.future.set_exception(HTTPException(status_code=499, detail="Client disconnected"))
            else:
                live_batch.append(job)

        if not live_batch:
            return

        t_start = time.monotonic()
        queue_ms_list = [int((t_start - j.enqueued_at) * 1000) for j in live_batch]
        for qms in queue_ms_list:
            metrics.observe_queue(qms / 1000.0)

        total_images = sum(j.samples for j in live_batch)
        try:
            grouped_images = await asyncio.to_thread(_infer_batch_sync, live_batch)
            infer_s = time.monotonic() - t_start
            infer_ms = int(infer_s * 1000)
            metrics.observe_batch(total_images, infer_s, had_fallback=False)

            for job, imgs, qms in zip(live_batch, grouped_images, queue_ms_list):
                metrics.inc_request(job.endpoint, "200")
                logger.info(
                    "generated endpoint=%s priority=%d batch_jobs=%d batch_images=%d size=%dx%d "
                    "steps=%d cfg=%.1f samples=%d seed=%s queue_ms=%d infer_ms=%d",
                    job.endpoint,
                    job.priority,
                    len(live_batch),
                    total_images,
                    job.width,
                    job.height,
                    job.steps,
                    job.cfg_scale,
                    job.samples,
                    job.seed or "random",
                    qms,
                    infer_ms,
                )
                if not job.future.done():
                    job.future.set_result((imgs, qms, infer_ms, total_images))
        except Exception as batch_exc:
            if len(live_batch) == 1:
                job = live_batch[0]
                logger.exception("Generation failed for %s", job.endpoint)
                metrics.inc_request(job.endpoint, "500")
                if not job.future.done():
                    job.future.set_exception(batch_exc)
                return

            # B8 error isolation: isolate failures by retrying each job solo.
            logger.warning(
                "Batched GPU call failed (%r) for %d jobs (%d images); falling back to solo retries",
                batch_exc,
                len(live_batch),
                total_images,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            metrics.observe_batch(total_images, time.monotonic() - t_start, had_fallback=True)
            for job, qms in zip(live_batch, queue_ms_list):
                if await job.request.is_disconnected():
                    metrics.inc_request(job.endpoint, "499")
                    if not job.future.done():
                        job.future.set_exception(HTTPException(status_code=499, detail="Client disconnected"))
                    continue
                t_solo = time.monotonic()
                try:
                    solo_imgs = (await asyncio.to_thread(_infer_batch_sync, [job]))[0]
                    solo_ms = int((time.monotonic() - t_solo) * 1000)
                    metrics.inc_request(job.endpoint, "200")
                    if not job.future.done():
                        job.future.set_result((solo_imgs, qms, solo_ms, job.samples))
                except Exception as solo_exc:
                    logger.exception("Solo fallback failed for %s", job.endpoint)
                    metrics.inc_request(job.endpoint, "500")
                    if not job.future.done():
                        job.future.set_exception(solo_exc)

    async def _worker_loop(self) -> None:
        assert self._wakeup is not None
        while not self._stopping:
            if not self._high_q and not self._low_q:
                self._wakeup.clear()
                await self._wakeup.wait()
                continue

            head = await self._pop_live_head()
            if head is None:
                continue

            batch: list[_BatchJob] = [head]
            shape_key = head.shape_key
            total_images = head.samples

            total_images = await self._drain_compatible(batch, shape_key, total_images)

            # Short micro-batch collection window to coalesce concurrent burst arrivals.
            if total_images < SDXL_MAX_BATCH_SIZE and SDXL_BATCH_WAIT_MS > 0:
                deadline = time.monotonic() + (SDXL_BATCH_WAIT_MS / 1000.0)
                while total_images < SDXL_MAX_BATCH_SIZE:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._wakeup.clear()
                    try:
                        await asyncio.wait_for(self._wakeup.wait(), timeout=remaining)
                    except asyncio.TimeoutError:
                        break
                    total_images = await self._drain_compatible(batch, shape_key, total_images)

            await self._execute_batch(batch)


batch_scheduler = _BatchScheduler()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not SDXL_API_TOKEN:
        raise RuntimeError(
            "SDXL_API_TOKEN is required. Set SDXL_API_TOKEN in .env or environment variables."
        )
    batch_scheduler.start()
    if SDXL_BACKEND == "triton":
        loader_task = asyncio.create_task(_watch_triton())
    else:
        loader_task = asyncio.create_task(asyncio.to_thread(_load_pipeline))
    yield
    await batch_scheduler.stop()
    if not loader_task.done():
        loader_task.cancel()
    state.pipe = None
    state.ready = False
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Shutting down SDXL service")


app = FastAPI(title="Self-Hosted SDXL API", lifespan=lifespan)


async def _generate_images(
    request: Request,
    endpoint: str,
    prompt: str,
    negative_prompt: str | None,
    width: int,
    height: int,
    steps: int,
    cfg_scale: float,
    samples: int,
    seed: int | None,
    priority: int = 0,
) -> list[Image.Image]:
    """Submit a generation job to the priority dynamic micro-batcher."""
    images, _qms, _ims, _bs = await batch_scheduler.submit(
        request=request,
        endpoint=endpoint,
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=cfg_scale,
        samples=samples,
        seed=seed,
        priority=priority,
    )
    return images


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health():
    if state.load_error:
        return JSONResponse(status_code=500, content={"status": "error", "detail": state.load_error})
    if not state.ready:
        return JSONResponse(status_code=503, content={"status": "loading"})
    payload: dict[str, Any] = {
        "status": "ok",
        "model": SDXL_MODEL_ID,
        "device": state.device,
        "dtype": state.dtype,
        "quantization": state.quantization,
        "compiled": state.compiled,
        "gpu": state.gpu_name,
        "pending": state.pending,
        "pending_interactive": state.pending_interactive,
        "pending_bulk": state.pending_bulk,
        "max_batch_size": SDXL_MAX_BATCH_SIZE,
        "max_queue_depth": SDXL_MAX_QUEUE_DEPTH,
        "batch_wait_ms": SDXL_BATCH_WAIT_MS,
    }
    if state.device == "cuda":
        payload["vram_allocated_gb"] = round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
    return payload


@app.get("/metrics")
async def prometheus_metrics():
    """Prometheus-compatible queue, inference, batch-size, and VRAM metrics."""
    return PlainTextResponse(
        content=metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/v2beta/stable-image/generate/core", dependencies=[Depends(verify_token)])
async def v2beta_core(
    request: Request,
    prompt: str = Form(...),
    negative_prompt: str = Form(default=""),
    aspect_ratio: str = Form(default="1:1"),
    output_format: str = Form(default="png"),
    seed: str | None = Form(default=None),
):
    """Stability v2beta core txt2img.

    Callers: stability_service.py, production_render_service.py, image_generator.py (trends.py).
    """
    prompt_text = prompt.strip()
    if not prompt_text:
        raise HTTPException(status_code=400, detail="prompt must not be empty")

    size = ASPECT_RATIOS.get(aspect_ratio)
    if size is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported aspect_ratio {aspect_ratio!r}; expected one of {sorted(ASPECT_RATIOS)}",
        )
    width, height = size
    parsed_seed = _parse_seed(seed)
    validated_fmt = _validate_output_format(output_format)

    images = await _generate_images(
        request=request,
        endpoint="v2beta/core",
        prompt=prompt_text,
        negative_prompt=negative_prompt.strip() or None,
        width=width,
        height=height,
        steps=SDXL_DEFAULT_STEPS,
        cfg_scale=SDXL_DEFAULT_CFG,
        samples=1,
        seed=parsed_seed,
        priority=0,
    )
    data, media_type = await _encode_image_async(images[0], validated_fmt)
    return Response(content=data, media_type=media_type)


class TextPrompt(BaseModel):
    text: str
    weight: float = 1.0


class V1TextToImageRequest(BaseModel):
    text_prompts: list[TextPrompt]
    width: int = 1024
    height: int = 1024
    steps: int | None = Field(default=None, ge=1, le=100)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=35.0)
    samples: int = Field(default=1, ge=1, le=4)
    seed: int | None = None


@app.post("/v1/generation/{engine_id}/text-to-image", dependencies=[Depends(verify_token)])
async def v1_text_to_image(
    engine_id: str,
    body: V1TextToImageRequest,
    request: Request,
):
    """Stability v1 text-to-image.

    Callers: concept_render_agent.py (_stability_text2img_render).
    """
    prompt, negative_prompt = _split_v1_prompts([p.model_dump() for p in body.text_prompts])
    width = _round_to_64(body.width)
    height = _round_to_64(body.height)
    steps = body.steps if body.steps is not None else SDXL_DEFAULT_STEPS
    cfg_scale = body.cfg_scale if body.cfg_scale is not None else SDXL_DEFAULT_CFG
    parsed_seed = _parse_seed(body.seed)

    images = await _generate_images(
        request=request,
        endpoint=f"v1/{engine_id}/txt2img",
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        cfg_scale=cfg_scale,
        samples=body.samples,
        seed=parsed_seed,
        priority=0,
    )

    encoded = await asyncio.gather(*[_encode_image_async(img, "png") for img in images])
    artifacts = [
        {
            "base64": base64.b64encode(png_bytes).decode("ascii"),
            "seed": (parsed_seed + i) if parsed_seed is not None else 0,
            "finishReason": "SUCCESS",
        }
        for i, (png_bytes, _) in enumerate(encoded)
    ]
    return {"artifacts": artifacts}


class BatchPromptItem(BaseModel):
    prompt: str
    negative_prompt: str | None = None
    aspect_ratio: str | None = None
    width: int | None = None
    height: int | None = None
    steps: int | None = Field(default=None, ge=1, le=100)
    cfg_scale: float | None = Field(default=None, ge=0.0, le=35.0)
    samples: int = Field(default=1, ge=1, le=4)
    seed: int | None = None
    output_format: str = "jpeg"


class BatchRequest(BaseModel):
    items: list[BatchPromptItem] = Field(..., min_length=1, max_length=32)


@app.post("/batch", dependencies=[Depends(verify_token)])
async def batch_generate(body: BatchRequest, request: Request):
    """Bulk multi-prompt batch endpoint.

    Runs at lower priority than live /v2beta and /v1 calls so bulk jobs never starve
    interactive traffic, batches compatible items on the GPU, and isolates per-item errors.
    """
    t0 = time.monotonic()
    results: list[dict[str, Any] | None] = [None] * len(body.items)
    valid_items: list[tuple[int, dict[str, Any]]] = []

    # Validate every item upfront so malformed entries never poison valid items (B8).
    for idx, item in enumerate(body.items):
        prompt_text = item.prompt.strip()
        if not prompt_text:
            results[idx] = {"index": idx, "status": "error", "error": "prompt must not be empty"}
            continue
        try:
            fmt = _validate_output_format(item.output_format)
            parsed_seed = _parse_seed(item.seed)
            if item.aspect_ratio is not None:
                size = ASPECT_RATIOS.get(item.aspect_ratio)
                if size is None:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported aspect_ratio {item.aspect_ratio!r}",
                    )
                width, height = size
            else:
                width = _round_to_64(item.width if item.width is not None else 1024)
                height = _round_to_64(item.height if item.height is not None else 1024)
        except HTTPException as exc:
            results[idx] = {"index": idx, "status": "error", "error": str(exc.detail)}
            continue

        valid_items.append(
            (
                idx,
                {
                    "prompt": prompt_text,
                    "negative_prompt": item.negative_prompt.strip() if item.negative_prompt else None,
                    "width": width,
                    "height": height,
                    "steps": item.steps if item.steps is not None else SDXL_DEFAULT_STEPS,
                    "cfg_scale": item.cfg_scale if item.cfg_scale is not None else SDXL_DEFAULT_CFG,
                    "samples": item.samples,
                    "seed": parsed_seed,
                    "output_format": fmt,
                },
            )
        )

    # Submit valid items in waves of up to SDXL_MAX_BATCH_SIZE images at bulk priority (priority=1)
    # so live interactive requests can preempt between waves and one /batch call cannot fill the queue.
    async def _run_item(idx: int, spec: dict[str, Any]) -> None:
        try:
            imgs = await _generate_images(
                request=request,
                endpoint="batch",
                prompt=spec["prompt"],
                negative_prompt=spec["negative_prompt"],
                width=spec["width"],
                height=spec["height"],
                steps=spec["steps"],
                cfg_scale=spec["cfg_scale"],
                samples=spec["samples"],
                seed=spec["seed"],
                priority=1,
            )
            encoded = await asyncio.gather(
                *[_encode_image_async(img, spec["output_format"]) for img in imgs]
            )
            results[idx] = {
                "index": idx,
                "status": "ok",
                "images": [
                    {
                        "base64": base64.b64encode(data).decode("ascii"),
                        "media_type": media_type,
                        "seed": (spec["seed"] + i) if spec["seed"] is not None else 0,
                    }
                    for i, (data, media_type) in enumerate(encoded)
                ],
            }
        except HTTPException as exc:
            if exc.status_code in (499, 503):
                raise
            results[idx] = {"index": idx, "status": "error", "error": str(exc.detail)}
        except Exception as exc:
            results[idx] = {"index": idx, "status": "error", "error": str(exc)}

    waves: list[list[tuple[int, dict[str, Any]]]] = []
    wave_images = 0
    for idx, spec in valid_items:
        if not waves or wave_images + spec["samples"] > SDXL_MAX_BATCH_SIZE:
            waves.append([])
            wave_images = 0
        waves[-1].append((idx, spec))
        wave_images += spec["samples"]
    for wave in waves:
        await asyncio.gather(*[_run_item(idx, spec) for idx, spec in wave])

    succeeded = sum(1 for r in results if r and r.get("status") == "ok")
    failed = len(results) - succeeded
    return {
        "total": len(results),
        "succeeded": succeeded,
        "failed": failed,
        "elapsed_ms": int((time.monotonic() - t0) * 1000),
        "results": results,
    }
