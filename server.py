import asyncio
import base64
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hmac
import io
import logging
import os
from pathlib import Path
import threading
import time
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
from fastapi.responses import JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field
import torch
from torchao.quantization import Int8WeightOnlyConfig, quantize_

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SDXL_MODEL_ID = os.getenv("SDXL_MODEL_ID", "SG161222/RealVisXL_V5.0")
SDXL_VAE_ID = os.getenv("SDXL_VAE_ID", "madebyollin/sdxl-vae-fp16-fix")
SDXL_API_TOKEN = (os.getenv("SDXL_API_TOKEN") or os.getenv("SDXL_API_KEY") or "").strip()
SDXL_DEFAULT_STEPS = int(os.getenv("SDXL_DEFAULT_STEPS", "25"))
SDXL_DEFAULT_CFG = float(os.getenv("SDXL_DEFAULT_CFG", "6.0"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("sdxl-server")


# ---------------------------------------------------------------------------
# Shared runtime state & locks
# ---------------------------------------------------------------------------

@dataclass
class _ModelState:
    pipe: Any = None
    device: str = "cpu"
    dtype: str = "float32"
    quantization: str = "none"
    gpu_name: str | None = None
    ready: bool = False
    load_error: str | None = None
    pending: int = 0


MAX_QUEUE_DEPTH = 4
state = _ModelState()
gpu_lock = threading.Lock()
queue_lock = asyncio.Lock()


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
# Model lifecycle (Low-VRAM INT8 Weight-Only + VAE tiling)
# ---------------------------------------------------------------------------

def _select_device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return "cuda", dtype
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def _load_pipeline() -> None:
    """Load SDXL txt2img once at startup with low-VRAM INT8 weight-only quantization."""
    t0 = time.monotonic()
    try:
        device, dtype = _select_device_and_dtype()
        logger.info("Loading SDXL model=%s vae=%s on %s (%s)", SDXL_MODEL_ID, SDXL_VAE_ID, device, dtype)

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

            # INT8 weight-only quantization across Linear layers (~4.4 GB model VRAM).
            int8_cfg = Int8WeightOnlyConfig()
            quantize_(pipe.unet, int8_cfg)
            quantize_(pipe.text_encoder, int8_cfg)
            quantize_(pipe.text_encoder_2, int8_cfg)
            quantize_(pipe.vae, int8_cfg)
            torch.cuda.empty_cache()
            quantization = "int8_weight_only"
        else:
            pipe.to(device)

        state.pipe = pipe
        state.device = device
        state.dtype = str(dtype).removeprefix("torch.")
        state.quantization = quantization
        state.gpu_name = gpu_name
        state.ready = True

        alloc_msg = ""
        if device == "cuda":
            alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
            alloc_msg = f", model_vram={alloc_gb:.2f} GB"
        logger.info(
            "SDXL pipeline ready in %.1fs (%s, %s%s)",
            time.monotonic() - t0,
            gpu_name or device,
            quantization,
            alloc_msg,
        )
    except Exception as exc:
        state.load_error = str(exc)
        logger.exception("Failed to load SDXL pipeline")


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not SDXL_API_TOKEN:
        raise RuntimeError(
            "SDXL_API_TOKEN is required. Set SDXL_API_TOKEN in .env or environment variables."
        )
    loader_task = asyncio.create_task(asyncio.to_thread(_load_pipeline))
    yield
    if not loader_task.done():
        loader_task.cancel()
    state.pipe = None
    state.ready = False
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("Shutting down SDXL service")


app = FastAPI(title="Self-Hosted SDXL API", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Prompt, seed, image & inference helpers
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


def _encode_long_prompt(
    prompt: str,
    negative_prompt: str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode arbitrary-length prompts across both SDXL CLIP encoders without 77-token truncation."""
    pipe = state.pipe
    device = pipe._execution_device
    neg_text = negative_prompt or ""

    def _needed_chunks(tok: Any, text: str) -> int:
        if not text:
            return 1
        n = len(tok(text, add_special_tokens=False, verbose=False)["input_ids"])
        return max(1, (n + tok.model_max_length - 3) // (tok.model_max_length - 2))

    num_chunks = max(
        _needed_chunks(pipe.tokenizer, prompt),
        _needed_chunks(pipe.tokenizer_2, prompt),
        _needed_chunks(pipe.tokenizer, neg_text),
        _needed_chunks(pipe.tokenizer_2, neg_text),
    )

    def _encode_pair(text: str) -> tuple[torch.Tensor, torch.Tensor]:
        ids_1 = _chunk_token_ids(pipe.tokenizer, text, num_chunks).to(device)
        ids_2 = _chunk_token_ids(pipe.tokenizer_2, text, num_chunks).to(device)
        out_1 = pipe.text_encoder(ids_1, output_hidden_states=True)
        out_2 = pipe.text_encoder_2(ids_2, output_hidden_states=True)
        emb_1 = out_1.hidden_states[-2].reshape(1, num_chunks * pipe.tokenizer.model_max_length, -1)
        emb_2 = out_2.hidden_states[-2].reshape(1, num_chunks * pipe.tokenizer_2.model_max_length, -1)
        return torch.cat([emb_1, emb_2], dim=-1), out_2[0][0:1]

    prompt_embeds, pooled = _encode_pair(prompt)
    if not neg_text and getattr(pipe.config, "force_zeros_for_empty_prompt", True):
        neg_embeds = torch.zeros_like(prompt_embeds)
        neg_pooled = torch.zeros_like(pooled)
    else:
        neg_embeds, neg_pooled = _encode_pair(neg_text)
    return prompt_embeds, neg_embeds, pooled, neg_pooled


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


def _encode_image(image: Image.Image, output_format: str) -> tuple[bytes, str]:
    """Encode a PIL Image to bytes and return (data, media_type)."""
    fmt = output_format.lower().strip()
    buf = io.BytesIO()
    if fmt in ("jpeg", "jpg"):
        image.convert("RGB").save(buf, format="JPEG", quality=92, subsampling=0)
        return buf.getvalue(), "image/jpeg"
    if fmt == "png":
        image.save(buf, format="PNG")
        return buf.getvalue(), "image/png"
    if fmt == "webp":
        image.save(buf, format="WEBP", quality=92)
        return buf.getvalue(), "image/webp"
    raise HTTPException(status_code=400, detail=f"Unsupported output_format: {output_format!r}")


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
    """Run SDXL txt2img synchronously under gpu_lock and torch.inference_mode."""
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
            generator=_make_generator(seed),
        )
        return list(result.images)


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
) -> list[Image.Image]:
    """Bounded queue + disconnect check + timing wrapper around _infer_sync."""
    if state.load_error:
        raise HTTPException(status_code=500, detail=f"Model failed to load: {state.load_error}")
    if not state.ready:
        raise HTTPException(status_code=503, detail="Model is still loading")
    if state.pending >= MAX_QUEUE_DEPTH:
        raise HTTPException(status_code=503, detail="Server busy, try again shortly")

    state.pending += 1
    t_enqueued = time.monotonic()
    try:
        async with queue_lock:
            if await request.is_disconnected():
                logger.info("Skipping %s generation: client disconnected while queued", endpoint)
                raise HTTPException(status_code=499, detail="Client disconnected")

            queue_ms = int((time.monotonic() - t_enqueued) * 1000)
            t_start = time.monotonic()
            images = await asyncio.to_thread(
                _infer_sync,
                prompt,
                negative_prompt,
                width,
                height,
                steps,
                cfg_scale,
                samples,
                seed,
            )
            infer_ms = int((time.monotonic() - t_start) * 1000)
            logger.info(
                "generated endpoint=%s size=%dx%d steps=%d cfg=%.1f samples=%d seed=%s queue_ms=%d infer_ms=%d",
                endpoint,
                width,
                height,
                steps,
                cfg_scale,
                samples,
                seed or "random",
                queue_ms,
                infer_ms,
            )
            return images
    finally:
        state.pending -= 1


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
        "gpu": state.gpu_name,
        "pending": state.pending,
    }
    if state.device == "cuda":
        payload["vram_allocated_gb"] = round(torch.cuda.memory_allocated() / (1024 ** 3), 2)
    return payload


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
    )
    data, media_type = _encode_image(images[0], output_format)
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
    )

    artifacts = []
    for img in images:
        png_bytes, _ = _encode_image(img, "png")
        artifacts.append(
            {
                "base64": base64.b64encode(png_bytes).decode("ascii"),
                "seed": parsed_seed or 0,
                "finishReason": "SUCCESS",
            }
        )
    return {"artifacts": artifacts}
