"""Benchmark BF16 vs INT8 vs FP8 (Weight-Only & W8A8 Dynamic, eager & compiled) on RealVisXL V5.0.

Measures model VRAM, peak VRAM, first-render latency, steady-state latency, and pixel parity
(MAE / PSNR vs BF16 baseline) with VAE tiling & slicing enabled.

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/bench_fp8_vs_int8.py
"""

import gc
import math
from pathlib import Path
import sys
import time

from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLPipeline
import numpy as np
from PIL import Image
import torch
from torchao.quantization import (
    Float8DynamicActivationFloat8WeightConfig,
    Float8WeightOnlyConfig,
    Int8WeightOnlyConfig,
    PerTensor,
    quantize_,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

LOG_PATH = ROOT / "benchmarks" / "logs" / "bench_fp8_vs_int8.log"
OUT_DIR = ROOT / "benchmarks" / "outputs"

MODEL_ID = "SG161222/RealVisXL_V5.0"
VAE_ID = "madebyollin/sdxl-vae-fp16-fix"
PROMPT = (
    "Deep royal indigo-blue long-sleeve open-knit floral crochet lace midi dress with boat neckline, "
    "intricate handmade openwork botanical crochet texture across the bodice and sleeves, "
    "flattering symmetrical side waist cut-outs exposing the midriff sides, "
    "flowing crochet-knit A-line skirt, editorial golden-hour coastal fashion photography on blonde model, "
    "ultra detailed yarn stitchwork, sharp focus"
)
NEG = "blurry, low quality, deformed, distorted anatomy, extra limbs, bad hands, watermark, text"
W, H = server.ASPECT_RATIOS["2:3"]
STEPS, CFG, SEED = 25, 6.0, 42

CASES = [
    ("BF16 + VAE Tiling", "bf16", False, "none", "bench_fp8cmp_bf16.jpg"),
    ("INT8 WO (ALL + Tiling)", "int8_wo", False, "all", "bench_fp8cmp_int8_wo_all.jpg"),
    ("FP8 WO (ALL + Tiling)", "fp8_wo", False, "all", "bench_fp8cmp_fp8_wo_all.jpg"),
    ("FP8 W8A8 PerRow (eager)", "fp8_w8a8_pr", False, "unet", "bench_fp8cmp_fp8_w8a8_pr.jpg"),
    ("FP8 W8A8 PerRow + Compile", "fp8_w8a8_pr", True, "unet", "bench_fp8cmp_fp8_w8a8_pr_compile.jpg"),
]


def _unet_attention_filter(mod: torch.nn.Module, fqn: str) -> bool:
    """Quantize large UNet Linear layers; skip tiny CFG batch-2 time/add conditioning layers."""
    if not isinstance(mod, torch.nn.Linear):
        return False
    if "time_embedding" in fqn or "add_embedding" in fqn:
        return False
    return mod.in_features >= 320 and mod.out_features >= 320


def load_base() -> StableDiffusionXLPipeline:
    vae = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=torch.bfloat16)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        MODEL_ID,
        vae=vae,
        torch_dtype=torch.bfloat16,
        variant="fp16",
        use_safetensors=True,
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, use_karras_sigmas=True
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cuda")
    pipe.fuse_qkv_projections()
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.vae.enable_tiling()
    pipe.vae.enable_slicing()
    return pipe


def _image_parity(ref_img: Image.Image, img: Image.Image) -> tuple[float, float]:
    a = np.asarray(ref_img.convert("RGB"), dtype=np.float32)
    b = np.asarray(img.convert("RGB"), dtype=np.float32)
    diff = np.abs(a - b)
    mae = float(diff.mean())
    mse = float(np.mean((a - b) ** 2))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    return mae, psnr


def main() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    ref_img: Image.Image | None = None

    for name, mode, do_compile, scope, out_file in CASES:
        log(f"\n=== {name} ===")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        pipe = None
        try:
            pipe = load_base()
            t_q0 = time.monotonic()
            if mode == "int8_wo":
                cfg = Int8WeightOnlyConfig(set_inductor_config=False)
                quantize_(pipe.unet, cfg)
                if scope == "all":
                    quantize_(pipe.text_encoder, cfg)
                    quantize_(pipe.text_encoder_2, cfg)
                    quantize_(pipe.vae, cfg)
            elif mode == "fp8_wo":
                cfg = Float8WeightOnlyConfig(set_inductor_config=False)
                quantize_(pipe.unet, cfg)
                if scope == "all":
                    quantize_(pipe.text_encoder, cfg)
                    quantize_(pipe.text_encoder_2, cfg)
                    quantize_(pipe.vae, cfg)
            elif mode == "fp8_w8a8_pt":
                cfg = Float8DynamicActivationFloat8WeightConfig(
                    granularity=PerTensor(), set_inductor_config=False
                )
                quantize_(pipe.unet, cfg, filter_fn=_unet_attention_filter)
                # Also quantize CLIP+VAE weight-only in FP8 for fair low-VRAM comparison
                wo_cfg = Float8WeightOnlyConfig(set_inductor_config=False)
                quantize_(pipe.text_encoder, wo_cfg)
                quantize_(pipe.text_encoder_2, wo_cfg)
                quantize_(pipe.vae, wo_cfg)
            elif mode == "fp8_w8a8_pr":
                cfg = Float8DynamicActivationFloat8WeightConfig(set_inductor_config=False)
                quantize_(pipe.unet, cfg, filter_fn=_unet_attention_filter)
                wo_cfg = Float8WeightOnlyConfig(set_inductor_config=False)
                quantize_(pipe.text_encoder, wo_cfg)
                quantize_(pipe.text_encoder_2, wo_cfg)
                quantize_(pipe.vae, wo_cfg)
            quant_s = time.monotonic() - t_q0

            torch.cuda.empty_cache()
            model_vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)

            if do_compile:
                pipe.unet = torch.compile(pipe.unet, mode="default")

            server.state.pipe = pipe
            server.state.device = "cuda"

            def run_once():
                torch.cuda.synchronize()
                t0 = time.monotonic()
                imgs = server._infer_sync(PROMPT, NEG, W, H, STEPS, CFG, 1, SEED)
                data, _ = server._encode_image(imgs[0], "jpeg")
                torch.cuda.synchronize()
                return time.monotonic() - t0, imgs[0], data

            torch.cuda.reset_peak_memory_stats()
            t_first, _, _ = run_once()
            t_steady_1, _, _ = run_once()
            t_steady_2, pil_img, jpg_bytes = run_once()
            t_steady = min(t_steady_1, t_steady_2)
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

            if ref_img is None:
                ref_img = pil_img
                mae, psnr = 0.0, float("inf")
            else:
                mae, psnr = _image_parity(ref_img, pil_img)

            out_path = OUT_DIR / out_file
            out_path.write_bytes(jpg_bytes)

            log(
                f"RESULT: name={name!r} quant_s={quant_s:.2f} model_vram_gb={model_vram_gb:.2f} "
                f"peak_vram_gb={peak_gb:.2f} first_s={t_first:.2f} steady_s={t_steady:.2f} "
                f"mae={mae:.2f} psnr_db={psnr:.1f} size_kb={len(jpg_bytes) // 1024} out={out_path}"
            )
        except Exception as exc:
            log(f"FAILED {name}: {exc!r}")
        finally:
            server.state.pipe = None
            if pipe is not None:
                del pipe
            if do_compile:
                torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nSaved log to {LOG_PATH}")


if __name__ == "__main__":
    main()
