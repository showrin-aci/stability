"""Benchmark BF16 vs INT8 (weight-only & W8A8 dynamic, eager & compiled) on RealVisXL V5.0.

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/bench_int8.py
"""

import gc
from pathlib import Path
import sys
import time

from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLPipeline
import torch
from torchao.quantization import (
    Int8DynamicActivationInt8WeightConfig,
    Int8WeightOnlyConfig,
    quantize_,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

LOG_PATH = ROOT / "benchmarks" / "logs" / "bench_int8.log"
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
    ("BF16 Baseline", "bf16", False, "unet", "bench_bf16_base.jpg"),
    ("BF16 + torch.compile", "bf16", True, "unet", "bench_bf16_compile.jpg"),
    ("INT8 Weight-Only (UNet)", "int8_wo", False, "unet", "bench_int8_wo_unet.jpg"),
    ("INT8 Weight-Only (ALL: UNet+CLIP+VAE)", "int8_wo", False, "all", "bench_int8_wo_all.jpg"),
    ("INT8 W8A8 Dynamic (UNet, eager)", "int8_w8a8", False, "unet", "bench_int8_w8a8_eager.jpg"),
    ("INT8 W8A8 Dynamic (UNet + compile)", "int8_w8a8", True, "unet", "bench_int8_w8a8_compile.jpg"),
]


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
    return pipe


def main() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    for name, mode, do_compile, scope, out_file in CASES:
        log(f"\n=== {name} ===")
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            pipe = load_base()
            t_q0 = time.monotonic()
            if mode == "int8_wo":
                cfg = Int8WeightOnlyConfig()
                quantize_(pipe.unet, cfg)
                if scope == "all":
                    quantize_(pipe.text_encoder, cfg)
                    quantize_(pipe.text_encoder_2, cfg)
                    quantize_(pipe.vae, cfg)
            elif mode == "int8_w8a8":
                cfg = Int8DynamicActivationInt8WeightConfig()
                quantize_(pipe.unet, cfg)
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
                return time.monotonic() - t0, data

            torch.cuda.reset_peak_memory_stats()
            t_first, _ = run_once()
            t_steady_1, _ = run_once()
            t_steady_2, jpg_bytes = run_once()
            t_steady = min(t_steady_1, t_steady_2)
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

            out_path = OUT_DIR / out_file
            out_path.write_bytes(jpg_bytes)

            log(
                f"RESULT: name={name!r} quant_s={quant_s:.2f} model_vram_gb={model_vram_gb:.2f} "
                f"peak_vram_gb={peak_gb:.2f} first_s={t_first:.2f} steady_s={t_steady:.2f} "
                f"size_kb={len(jpg_bytes) // 1024} out={out_path}"
            )

            server.state.pipe = None
            del pipe
            if do_compile:
                torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            log(f"FAILED {name}: {exc!r}")

    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nSaved log to {LOG_PATH}")


if __name__ == "__main__":
    main()
