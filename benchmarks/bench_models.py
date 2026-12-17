"""Benchmark ~7 GB VRAM SDXL checkpoints on GPU 1.

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/bench_models.py
"""

import gc
from pathlib import Path
import sys
import time

from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLPipeline
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

LOG_PATH = ROOT / "benchmarks" / "logs" / "bench_models.log"
OUT_DIR = ROOT / "benchmarks" / "outputs"

PROMPT = (
    "Deep royal indigo-blue long-sleeve open-knit floral crochet lace midi dress with boat neckline, "
    "intricate handmade openwork botanical crochet texture across the bodice and sleeves, "
    "flattering symmetrical side waist cut-outs exposing the midriff sides, "
    "flowing crochet-knit A-line skirt, editorial golden-hour coastal fashion photography on blonde model, "
    "ultra detailed yarn stitchwork, sharp focus"
)
NEG = "blurry, low quality, deformed, distorted anatomy, extra limbs, bad hands, watermark, text"
W, H = server.ASPECT_RATIOS["2:3"]
SEED = 42

CONFIGS = [
    {
        "name": "SDXL 1.0 Base",
        "model_id": "stabilityai/stable-diffusion-xl-base-1.0",
        "steps": 25,
        "cfg": 7.0,
        "use_dpm_karras": True,
        "out": "bench_sdxl_base.jpg",
    },
    {
        "name": "RealVisXL V5.0",
        "model_id": "SG161222/RealVisXL_V5.0",
        "steps": 25,
        "cfg": 6.0,
        "use_dpm_karras": True,
        "out": "bench_realvis_v5.jpg",
    },
    {
        "name": "RealVisXL V5.0 Lightning",
        "model_id": "SG161222/RealVisXL_V5.0_Lightning",
        "steps": 6,
        "cfg": 2.0,
        "use_dpm_karras": False,
        "out": "bench_realvis_v5_lightning.jpg",
    },
]


def main() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dtype = torch.bfloat16
    vae = AutoencoderKL.from_pretrained("madebyollin/sdxl-vae-fp16-fix", torch_dtype=dtype)

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    for cfg in CONFIGS:
        name = cfg["name"]
        model_id = cfg["model_id"]
        log(f"\n=== {name} ({model_id}) ===")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_load = time.monotonic()

        kwargs = {"vae": vae, "torch_dtype": dtype, "use_safetensors": True}
        try:
            pipe = StableDiffusionXLPipeline.from_pretrained(model_id, variant="fp16", **kwargs)
        except ValueError:
            pipe = StableDiffusionXLPipeline.from_pretrained(model_id, **kwargs)

        if cfg["use_dpm_karras"]:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                pipe.scheduler.config, use_karras_sigmas=True
            )
        pipe.set_progress_bar_config(disable=True)
        pipe.to("cuda")
        pipe.fuse_qkv_projections()
        pipe.unet.to(memory_format=torch.channels_last)
        load_s = time.monotonic() - t_load

        server.state.pipe = pipe
        server.state.device = "cuda"

        def run_once():
            torch.cuda.synchronize()
            t0 = time.monotonic()
            imgs = server._infer_sync(PROMPT, NEG, W, H, cfg["steps"], cfg["cfg"], 1, SEED)
            data, _ = server._encode_image(imgs[0], "jpeg")
            torch.cuda.synchronize()
            return time.monotonic() - t0, data

        t_first, _ = run_once()
        t_steady, jpg_bytes = run_once()
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        out_path = OUT_DIR / cfg["out"]
        out_path.write_bytes(jpg_bytes)

        log(
            f"RESULT: name={name!r} steps={cfg['steps']} cfg={cfg['cfg']} "
            f"scheduler={type(pipe.scheduler).__name__} load_s={load_s:.1f} "
            f"first_s={t_first:.2f} steady_s={t_steady:.2f} peak_vram_gb={peak_gb:.2f} "
            f"size_kb={len(jpg_bytes) // 1024} out={out_path}"
        )

        server.state.pipe = None
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nSaved log to {LOG_PATH}")


if __name__ == "__main__":
    main()
