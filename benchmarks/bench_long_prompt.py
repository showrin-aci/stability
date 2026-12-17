"""Benchmark truncated (stock 77-token CLIP) vs chunked long-prompt encoding on SDXL 1.0 Base.

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmarks/bench_long_prompt.py
"""

from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

LOG_PATH = ROOT / "benchmarks" / "logs" / "bench_long_prompt.log"
OUT_DIR = ROOT / "benchmarks" / "outputs"

PROMPT = (
    "Crisp pure white cotton broderie anglaise eyelet off-the-shoulder mini sundress, "
    "wide scalloped eyelet ruffle flounce draping off the shoulders across the bust and upper arms, "
    "fitted smocked elastic waist, flared above-the-knee A-line mini skirt with scalloped embroidered "
    "eyelet hem tier, delicate perforated floral eyelet lace texture, full-length front view on "
    "fashion model standing naturally, bright clean outdoor daylight editorial fashion photography, "
    "ultra detailed fabric weave, sharp focus"
)
NEG = "blurry, low quality, deformed, distorted anatomy, extra limbs, cropped head, watermark, text"
W, H = server.ASPECT_RATIOS["2:3"]
STEPS, CFG, SEED = 25, 7.0, 42


def main() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    server._load_pipeline()
    if server.state.load_error:
        raise RuntimeError(server.state.load_error)

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    # 1. Stock diffusers call (truncates at 77 CLIP tokens)
    torch.cuda.synchronize()
    t0 = time.monotonic()
    with server.gpu_lock, torch.inference_mode():
        img_trunc = server.state.pipe(
            prompt=PROMPT,
            negative_prompt=None,
            width=W,
            height=H,
            num_inference_steps=STEPS,
            guidance_scale=CFG,
            generator=server._make_generator(SEED),
        ).images[0]
    data_trunc, _ = server._encode_image(img_trunc, "jpeg")
    torch.cuda.synchronize()
    t_trunc = time.monotonic() - t0
    out_trunc = OUT_DIR / "sundress_test.jpg"
    out_trunc.write_bytes(data_trunc)
    log(f"RESULT: mode='truncated_77' steady_s={t_trunc:.2f} size_kb={len(data_trunc)//1024} out={out_trunc}")

    # 2. Chunked long-prompt call via server._infer_sync (all 106 tokens)
    def run_long():
        torch.cuda.synchronize()
        t0 = time.monotonic()
        imgs = server._infer_sync(PROMPT, NEG, W, H, STEPS, CFG, 1, SEED)
        data, _ = server._encode_image(imgs[0], "jpeg")
        torch.cuda.synchronize()
        return time.monotonic() - t0, data

    t_first, _ = run_long()
    t_steady, data_long = run_long()
    out_long = OUT_DIR / "sundress_test_long.jpg"
    out_long.write_bytes(data_long)
    log(
        f"RESULT: mode='long_prompt_chunked' first_s={t_first:.2f} steady_s={t_steady:.2f} "
        f"size_kb={len(data_long)//1024} out={out_long}"
    )

    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nSaved log to {LOG_PATH}")


if __name__ == "__main__":
    main()
