"""Sweep denoising steps to find the latency/quality knee on a shared GPU.

Loads the real server pipeline (SDXL_QUANTIZATION / SDXL_COMPILE defaults), so
latency reflects the deployed config. Because the compiled UNet uses
dynamic=True, changing step count does NOT trigger a recompile.

For each step count it measures steady-state latency (per image), derives
ms/step, records peak VRAM, and saves the image so quality can be judged by
eye -- the knee is the lowest step count whose output still looks acceptable.
At the end it least-squares fits  total = overhead + steps * per_step  so you
can see how much latency is fixed (unrecoverable by cutting steps) vs
step-dependent.

Run (pick the GPU that has spare SM headroom via CUDA_VISIBLE_DEVICES):
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 SDXL_API_TOKEN=bench-token \
      .venv/bin/python benchmarks/bench_steps.py
"""

from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

LOG_PATH = ROOT / "benchmarks" / "logs" / "bench_steps.log"
OUT_DIR = ROOT / "benchmarks" / "outputs"

# Edit these to taste. For a Lightning model, use a short sweep + low CFG, e.g.
# STEPS = [2, 4, 6, 8] and CFG = 1.5.
STEPS = [4, 6, 8, 10, 12, 16, 20, 25, 30]
CFG = server.SDXL_DEFAULT_CFG
AR = "2:3"
SEED = 42

PROMPT = (
    "Deep royal indigo-blue long-sleeve open-knit floral crochet lace midi dress with boat neckline, "
    "intricate handmade openwork botanical crochet texture across the bodice and sleeves, "
    "flattering symmetrical side waist cut-outs exposing the midriff sides, "
    "flowing crochet-knit A-line skirt, editorial golden-hour coastal fashion photography on blonde model, "
    "ultra detailed yarn stitchwork, sharp focus"
)
NEG = "blurry, low quality, deformed, distorted anatomy, extra limbs, bad hands, watermark, text"


def _fit_overhead(steps_list: list[int], times_list: list[float]) -> tuple[float, float]:
    """Least-squares fit of total = overhead + steps * per_step. Returns (overhead_s, per_step_s)."""
    n = len(steps_list)
    sx = sum(steps_list)
    sy = sum(times_list)
    sxx = sum(s * s for s in steps_list)
    sxy = sum(s * t for s, t in zip(steps_list, times_list))
    denom = n * sxx - sx * sx
    if denom == 0:
        return (0.0, 0.0)
    per_step = (n * sxy - sx * sy) / denom
    overhead = (sy - per_step * sx) / n
    return (overhead, per_step)


def main() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    log("Loading pipeline via server._load_pipeline() "
        f"(quant={server.SDXL_QUANTIZATION}, compile={server.SDXL_COMPILE}) ...")
    t_load = time.monotonic()
    server._load_pipeline()
    if server.state.pipe is None:
        raise SystemExit(f"Pipeline failed to load: {server.state.load_error!r}")
    log(f"Loaded + warmed up in {time.monotonic() - t_load:.1f}s on {server.state.device}")

    if server.state.device != "cuda":
        raise SystemExit("This benchmark needs CUDA; got device=" + server.state.device)

    w, h = server.ASPECT_RATIOS[AR]
    log(f"\nmodel={server.SDXL_MODEL_ID} res={w}x{h} cfg={CFG} seed={SEED} ar={AR}\n")

    def run_once(steps: int):
        torch.cuda.synchronize()
        t0 = time.monotonic()
        imgs = server._infer_sync(PROMPT, NEG, w, h, steps, CFG, 1, SEED)
        data, _ = server._encode_image(imgs[0], "jpeg")
        torch.cuda.synchronize()
        return time.monotonic() - t0, data

    header = f"{'steps':>6} {'steady_s':>9} {'img/s':>7} {'ms/step':>8} {'peak_gb':>8} {'kb':>5}"
    log(header)
    log("-" * len(header))

    measured_steps: list[int] = []
    measured_times: list[float] = []

    for steps in STEPS:
        torch.cuda.reset_peak_memory_stats()
        run_once(steps)                      # warm the specific step count
        steady, jpg = run_once(steps)        # measured run
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        out_path = OUT_DIR / f"bench_steps_{steps:02d}.jpg"
        out_path.write_bytes(jpg)

        measured_steps.append(steps)
        measured_times.append(steady)
        log(f"{steps:>6} {steady:>9.3f} {1.0 / steady:>7.2f} "
            f"{steady / steps * 1000:>8.1f} {peak_gb:>8.2f} {len(jpg) // 1024:>5}")

    overhead, per_step = _fit_overhead(measured_steps, measured_times)
    log("")
    log(f"Linear fit: total ≈ {overhead:.3f}s fixed + steps × {per_step * 1000:.1f}ms")
    if overhead > 0:
        log(f"  -> fixed overhead is {overhead / measured_times[-1] * 100:.0f}% of the "
            f"{measured_steps[-1]}-step latency; the rest is recoverable by cutting steps.")
    log(f"\nImages saved to {OUT_DIR}/bench_steps_NN.jpg -- eyeball for the quality knee.")

    LOG_PATH.write_text("\n".join(lines) + "\n")
    log(f"Log saved to {LOG_PATH}")


if __name__ == "__main__":
    main()
