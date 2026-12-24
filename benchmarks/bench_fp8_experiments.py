"""Three-experiment FP8 W8A8 benchmark on RTX PRO 6000 Blackwell:
  1. FP8 W8A8 + BS=1
  2. FP8 W8A8 + BS=4 (unbucketed mixed 1/2/3-chunk prompts, padded to 3ch)
  3. Similar Chunk Bucketing + BS=4 (pure same-chunk BS=4 batches, zero padding)

Measures for each experiment (16 images = 2 rounds of 8 dress prompts, 832x1216, 25 steps, CFG 6.0):
  - Images/second
  - p50 & p95 latency
  - Peak VRAM (GB)
  - GPU SM utilization (%) & power (W) via 100 ms NVML telemetry
  - Actual DRAM bandwidth utilization (% & GB/s based on 1,597 GB/s GDDR7 peak)
  - Output quality: MAE / PSNR vs BF16 reference AND vs Exp 1 (FP8 BS=1), plus visual comparison sheet.

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=2 .venv/bin/python benchmarks/bench_fp8_experiments.py
"""

import asyncio
import gc
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

from diffusers import AutoencoderKL, DPMSolverMultistepScheduler, StableDiffusionXLPipeline
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402
from benchmarks.bench_hurt_batch4 import DRESS_SPECS, NEG, W, H, STEPS, CFG  # noqa: E402

LOG_PATH = ROOT / "benchmarks" / "logs" / "bench_fp8_experiments.log"
OUT_DIR = ROOT / "benchmarks" / "outputs" / "fp8_3exp"

# RTX PRO 6000 Blackwell Server Edition peak GDDR7 bandwidth (datasheet: 1,597 GB/s)
PEAK_GDDR7_GBS = 1597.0
GPU_INDEX = int(os.getenv("CUDA_VISIBLE_DEVICES", "2").split(",")[0])


class _NVMLSampler:
    """Samples GPU SM utilization, DRAM bus utilization, and power draw every 100 ms."""

    def __init__(self, gpu_idx: int) -> None:
        self.gpu_idx = gpu_idx
        self.samples: list[tuple[float, float, float]] = []
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.samples.clear()
        self._proc = subprocess.Popen(
            [
                "nvidia-smi",
                f"--id={self.gpu_idx}",
                "--query-gpu=utilization.gpu,utilization.memory,power.draw",
                "--format=csv,noheader,nounits",
                "-lms",
                "100",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) == 3:
                try:
                    self.samples.append((float(parts[0]), float(parts[1]), float(parts[2])))
                except ValueError:
                    pass

    def stop(self) -> dict[str, float]:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if not self.samples:
            return {
                "gpu_avg": 0.0,
                "gpu_max": 0.0,
                "mem_avg": 0.0,
                "mem_max": 0.0,
                "bw_avg_gbs": 0.0,
                "bw_max_gbs": 0.0,
                "power_avg_w": 0.0,
                "n_samples": 0,
            }
        # Trim leading/trailing idle samples (gpu_util < 5%) so we measure active compute window
        active = [s for s in self.samples if s[0] >= 5.0] or self.samples
        gpus = [s[0] for s in active]
        mems = [s[1] for s in active]
        pwrs = [s[2] for s in active]
        mem_avg = float(np.mean(mems))
        mem_max = float(np.max(mems))
        return {
            "gpu_avg": float(np.mean(gpus)),
            "gpu_max": float(np.max(gpus)),
            "mem_avg": mem_avg,
            "mem_max": mem_max,
            "bw_avg_gbs": mem_avg / 100.0 * PEAK_GDDR7_GBS,
            "bw_max_gbs": mem_max / 100.0 * PEAK_GDDR7_GBS,
            "power_avg_w": float(np.mean(pwrs)),
            "n_samples": len(active),
        }


def _parity(a_img: Image.Image, b_img: Image.Image) -> tuple[float, float]:
    a = np.asarray(a_img.convert("RGB"), dtype=np.float32)
    b = np.asarray(b_img.convert("RGB"), dtype=np.float32)
    mae = float(np.abs(a - b).mean())
    mse = float(np.mean((a - b) ** 2))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    return mae, psnr


def _load_pipe(quant: str, do_compile: bool) -> StableDiffusionXLPipeline:
    vae = AutoencoderKL.from_pretrained(server.SDXL_VAE_ID, torch_dtype=torch.bfloat16)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        server.SDXL_MODEL_ID,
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
    if quant != "none":
        server._apply_quantization(pipe, quant)
    if do_compile:
        pipe.unet.compile_repeated_blocks(dynamic=True)
    torch.cuda.empty_cache()
    return pipe


def _make_job(prompt: str, seed: int) -> server._BatchJob:
    return server._BatchJob(
        request=None,  # type: ignore[arg-type]
        endpoint="bench",
        prompt=prompt,
        negative_prompt=NEG,
        width=W,
        height=H,
        steps=STEPS,
        cfg_scale=CFG,
        samples=1,
        seed=seed,
        num_chunks=server._count_prompt_chunks(prompt, NEG),
        priority=0,
        enqueued_at=time.monotonic(),
        future=None,  # type: ignore[arg-type]
    )


def _percentiles(vals: list[float]) -> tuple[float, float]:
    arr = np.array(vals, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def _save_visual_sheet(
    bf16_imgs: dict[int, Image.Image],
    exp1_imgs: dict[int, Image.Image],
    exp2_imgs: dict[int, Image.Image],
    exp3_imgs: dict[int, Image.Image],
) -> Path:
    pick = [0, 3, 6, 2]  # 1ch emerald, 2ch houndstooth, 2ch Chantilly overlay, 3ch couture gown
    tw, th = 276, 404
    pad = 14
    hdr = 34
    rows = [
        ("BF16 Ref (BS=1)", bf16_imgs),
        ("Exp1: FP8 W8A8 BS=1", exp1_imgs),
        ("Exp2: FP8 W8A8 BS=4 (padded)", exp2_imgs),
        ("Exp3: Chunk-Bucket BS=4", exp3_imgs),
    ]
    sheet = Image.new(
        "RGB",
        (len(pick) * tw + (len(pick) + 1) * pad, len(rows) * (th + hdr) + (len(rows) + 1) * pad),
        (246, 247, 250),
    )
    draw = ImageDraw.Draw(sheet)

    for r_idx, (r_label, img_map) in enumerate(rows):
        y = pad + r_idx * (th + hdr + pad)
        for c_idx, d_idx in enumerate(pick):
            x = pad + c_idx * (tw + pad)
            img = img_map[d_idx]
            if r_idx == 0:
                title = f"BF16 Ref: {DRESS_SPECS[d_idx][0]}"
                color = (20, 20, 30)
            else:
                mae_bf, psnr_bf = _parity(bf16_imgs[d_idx], img)
                if r_idx == 1:
                    title = f"Exp1 BS=1 | vsBF16 {psnr_bf:.1f}dB"
                    color = (20, 90, 50)
                else:
                    mae_e1, psnr_e1 = _parity(exp1_imgs[d_idx], img)
                    title = f"Exp{r_idx} | vsBF16 {psnr_bf:.1f} | vsE1 {psnr_e1:.1f}dB"
                    color = (180, 30, 30) if mae_e1 > 10.0 else (20, 90, 50)
            draw.text((x, y + 8), title, fill=color)
            sheet.paste(img.resize((tw, th), Image.Resampling.LANCZOS), (x, y + hdr))

    out_path = OUT_DIR / "visual_comparison.jpg"
    sheet.save(out_path, format="JPEG", quality=92, subsampling=0)
    return out_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    log(f"GPU_INDEX={GPU_INDEX} ({torch.cuda.get_device_name(0)}), PEAK_GDDR7_GBS={PEAK_GDDR7_GBS:.0f} GB/s")

    # ------------------------------------------------------------------
    # Step 0: BF16 Reference Ground Truth (8 dresses, BS=1)
    # ------------------------------------------------------------------
    log("\n=== Step 0: Generating BF16 Ground-Truth Reference (8 dresses, BS=1) ===")
    pipe = _load_pipe("none", False)
    server.state.pipe = pipe
    server.state.device = "cuda"
    bf16_imgs: dict[int, Image.Image] = {}
    for i, (name, prompt) in enumerate(DRESS_SPECS):
        img = server._infer_sync(prompt, NEG, W, H, STEPS, CFG, 1, 42 + i)[0]
        bf16_imgs[i] = img
        img.save(OUT_DIR / f"bf16_{name}.jpg", quality=92, subsampling=0)
    log("BF16 reference done (8 images saved).")

    server.state.pipe = None
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Load FP8 W8A8 + compile_repeated_blocks(dynamic=True) + warm up
    # ------------------------------------------------------------------
    log("\n=== Loading FP8 W8A8 + compile_repeated_blocks(dynamic=True) ===")
    pipe = _load_pipe("fp8_w8a8", True)
    server.state.pipe = pipe
    server.state.device = "cuda"
    model_vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    log(f"FP8 W8A8 loaded: model_vram={model_vram_gb:.2f} GB")

    # Warmup BS=1 and BS=4 so zero cold-compile skews any experiment
    _ = server._infer_sync(DRESS_SPECS[0][1], NEG, W, H, 1, CFG, 1, 42)
    _ = server._infer_batch_sync([_make_job(DRESS_SPECS[i][1], 42 + i) for i in range(4)])
    torch.cuda.synchronize()
    log("Warmup complete (BS=1 & BS=4).")

    chunks = [server._count_prompt_chunks(p, NEG) for _, p in DRESS_SPECS]
    log("Prompt chunks: " + ", ".join(f"[{i}]={chunks[i]}ch" for i in range(8)))

    def summarize_quality(label: str, imgs: dict[int, Image.Image], ref_e1: dict[int, Image.Image] | None) -> None:
        bf_maes, bf_psnrs = [], []
        e1_maes, e1_psnrs = [], []
        for i in range(8):
            m, p = _parity(bf16_imgs[i], imgs[i])
            bf_maes.append(m)
            bf_psnrs.append(p)
            if ref_e1 is not None:
                m1, p1 = _parity(ref_e1[i], imgs[i])
                e1_maes.append(m1)
                e1_psnrs.append(p1)
                log(
                    f"    [{i}] {DRESS_SPECS[i][0]:26s} ({chunks[i]}ch) | "
                    f"vs BF16: MAE={m:5.2f} PSNR={p:4.1f}dB | vs Exp1(BS=1): MAE={m1:5.2f} PSNR={p1:4.1f}dB"
                )
            else:
                log(
                    f"    [{i}] {DRESS_SPECS[i][0]:26s} ({chunks[i]}ch) | "
                    f"vs BF16: MAE={m:5.2f} PSNR={p:4.1f}dB"
                )
        msg = f"  QUALITY {label}: vs BF16 avg MAE={np.mean(bf_maes):.2f}, avg PSNR={np.mean(bf_psnrs):.1f} dB"
        if ref_e1 is not None:
            msg += f" | vs Exp1 avg MAE={np.mean(e1_maes):.2f}, avg PSNR={np.mean(e1_psnrs):.1f} dB"
        log(msg)

    # ------------------------------------------------------------------
    # Experiment 1: FP8 W8A8 + BS=1 (16 images = 2 rounds x 8 dresses)
    # ------------------------------------------------------------------
    log("\n=== Experiment 1: FP8 W8A8 + BS=1 (16 images) ===")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sampler = _NVMLSampler(GPU_INDEX)
    exp1_lats: list[float] = []
    exp1_imgs: dict[int, Image.Image] = {}
    sampler.start()
    torch.cuda.synchronize()
    t_all = time.monotonic()
    for rnd in range(2):
        for i, (name, prompt) in enumerate(DRESS_SPECS):
            torch.cuda.synchronize()
            t0 = time.monotonic()
            img = server._infer_sync(prompt, NEG, W, H, STEPS, CFG, 1, 42 + i)[0]
            torch.cuda.synchronize()
            exp1_lats.append(time.monotonic() - t0)
            if rnd == 0:
                exp1_imgs[i] = img
                img.save(OUT_DIR / f"exp1_{name}.jpg", quality=92, subsampling=0)
    torch.cuda.synchronize()
    exp1_wall = time.monotonic() - t_all
    tel1 = sampler.stop()
    exp1_peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    p50_1, p95_1 = _percentiles(exp1_lats)
    log(
        f"EXP1 RESULT: imgs=16 wall_s={exp1_wall:.2f} img_per_s={16/exp1_wall:.3f} "
        f"p50_s={p50_1:.2f} p95_s={p95_1:.2f} peak_vram_gb={exp1_peak:.2f} "
        f"gpu_util={tel1['gpu_avg']:.1f}% (max {tel1['gpu_max']:.0f}%) "
        f"dram_util={tel1['mem_avg']:.1f}% (max {tel1['mem_max']:.0f}%) "
        f"dram_bw={tel1['bw_avg_gbs']:.0f} GB/s (peak {tel1['bw_max_gbs']:.0f} GB/s) "
        f"power={tel1['power_avg_w']:.0f}W"
    )
    summarize_quality("Exp1", exp1_imgs, None)

    # ------------------------------------------------------------------
    # Experiment 2: FP8 W8A8 + BS=4 (Unbucketed mixed 1/2/3ch -> padded 3ch)
    # ------------------------------------------------------------------
    log("\n=== Experiment 2: FP8 W8A8 + BS=4 (Unbucketed Mixed Chunks, Padded -> 3ch, 16 images = 4 batches) ===")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sampler = _NVMLSampler(GPU_INDEX)
    exp2_batch_lats: list[float] = []
    exp2_imgs: dict[int, Image.Image] = {}
    mixed_batches = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 2, 3],
        [4, 5, 6, 7],
    ]
    sampler.start()
    torch.cuda.synchronize()
    t_all = time.monotonic()
    for b_idx, idxs in enumerate(mixed_batches):
        jobs = [_make_job(DRESS_SPECS[i][1], 42 + i) for i in idxs]
        torch.cuda.synchronize()
        t0 = time.monotonic()
        grouped = server._infer_batch_sync(jobs)
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        exp2_batch_lats.extend([dt] * 4)
        if b_idx < 2:
            for i, imgs in zip(idxs, grouped):
                exp2_imgs[i] = imgs[0]
                imgs[0].save(OUT_DIR / f"exp2_{DRESS_SPECS[i][0]}.jpg", quality=92, subsampling=0)
    torch.cuda.synchronize()
    exp2_wall = time.monotonic() - t_all
    tel2 = sampler.stop()
    exp2_peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    p50_2, p95_2 = _percentiles(exp2_batch_lats)
    log(
        f"EXP2 RESULT: imgs=16 wall_s={exp2_wall:.2f} img_per_s={16/exp2_wall:.3f} "
        f"p50_s={p50_2:.2f} p95_s={p95_2:.2f} peak_vram_gb={exp2_peak:.2f} "
        f"gpu_util={tel2['gpu_avg']:.1f}% (max {tel2['gpu_max']:.0f}%) "
        f"dram_util={tel2['mem_avg']:.1f}% (max {tel2['mem_max']:.0f}%) "
        f"dram_bw={tel2['bw_avg_gbs']:.0f} GB/s (peak {tel2['bw_max_gbs']:.0f} GB/s) "
        f"power={tel2['power_avg_w']:.0f}W"
    )
    summarize_quality("Exp2", exp2_imgs, exp1_imgs)

    # ------------------------------------------------------------------
    # Experiment 3: Similar Chunk Bucketing + BS=4 (Pure 1ch, 2ch, 2ch, 3ch batches)
    # ------------------------------------------------------------------
    log("\n=== Experiment 3: Similar Chunk Bucketing + BS=4 (Zero Cross-Chunk Padding, 16 images = 4 batches) ===")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sampler = _NVMLSampler(GPU_INDEX)
    exp3_batch_lats: list[float] = []
    exp3_imgs: dict[int, Image.Image] = {}
    # Same exact 16 dress generations as Exp 1 & Exp 2 (2x each of the 8 dresses), grouped by chunk count:
    bucketed_batches = [
        ("1ch", [0, 4, 0, 4]),  # 4 x 1-chunk
        ("2ch", [1, 3, 5, 6]),  # 4 x 2-chunk
        ("2ch", [1, 3, 5, 6]),  # 4 x 2-chunk
        ("3ch", [2, 7, 2, 7]),  # 4 x 3-chunk
    ]
    sampler.start()
    torch.cuda.synchronize()
    t_all = time.monotonic()
    for ch_label, idxs in bucketed_batches:
        jobs = [_make_job(DRESS_SPECS[i][1], 42 + i) for i in idxs]
        torch.cuda.synchronize()
        t0 = time.monotonic()
        grouped = server._infer_batch_sync(jobs)
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        exp3_batch_lats.extend([dt] * 4)
        log(f"  BUCKET {ch_label} batch (idxs={idxs}): wall_s={dt:.2f} ({dt/4:.2f} s/img)")
        for i, imgs in zip(idxs, grouped):
            if i not in exp3_imgs:
                exp3_imgs[i] = imgs[0]
                imgs[0].save(OUT_DIR / f"exp3_{DRESS_SPECS[i][0]}.jpg", quality=92, subsampling=0)
    torch.cuda.synchronize()
    exp3_wall = time.monotonic() - t_all
    tel3 = sampler.stop()
    exp3_peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    p50_3, p95_3 = _percentiles(exp3_batch_lats)
    log(
        f"EXP3 RESULT: imgs=16 wall_s={exp3_wall:.2f} img_per_s={16/exp3_wall:.3f} "
        f"p50_s={p50_3:.2f} p95_s={p95_3:.2f} peak_vram_gb={exp3_peak:.2f} "
        f"gpu_util={tel3['gpu_avg']:.1f}% (max {tel3['gpu_max']:.0f}%) "
        f"dram_util={tel3['mem_avg']:.1f}% (max {tel3['mem_max']:.0f}%) "
        f"dram_bw={tel3['bw_avg_gbs']:.0f} GB/s (peak {tel3['bw_max_gbs']:.0f} GB/s) "
        f"power={tel3['power_avg_w']:.0f}W"
    )
    summarize_quality("Exp3", exp3_imgs, exp1_imgs)

    sheet_path = _save_visual_sheet(bf16_imgs, exp1_imgs, exp2_imgs, exp3_imgs)
    log(f"\nSaved visual comparison sheet to {sheet_path}")

    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"Saved log to {LOG_PATH}")


if __name__ == "__main__":
    main()
