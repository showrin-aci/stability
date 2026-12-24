"""Experiments C, D, and E on the Top-2 Aspect Ratios (AR1: 832x1216, AR5: 896x1120):

  Experiment C — Cropping vs. Fit-with-Padding (2:3 -> 1:1, 4:5, 16:9):
    Measures foreground dress visibility %, hemline/neckline loss, and generates visual sheet.

  Experiment D — Batch Performance per Top-2 Resolutions (AR1 832x1216 & AR5 896x1120):
    D1: BS=1 | D2: BS=2 | D3: BS=4 (mixed chunks) | D4: BS=4 + Similar Chunk Bucketing | D5: BS=8.

  Experiment E — Mixed Aspect Ratio Requests (exact 6 concurrent requests A..F):
    A: 832x1216, B: 1024x1024, C: 896x1120, D: 1024x576, E: 832x1216, F: 896x1344.
    Verifies same-resolution coalescing (A+E), queue waiting time, p95 latency, and GPU utilization.

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=2 SDXL_API_TOKEN=bench-token \
      .venv/bin/python benchmarks/exp_cde_crop_batch_mixed.py
"""

import asyncio
import json
import os
from pathlib import Path
import sys
import time

import httpx
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402
from benchmarks.exp_ab_aspect_ratios import (  # noqa: E402
    CATEGORY_PROMPTS,
    EXP_A_SPECS,
    NEG,
    STEPS,
    CFG,
    _NVMLSampler,
    _load_pipe,
    _make_job,
    _run_chunk_bucketed_bs4,
)

LOG_PATH = ROOT / "benchmarks" / "logs" / "exp_cde_results.log"
JSON_PATH = ROOT / "benchmarks" / "logs" / "exp_cde_results.json"
OUT_DIR = ROOT / "benchmarks" / "outputs" / "ar_study"
GPU_INDEX = int(os.getenv("CUDA_VISIBLE_DEVICES", "2").split(",")[0])


def _fg_mask(img: Image.Image) -> np.ndarray:
    """Rough foreground (garment+subject) mask using distance from corner backdrop median."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    corners = np.concatenate([
        arr[:20, :20].reshape(-1, 3),
        arr[:20, -20:].reshape(-1, 3),
        arr[-20:, :20].reshape(-1, 3),
        arr[-20:, -20:].reshape(-1, 3),
    ])
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(arr - bg, axis=-1)
    return dist > 28.0


def _center_crop(img: Image.Image, tw: int, th: int) -> tuple[Image.Image, tuple[int, int, int, int]]:
    iw, ih = img.size
    tr, cr = tw / th, iw / ih
    if tr > cr:
        nh = int(round(iw / tr))
        top = (ih - nh) // 2
        box = (0, top, iw, top + nh)
    else:
        nw = int(round(ih * tr))
        left = (iw - nw) // 2
        box = (left, 0, left + nw, ih)
    return img.crop(box).resize((tw, th), Image.Resampling.LANCZOS), box


def _fit_with_padding(img: Image.Image, tw: int, th: int) -> tuple[Image.Image, float]:
    """Fit entire source image inside (tw, th) using backdrop-matched side padding."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    bg = tuple(int(v) for v in np.median(
        np.concatenate([arr[:20, :20].reshape(-1, 3), arr[:20, -20:].reshape(-1, 3)]), axis=0
    ))
    scale = min(tw / img.width, th / img.height)
    nw, nh = int(round(img.width * scale)), int(round(img.height * scale))
    canvas = Image.new("RGB", (tw, th), bg)
    canvas.paste(img.resize((nw, nh), Image.Resampling.LANCZOS), ((tw - nw) // 2, (th - nh) // 2))
    pad_frac = 1.0 - (nw * nh) / (tw * th)
    return canvas, pad_frac


def run_exp_c(log) -> dict:
    log("\n=== EXPERIMENT C: Cropping vs. Fit-with-Padding (Source 2:3 832x1216 -> 1:1, 4:5, 16:9) ===")
    src_dir = OUT_DIR / "expA_AR1_832x1216"
    sample_names = [
        ("Long", CATEGORY_PROMPTS["long_dress"][0][0]),
        ("Short", CATEGORY_PROMPTS["short_dress"][0][0]),
        ("Wide", CATEGORY_PROMPTS["wide_gown"][0][0]),
        ("Fitted", CATEGORY_PROMPTS["fitted_dress"][0][0]),
    ]
    targets = [
        ("1:1", 1024, 1024),
        ("4:5", 896, 1120),
        ("16:9", 1024, 576),
    ]
    results = {}

    # Visual sheet: 4 rows (Long, Short, Wide, Fitted) x 6 cols (3 center crops + 3 fit-with-padding)
    cw, ch_px = 230, 230
    pad, hdr = 10, 28
    sheet = Image.new("RGB", (6 * cw + 7 * pad, 4 * (ch_px + hdr) + 5 * pad + 24), (246, 247, 250))
    draw = ImageDraw.Draw(sheet)
    col_titles = [
        "Crop 2:3->4:5", "Crop 2:3->1:1", "Crop 2:3->16:9",
        "Pad 2:3->4:5", "Pad 2:3->1:1", "Pad 2:3->16:9",
    ]
    for c, title in enumerate(col_titles):
        draw.text((pad + c * (cw + pad) + 4, 6), title, fill=(20, 25, 60))

    # Order targets as 4:5, 1:1, 16:9 for intuitive progression
    ordered_targets = [("4:5", 896, 1120), ("1:1", 1024, 1024), ("16:9", 1024, 576)]

    for t_ratio, tw, th in ordered_targets:
        vis_pcts, top_lost, bot_lost = [], [], []
        pad_pcts = []
        for _, name in sample_names:
            img = Image.open(src_dir / f"{name}.jpg")
            mask = _fg_mask(img)
            total_fg = max(1, int(mask.sum()))
            _, (x0, y0, x1, y1) = _center_crop(img, tw, th)
            kept_fg = int(mask[y0:y1, x0:x1].sum())
            vis_pcts.append(100.0 * kept_fg / total_fg)
            top_lost.append(100.0 * int(mask[:y0, :].sum()) / total_fg)
            bot_lost.append(100.0 * int(mask[y1:, :].sum()) / total_fg)
            _, pfrac = _fit_with_padding(img, tw, th)
            pad_pcts.append(100.0 * pfrac)

        results[f"crop_2:3_to_{t_ratio}"] = {
            "dress_visible_pct": round(float(np.mean(vis_pcts)), 1),
            "top_cut_pct": round(float(np.mean(top_lost)), 1),
            "bottom_hem_cut_pct": round(float(np.mean(bot_lost)), 1),
        }
        results[f"pad_2:3_to_{t_ratio}"] = {
            "dress_visible_pct": 100.0,
            "added_padding_pct": round(float(np.mean(pad_pcts)), 1),
        }
        log(
            f"  2:3 -> {t_ratio:4s} CENTER CROP | dress_visible={np.mean(vis_pcts):5.1f}% "
            f"| top_cut={np.mean(top_lost):4.1f}% | bottom_hem_cut={np.mean(bot_lost):4.1f}%"
        )
        log(
            f"  2:3 -> {t_ratio:4s} FIT+PADDING | dress_visible=100.0% | synthetic_padding_area={np.mean(pad_pcts):4.1f}%"
        )

    for r, (cat_lbl, name) in enumerate(sample_names):
        img = Image.open(src_dir / f"{name}.jpg")
        y = 24 + pad + r * (ch_px + hdr + pad)
        for idx_t, (t_ratio, tw, th) in enumerate(ordered_targets):
            c_img, _ = _center_crop(img, tw, th)
            p_img, _ = _fit_with_padding(img, tw, th)
            for col_off, out_im in ((idx_t, c_img), (3 + idx_t, p_img)):
                x = pad + col_off * (cw + pad)
                draw.text((x + 2, y + 6), f"{cat_lbl} ({t_ratio})", fill=(35, 40, 50))
                scale = min(cw / out_im.width, ch_px / out_im.height)
                nw, nh = int(round(out_im.width * scale)), int(round(out_im.height * scale))
                draw.rectangle((x, y + hdr, x + cw, y + hdr + ch_px), fill=(228, 231, 236))
                sheet.paste(
                    out_im.resize((nw, nh), Image.Resampling.LANCZOS),
                    (x + (cw - nw) // 2, y + hdr + (ch_px - nh) // 2),
                )

    sheet_path = OUT_DIR / "expC_crop_vs_pad.jpg"
    sheet.save(sheet_path, format="JPEG", quality=92, subsampling=0)
    log(f"  Saved Experiment C sheet -> {sheet_path}")
    return results


def run_exp_d(log) -> dict:
    log("\n=== EXPERIMENT D: Batch Performance per Top-2 Resolutions (AR1 832x1216 & AR5 896x1120) ===")
    top2 = [("AR1", "2:3", 832, 1216), ("AR5", "4:5", 896, 1120)]
    # Use 8 prompts (mixed 1ch/2ch/3ch) repeated 2x = 16 images for D1..D5 (BS=8 runs 2 batches of 8 = 16 imgs!)
    from benchmarks.bench_hurt_batch4 import DRESS_SPECS as MIXED8
    items_16 = [(f"{n}_r{r}", p, 42 + i + r * 100) for r in range(2) for i, (n, p) in enumerate(MIXED8)]

    exp_d_results = {}
    for ar_id, ratio, w, h in top2:
        log(f"\n--- {ar_id} ({ratio}, {w}x{h}) ---")
        exp_d_results[ar_id] = {}
        # Warmup 1 step for this resolution
        _ = server._infer_sync(MIXED8[0][1], NEG, w, h, 1, CFG, 1, 42)
        torch.cuda.synchronize()

        for test_id, mode, bs in [
            ("D1", "bs1", 1),
            ("D2", "bs2", 2),
            ("D3", "bs4_unbucketed", 4),
            ("D4", "bs4_bucketed", 4),
            ("D5", "bs8", 8),
        ]:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            sampler = _NVMLSampler(GPU_INDEX)
            lats: list[float] = []
            sampler.start()
            torch.cuda.synchronize()
            t_all = time.monotonic()
            try:
                if mode == "bs1":
                    for _, prompt, seed in items_16:
                        torch.cuda.synchronize()
                        t0 = time.monotonic()
                        _ = server._infer_sync(prompt, NEG, w, h, STEPS, CFG, 1, seed)
                        torch.cuda.synchronize()
                        lats.append(time.monotonic() - t0)
                elif mode == "bs4_bucketed":
                    _, lats, _ = _run_chunk_bucketed_bs4(items_16, w, h)
                else:
                    for start in range(0, len(items_16), bs):
                        sl = items_16[start : start + bs]
                        jobs = [_make_job(p, w, h, seed) for _, p, seed in sl]
                        torch.cuda.synchronize()
                        t0 = time.monotonic()
                        _ = server._infer_batch_sync(jobs)
                        torch.cuda.synchronize()
                        dt = time.monotonic() - t0
                        lats.extend([dt] * len(jobs))
                torch.cuda.synchronize()
                wall_s = time.monotonic() - t_all
                tel = sampler.stop()
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                p50 = float(np.percentile(lats, 50))
                p95 = float(np.percentile(lats, 95))
                rec = {
                    "mode": mode,
                    "bs": bs,
                    "wall_s": round(wall_s, 2),
                    "img_per_s": round(16.0 / wall_s, 3),
                    "s_per_img": round(wall_s / 16.0, 2),
                    "p50_s": round(p50, 2),
                    "p95_s": round(p95, 2),
                    "peak_vram_gb": round(peak_gb, 2),
                    "gpu_util_avg": round(tel["gpu_avg"], 1),
                    "dram_util_avg": round(tel["mem_avg"], 1),
                    "dram_bw_avg_gbs": round(tel["bw_avg_gbs"], 0),
                    "power_avg_w": round(tel["power_avg_w"], 0),
                    "status": "ok",
                }
                exp_d_results[ar_id][test_id] = rec
                log(
                    f"  {test_id} ({mode:14s}): wall={rec['wall_s']:5.2f}s | {rec['img_per_s']:.3f} img/s "
                    f"| p50={rec['p50_s']:.2f}s p95={rec['p95_s']:.2f}s | peakVRAM={rec['peak_vram_gb']:.2f}GB "
                    f"| GPU={rec['gpu_util_avg']:.1f}% | DRAM={rec['dram_util_avg']:.1f}% ({rec['dram_bw_avg_gbs']:.0f} GB/s)"
                )
            except Exception as exc:
                sampler.stop()
                exp_d_results[ar_id][test_id] = {"mode": mode, "bs": bs, "status": f"error: {exc!r}"}
                log(f"  {test_id} ({mode}) FAILED: {exc!r}")
                torch.cuda.empty_cache()

    return exp_d_results


async def run_exp_e(log) -> dict:
    log("\n=== EXPERIMENT E: Mixed Aspect Ratio Requests (6 Simultaneous Requests A..F) ===")
    # Use the exact 6 resolutions requested:
    # A: 832x1216, B: 1024x1024, C: 896x1120 (NOTE: _round_to_64 in /v1 rounds 1120->1152!),
    # D: 1024x576, E: 832x1216, F: 896x1344
    mixed_reqs = [
        ("Req_A", 832, 1216, CATEGORY_PROMPTS["long_dress"][0][1], 42),
        ("Req_B", 1024, 1024, CATEGORY_PROMPTS["short_dress"][0][1], 43),
        ("Req_C", 896, 1120, CATEGORY_PROMPTS["wide_gown"][0][1], 44),
        ("Req_D", 1024, 576, CATEGORY_PROMPTS["fitted_dress"][0][1], 45),
        ("Req_E", 832, 1216, CATEGORY_PROMPTS["long_dress"][1][1], 46),
        ("Req_F", 896, 1344, CATEGORY_PROMPTS["wide_gown"][1][1], 47),
    ]

    # Submit directly through server.batch_scheduler to test exact 896x1120 without _round_to_64 rounding
    class _DummyReq:
        async def is_disconnected(self) -> bool:
            return False

    server.batch_scheduler.start()
    server.state.ready = True
    server.state.load_error = None

    # Reset metrics counters snapshot
    b_before = server.metrics.batches_total
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sampler = _NVMLSampler(GPU_INDEX)
    sampler.start()
    t_all = time.monotonic()

    async def _submit_one(name: str, w: int, h: int, prompt: str, seed: int) -> dict:
        ts = time.monotonic()
        imgs, qms, ims, bsize = await server.batch_scheduler.submit(
            request=_DummyReq(),  # type: ignore[arg-type]
            endpoint="expE",
            prompt=prompt,
            negative_prompt=NEG,
            width=w,
            height=h,
            steps=STEPS,
            cfg_scale=CFG,
            samples=1,
            seed=seed,
            priority=0,
        )
        return {
            "name": name,
            "size": f"{w}x{h}",
            "chunks": server._count_prompt_chunks(prompt, NEG),
            "queue_ms": qms,
            "infer_ms": ims,
            "batch_size": bsize,
            "total_s": round(time.monotonic() - ts, 2),
        }

    req_results = await asyncio.gather(*[_submit_one(*r) for r in mixed_reqs])
    wall_s = time.monotonic() - t_all
    tel = sampler.stop()
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    batches_executed = server.metrics.batches_total - b_before
    await server.batch_scheduler.stop()

    lats = [r["total_s"] for r in req_results]
    q_waits = [r["queue_ms"] / 1000.0 for r in req_results]
    p50 = float(np.percentile(lats, 50))
    p95 = float(np.percentile(lats, 95))

    for r in sorted(req_results, key=lambda x: x["total_s"]):
        log(
            f"  {r['name']} ({r['size']:9s}, {r['chunks']}ch): batch_size={r['batch_size']} "
            f"| queue={r['queue_ms']:5d}ms | infer={r['infer_ms']:4d}ms | total={r['total_s']:.2f}s"
        )
    log(
        f"EXP E SUMMARY: 6 mixed requests -> {batches_executed} GPU batches | wall={wall_s:.2f}s "
        f"| {6/wall_s:.3f} img/s | p50={p50:.2f}s p95={p95:.2f}s | avg_queue={np.mean(q_waits):.2f}s "
        f"| peakVRAM={peak_gb:.2f}GB | GPU={tel['gpu_avg']:.1f}% | DRAM={tel['mem_avg']:.1f}% ({tel['bw_avg_gbs']:.0f} GB/s)"
    )
    return {
        "requests": req_results,
        "batches_executed": batches_executed,
        "wall_s": round(wall_s, 2),
        "img_per_s": round(6.0 / wall_s, 3),
        "p50_s": round(p50, 2),
        "p95_s": round(p95, 2),
        "avg_queue_s": round(float(np.mean(q_waits)), 2),
        "peak_vram_gb": round(peak_gb, 2),
        "gpu_util_avg": round(tel["gpu_avg"], 1),
        "dram_bw_avg_gbs": round(tel["bw_avg_gbs"], 0),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    # Experiment C needs no GPU (uses saved AR1 2:3 dresses from Exp A)
    exp_c_res = run_exp_c(log)

    # Load winning FP8 W8A8 + compile_repeated_blocks(dynamic=True) once for Exp D & E
    log("\n=== Loading Winning Config for Exp D & E ===")
    pipe = _load_pipe("fp8_w8a8", True)
    server.state.pipe = pipe
    server.state.device = "cuda"
    _ = server._infer_sync(EXP_A_SPECS[0][1], NEG, 832, 1216, 1, CFG, 1, 42)
    _ = server._infer_batch_sync([_make_job(EXP_A_SPECS[i][1], 832, 1216, 42 + i) for i in range(4)])
    torch.cuda.synchronize()

    exp_d_res = run_exp_d(log)
    exp_e_res = asyncio.run(run_exp_e(log))

    payload = {"exp_c": exp_c_res, "exp_d": exp_d_res, "exp_e": exp_e_res}
    JSON_PATH.write_text(json.dumps(payload, indent=2))
    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"Saved results to {JSON_PATH} and {LOG_PATH}")


if __name__ == "__main__":
    main()
