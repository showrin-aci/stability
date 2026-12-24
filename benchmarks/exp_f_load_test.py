"""Experiment F: Production Load Test (4, 8, 16, 32, 50, 100 concurrent requests)
+ Shared-GPU Contention Test (simulating co-located FluxRT / Live VTON workload on same GPU).

Tests on the winning configuration (RealVisXL V5.0 + FP8 W8A8 + compile_repeated_blocks(dynamic=True)
+ Similar Chunk Bucketing + BS=4, AR1 832x1216, 25 steps, CFG 6.0):
  - Part 1: Default production backpressure (SDXL_MAX_QUEUE_DEPTH=16) on F1..F6 (shows 503 shedding >16).
  - Part 2: Deep-queue saturation (SDXL_MAX_QUEUE_DEPTH=128) on F4=32, F5=50, F6=100 (measures full
    saturated throughput, p50/p95/p99 latency, queue wait, peak VRAM, GPU util, and output consistency).
  - Part 3: Shared-GPU contention test (8 concurrent SDXL requests alongside a co-located 16 GB /
    heavy matmul GPU workload simulating FluxRT / Live VTON sharing the same Blackwell GPU).

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=2 SDXL_API_TOKEN=bench-token \
      .venv/bin/python benchmarks/exp_f_load_test.py
"""

import asyncio
import json
import math
import os
from pathlib import Path
import sys
import threading
import time

import httpx
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402
from benchmarks.exp_ab_aspect_ratios import (  # noqa: E402
    CATEGORY_PROMPTS,
    NEG,
    STEPS,
    CFG,
    _NVMLSampler,
)

LOG_PATH = ROOT / "benchmarks" / "logs" / "exp_f_load_test.log"
JSON_PATH = ROOT / "benchmarks" / "logs" / "exp_f_results.json"
OUT_DIR = ROOT / "benchmarks" / "outputs" / "ar_study"
GPU_INDEX = int(os.getenv("CUDA_VISIBLE_DEVICES", "2").split(",")[0])


def _parity_bytes(ref_img: Image.Image, jpg_bytes: bytes) -> tuple[float, float]:
    import io
    img = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
    a = np.asarray(ref_img.convert("RGB"), dtype=np.float32)
    b = np.asarray(img, dtype=np.float32)
    mae = float(np.abs(a - b).mean())
    mse = float(np.mean((a - b) ** 2))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    return mae, psnr


async def _run_concurrency_level(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    n_concurrent: int,
    prompts: list[str],
    ref_img0: Image.Image,
) -> dict:
    """Fire n_concurrent simultaneous POST /v2beta requests (2:3, 832x1216)."""
    q_sum_before = server.metrics.queue_duration.total
    q_cnt_before = server.metrics.queue_duration.count
    b_before = server.metrics.batches_total

    torch.cuda.reset_peak_memory_stats()
    sampler = _NVMLSampler(GPU_INDEX)
    sampler.start()
    t_all = time.monotonic()

    async def _one(i: int) -> tuple[int, int, float, bytes]:
        ts = time.monotonic()
        resp = await client.post(
            "/v2beta/stable-image/generate/core",
            headers=headers,
            files={
                "prompt": (None, prompts[i % len(prompts)]),
                "negative_prompt": (None, NEG),
                "aspect_ratio": (None, "2:3"),
                "output_format": (None, "jpeg"),
                "seed": (None, str(42 if i == 0 else 100 + i)),
            },
        )
        return i, resp.status_code, time.monotonic() - ts, resp.content

    outcomes = await asyncio.gather(*[_one(i) for i in range(n_concurrent)])
    wall_s = time.monotonic() - t_all
    tel = sampler.stop()
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    ok_rows = [r for r in outcomes if r[1] == 200]
    fail_rows = [r for r in outcomes if r[1] != 200]
    ok_lats = [r[2] for r in ok_rows]
    p50 = float(np.percentile(ok_lats, 50)) if ok_lats else 0.0
    p95 = float(np.percentile(ok_lats, 95)) if ok_lats else 0.0
    p99 = float(np.percentile(ok_lats, 99)) if ok_lats else 0.0

    q_delta_cnt = max(1, server.metrics.queue_duration.count - q_cnt_before)
    avg_q_s = (server.metrics.queue_duration.total - q_sum_before) / q_delta_cnt
    batches_run = server.metrics.batches_total - b_before

    # Check output consistency on item 0 (same prompt + seed=42)
    consistency_psnr = None
    consistency_mae = None
    for idx, code, _, content in ok_rows:
        if idx == 0:
            consistency_mae, consistency_psnr = _parity_bytes(ref_img0, content)
            break

    return {
        "concurrent": n_concurrent,
        "max_queue_depth": server.SDXL_MAX_QUEUE_DEPTH,
        "succeeded": len(ok_rows),
        "failed": len(fail_rows),
        "fail_codes": {str(c): sum(1 for r in fail_rows if r[1] == c) for c in set(r[1] for r in fail_rows)},
        "batches": batches_run,
        "wall_s": round(wall_s, 2),
        "img_per_s": round(len(ok_rows) / wall_s, 3) if wall_s > 0 else 0.0,
        "p50_s": round(p50, 2),
        "p95_s": round(p95, 2),
        "p99_s": round(p99, 2),
        "avg_queue_s": round(avg_q_s, 2),
        "peak_vram_gb": round(peak_gb, 2),
        "gpu_util_avg": round(tel["gpu_avg"], 1),
        "dram_util_avg": round(tel["mem_avg"], 1),
        "dram_bw_avg_gbs": round(tel["bw_avg_gbs"], 0),
        "consistency_mae": round(consistency_mae, 2) if consistency_mae is not None else None,
        "consistency_psnr_db": round(consistency_psnr, 1) if consistency_psnr is not None else None,
    }


async def run_all() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    headers = {"Authorization": f"Bearer {server.SDXL_API_TOKEN}"}
    # 16 diverse dress prompts across all 4 categories (first prompt matches AR1 reference seed=42)
    prompts = [
        CATEGORY_PROMPTS[cat][k][1]
        for cat in ("long_dress", "short_dress", "wide_gown", "fitted_dress")
        for k in range(4)
    ]

    # Force winning FP8 W8A8 + compile config regardless of .env
    server.SDXL_QUANTIZATION = "fp8_w8a8"
    server.SDXL_COMPILE = True
    server.SDXL_MAX_BATCH_SIZE = 4
    server.SDXL_BATCH_WAIT_MS = 25

    all_results: dict[str, dict] = {"default_queue_16": {}, "deep_queue_128": {}, "shared_gpu_contention": {}}

    async with server.lifespan(server.app):
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=600.0) as client:
            while True:
                r = await client.get("/health")
                if r.status_code == 200:
                    log(f"HEALTH: {r.json()}")
                    break
                if r.status_code == 500:
                    raise RuntimeError(f"Load failed: {r.json()}")
                await asyncio.sleep(0.5)

            # Generate clean reference image for prompt[0], seed=42
            r_ref = await client.post(
                "/v2beta/stable-image/generate/core",
                headers=headers,
                files={
                    "prompt": (None, prompts[0]),
                    "negative_prompt": (None, NEG),
                    "aspect_ratio": (None, "2:3"),
                    "output_format": (None, "jpeg"),
                    "seed": (None, "42"),
                },
            )
            assert r_ref.status_code == 200
            import io
            ref_img0 = Image.open(io.BytesIO(r_ref.content)).convert("RGB")
            log("Reference image (prompt[0], seed=42) generated.")

            # Part 1: Default production queue cap (SDXL_MAX_QUEUE_DEPTH = 16)
            log("\n=== EXPERIMENT F (Part 1): Production Guard (SDXL_MAX_QUEUE_DEPTH=16) ===")
            server.SDXL_MAX_QUEUE_DEPTH = 16
            for test_id, n in [("F1", 4), ("F2", 8), ("F3", 16), ("F4_cap16", 32), ("F5_cap16", 50), ("F6_cap16", 100)]:
                res = await _run_concurrency_level(client, headers, n, prompts, ref_img0)
                all_results["default_queue_16"][test_id] = res
                log(
                    f"  {test_id:8s} (N={n:3d}, cap=16): ok={res['succeeded']:3d} fail={res['failed']:2d} {res['fail_codes']} "
                    f"| wall={res['wall_s']:5.2f}s | {res['img_per_s']:.3f} img/s "
                    f"| p50={res['p50_s']:5.2f}s p95={res['p95_s']:5.2f}s p99={res['p99_s']:5.2f}s "
                    f"| avgQ={res['avg_queue_s']:5.2f}s | VRAM={res['peak_vram_gb']:.2f}GB "
                    f"| GPU={res['gpu_util_avg']:.1f}% | PSNR={res['consistency_psnr_db']}dB"
                )

            # Part 2: Deep queue (SDXL_MAX_QUEUE_DEPTH = 128) for full saturation on 32, 50, 100
            log("\n=== EXPERIMENT F (Part 2): Deep-Queue Saturation (SDXL_MAX_QUEUE_DEPTH=128) ===")
            server.SDXL_MAX_QUEUE_DEPTH = 128
            for test_id, n in [("F4_full", 32), ("F5_full", 50), ("F6_full", 100)]:
                res = await _run_concurrency_level(client, headers, n, prompts, ref_img0)
                all_results["deep_queue_128"][test_id] = res
                log(
                    f"  {test_id:8s} (N={n:3d}, cap=128): ok={res['succeeded']:3d} fail={res['failed']:2d} "
                    f"| batches={res['batches']:2d} | wall={res['wall_s']:6.2f}s | {res['img_per_s']:.3f} img/s "
                    f"| p50={res['p50_s']:6.2f}s p95={res['p95_s']:6.2f}s p99={res['p99_s']:6.2f}s "
                    f"| avgQ={res['avg_queue_s']:5.2f}s | VRAM={res['peak_vram_gb']:.2f}GB "
                    f"| GPU={res['gpu_util_avg']:.1f}% | DRAM={res['dram_bw_avg_gbs']:.0f}GB/s "
                    f"| PSNR={res['consistency_psnr_db']}dB"
                )

            # Part 3: Shared-GPU Contention Test (simulate co-located 16 GB FluxRT/VTON workload on same GPU!)
            log("\n=== EXPERIMENT F (Part 3): Shared-GPU Contention (Co-located 16 GB + Compute Workload on Same GPU) ===")
            server.SDXL_MAX_QUEUE_DEPTH = 16
            stop_bg = threading.Event()
            # Reserve 16 GB VRAM to simulate co-located FluxRT/VTON weights + run continuous BF16 matmuls on a separate CUDA stream
            bg_weights = torch.empty((16 * 1024 * 1024 * 1024) // 2, dtype=torch.bfloat16, device="cuda")
            bg_a = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda")
            bg_b = torch.randn((4096, 4096), dtype=torch.bfloat16, device="cuda")
            bg_stream = torch.cuda.Stream()

            def _co_model_worker() -> None:
                with torch.cuda.stream(bg_stream):
                    while not stop_bg.is_set():
                        _ = torch.matmul(bg_a, bg_b)
                        bg_stream.synchronize()
                        time.sleep(0.004)  # ~50-60% co-located GPU compute load (simulating Live VTON / FluxRT)

            bg_thread = threading.Thread(target=_co_model_worker, daemon=True)
            bg_thread.start()
            await asyncio.sleep(0.2)
            try:
                res_shared = await _run_concurrency_level(client, headers, 8, prompts, ref_img0)
                all_results["shared_gpu_contention"]["F2_shared_gpu_8"] = res_shared
                log(
                    f"  SHARED_GPU (N=8 + 16GB co-model): ok={res_shared['succeeded']} fail={res_shared['failed']} "
                    f"| wall={res_shared['wall_s']:.2f}s | {res_shared['img_per_s']:.3f} img/s "
                    f"| p50={res_shared['p50_s']:.2f}s p95={res_shared['p95_s']:.2f}s p99={res_shared['p99_s']:.2f}s "
                    f"| total_VRAM={res_shared['peak_vram_gb']:.2f}GB | GPU={res_shared['gpu_util_avg']:.1f}% "
                    f"| PSNR={res_shared['consistency_psnr_db']}dB"
                )
            finally:
                stop_bg.set()
                bg_thread.join(timeout=5)
                del bg_weights, bg_a, bg_b
                torch.cuda.empty_cache()

    JSON_PATH.write_text(json.dumps(all_results, indent=2))
    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"Saved results to {JSON_PATH} and {LOG_PATH}")


if __name__ == "__main__":
    asyncio.run(run_all())
