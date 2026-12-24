"""Benchmark SDXL GPU batching throughput, VRAM, solo-vs-batched parity, and live HTTP micro-batching.

Tests:
  1. Direct GPU throughput & peak VRAM for batch sizes 1, 2, 4, 8 (832x1216, 25 steps, CFG 6.0).
  2. Output parity check: prompt A run solo (seed=42) vs inside a batch of 4 (same seed=42).
  3. Live HTTP concurrent burst on /v2beta/stable-image/generate/core (verifies dynamic coalescing).
  4. Live HTTP /batch endpoint with mixed valid + invalid items (verifies per-item error isolation).
  5. Live /metrics Prometheus scrape verification.

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 SDXL_API_TOKEN=bench-token \
      .venv/bin/python benchmarks/bench_batching.py
"""

import asyncio
import math
from pathlib import Path
import sys
import time

import httpx
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

LOG_PATH = ROOT / "benchmarks" / "logs" / "bench_batching.log"
OUT_DIR = ROOT / "benchmarks" / "outputs"

PROMPTS = [
    (
        "Deep royal indigo-blue long-sleeve open-knit floral crochet lace midi dress with boat neckline, "
        "intricate handmade openwork botanical crochet texture across the bodice and sleeves, "
        "editorial golden-hour coastal fashion photography on blonde model, ultra detailed yarn stitchwork, sharp focus"
    ),
    (
        "Tailored double-breasted camel wool trench coat with wide lapels and horn buttons, "
        "layered over cream cashmere turtleneck and pleated trousers, Parisian autumn street editorial photography, "
        "natural overcast daylight, crisp wool twill weave, sharp focus"
    ),
    (
        "Emerald green bias-cut silk charmeuse slip gown with delicate spaghetti straps and draped cowl neckline, "
        "minimalist studio fashion editorial lighting, glossy liquid silk drape highlights, full-length portrait, sharp focus"
    ),
    (
        "Structured ivory bouclé tweed cropped jacket with braided trim and matching high-waisted A-line mini skirt, "
        "sunlit Mediterranean limestone courtyard fashion lookbook, natural daylight, fine woven textile detail, sharp focus"
    ),
    (
        "Oversized slate-grey merino cable-knit fisherman sweater paired with dark raw selvedge denim jeans, "
        "coastal cliffside editorial portrait, crisp wind-blown hair, natural diffused daylight, intricate knit loops, sharp focus"
    ),
    (
        "Terracotta linen wrap jumpsuit with wide cropped legs and knotted waist belt, "
        "warm sunlit courtyard terracotta wall background, resort editorial lookbook photography, visible slub linen weave, sharp focus"
    ),
    (
        "Burgundy velvet tailored evening tuxedo blazer with satin peak lapels over black silk camisole, "
        "dramatic moody studio fashion photography, plush velvet sheen, sharp focus"
    ),
    (
        "Crisp sky-blue cotton poplin oversized shirt dress with belted waist and rolled cuffs, "
        "minimalist bright architectural studio lookbook photography, clean shadows, fine cotton texture, sharp focus"
    ),
]
NEG = "blurry, low quality, deformed, distorted anatomy, extra limbs, bad hands, watermark, text"
W, H = server.ASPECT_RATIOS["2:3"]
STEPS, CFG = 25, 6.0


def _image_parity(a_img: Image.Image, b_img: Image.Image) -> tuple[float, float]:
    a = np.asarray(a_img.convert("RGB"), dtype=np.float32)
    b = np.asarray(b_img.convert("RGB"), dtype=np.float32)
    mae = float(np.abs(a - b).mean())
    mse = float(np.mean((a - b) ** 2))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    return mae, psnr


def _make_dummy_job(prompt: str, seed: int) -> server._BatchJob:
    loop = asyncio.get_running_loop()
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
        future=loop.create_future(),
    )


async def run_benchmark() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    headers = {"Authorization": f"Bearer {server.SDXL_API_TOKEN}"}

    async with server.lifespan(server.app):
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Wait for model load
            while True:
                r = await client.get("/health")
                if r.status_code == 200:
                    log(f"HEALTH: {r.json()}")
                    break
                if r.status_code == 500:
                    raise RuntimeError(f"Model failed to load: {r.json()}")
                await asyncio.sleep(0.5)

            # Warmup 1 solo image
            _ = await asyncio.to_thread(
                server._infer_sync, PROMPTS[0], NEG, W, H, STEPS, CFG, 1, 42
            )
            torch.cuda.synchronize()

            # 1. Direct GPU batch size scaling (1, 2, 4, 8) + Parity check (B16)
            log("\n=== 1. Direct GPU Batch Scaling & Parity (832x1216, 25 steps, CFG 6.0) ===")
            solo_img: Image.Image | None = None
            for bs in (1, 2, 4, 8):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                jobs = [_make_dummy_job(PROMPTS[i], 42 + i * 100) for i in range(bs)]
                torch.cuda.synchronize()
                t0 = time.monotonic()
                grouped = await asyncio.to_thread(server._infer_batch_sync, jobs)
                torch.cuda.synchronize()
                dt = time.monotonic() - t0
                peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
                img0 = grouped[0][0]
                if bs == 1:
                    solo_img = img0
                    img0.save(OUT_DIR / "bench_batch_solo.jpg", quality=92, subsampling=0)
                    parity_str = "ref"
                else:
                    assert solo_img is not None
                    mae, psnr = _image_parity(solo_img, img0)
                    parity_str = f"mae={mae:.2f} psnr={psnr:.1f}dB"
                    if bs == 4:
                        img0.save(OUT_DIR / "bench_batch_bs4_item0.jpg", quality=92, subsampling=0)
                log(
                    f"BATCH_SIZE={bs}: wall_s={dt:.2f} s_per_img={dt / bs:.2f} "
                    f"img_per_s={bs / dt:.2f} peak_vram_gb={peak_gb:.2f} parity=({parity_str})"
                )

            # 2. Live HTTP concurrent burst on /v2beta/stable-image/generate/core (4 concurrent)
            log("\n=== 2. Live HTTP Concurrent Burst (4 parallel /v2beta requests) ===")
            t_burst0 = time.monotonic()

            async def _post_v2(i: int) -> tuple[int, float, int]:
                ts = time.monotonic()
                resp = await client.post(
                    "/v2beta/stable-image/generate/core",
                    headers=headers,
                    files={
                        "prompt": (None, PROMPTS[i]),
                        "negative_prompt": (None, NEG),
                        "aspect_ratio": (None, "2:3"),
                        "output_format": (None, "jpeg"),
                        "seed": (None, str(42 + i)),
                    },
                )
                return resp.status_code, time.monotonic() - ts, len(resp.content)

            burst_res = await asyncio.gather(*[_post_v2(i) for i in range(4)])
            burst_wall = time.monotonic() - t_burst0
            latencies = sorted(r[1] for r in burst_res)
            assert all(r[0] == 200 for r in burst_res), f"Burst failed: {burst_res}"
            log(
                f"HTTP_BURST_4: wall_s={burst_wall:.2f} s_per_img={burst_wall / 4:.2f} "
                f"p50_s={latencies[1]:.2f} p99_s={latencies[-1]:.2f} sizes_kb={[r[2] // 1024 for r in burst_res]}"
            )

            # 3. Dedicated /batch endpoint with mixed valid + invalid item (B8 error isolation)
            log("\n=== 3. Dedicated POST /batch (3 valid + 1 invalid item) ===")
            t_b0 = time.monotonic()
            r_batch = await client.post(
                "/batch",
                headers=headers,
                json={
                    "items": [
                        {"prompt": PROMPTS[0], "negative_prompt": NEG, "aspect_ratio": "2:3", "seed": 42},
                        {"prompt": "   ", "aspect_ratio": "2:3"},  # invalid empty prompt
                        {"prompt": PROMPTS[1], "negative_prompt": NEG, "aspect_ratio": "2:3", "seed": 43},
                        {"prompt": PROMPTS[2], "negative_prompt": NEG, "aspect_ratio": "2:3", "seed": 44},
                    ]
                },
            )
            assert r_batch.status_code == 200, f"/batch failed: {r_batch.status_code} {r_batch.text}"
            bjson = r_batch.json()
            assert bjson["succeeded"] == 3 and bjson["failed"] == 1
            assert bjson["results"][1]["status"] == "error"
            log(
                f"HTTP_BATCH: wall_s={time.monotonic() - t_b0:.2f} "
                f"succeeded={bjson['succeeded']} failed={bjson['failed']} "
                f"invalid_item_error={bjson['results'][1]['error']!r}"
            )

            # 4. Verify Prometheus /metrics
            r_m = await client.get("/metrics")
            assert r_m.status_code == 200
            m_text = r_m.text
            for needle in (
                "sdxl_batches_total",
                "sdxl_batch_images_total",
                "sdxl_queue_duration_seconds_count",
                "sdxl_infer_duration_seconds_count",
                "sdxl_encode_duration_seconds_count",
            ):
                assert needle in m_text, f"Missing metric {needle}"
            log("\n=== 4. Prometheus /metrics excerpt ===")
            for line in m_text.splitlines():
                if not line.startswith("#") and (
                    "batches_total" in line
                    or "batch_images_total" in line
                    or "requests_total" in line
                    or "_sum" in line
                    or "_count" in line
                ):
                    log("  " + line)

    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nSaved log to {LOG_PATH}")


if __name__ == "__main__":
    asyncio.run(run_benchmark())
