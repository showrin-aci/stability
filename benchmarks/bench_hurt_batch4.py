"""Stress benchmark: 8 challenging dress-focused prompts in BS=4 to reveal what hurts.

Tests real failure/degradation modes when standardizing on 1 fixed aspect ratio (2:3, 832x1216)
and batch_size=4:
  1. Solo BS=1 baseline (8 dress images, ground truth + latency).
  2. Forced BS=4 (2 batches of 4) mixing 1-chunk, 2-chunk, and 3-chunk prompts padded to max chunks:
     measures speed, VRAM, AND whether padding a short dress prompt to 3 chunks alters the dress!
  3. Live HTTP 8-request concurrent burst via server.py (SDXL_MAX_BATCH_SIZE=4):
     measures chunk-bucketing batch fragmentation (3 batches vs 2), queue latency, p50/p99,
     and first-user latency penalty.
  4. Visual contact sheet comparing Solo vs Padded BS=4 dresses + backend center-crop damage
     (2:3 -> 1:1 and 2:3 -> 16:9 on full-length dresses).

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=2 SDXL_API_TOKEN=bench-token \
      .venv/bin/python benchmarks/bench_hurt_batch4.py
"""

import asyncio
import math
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

LOG_PATH = ROOT / "benchmarks" / "logs" / "bench_hurt_batch4.log"
OUT_DIR = ROOT / "benchmarks" / "outputs" / "hurt_batch4"

# All 8 prompts focus strictly on the DRESS (invisible ghost mannequin / studio garment photography).
DRESS_SPECS = [
    (
        "d1_short_emerald_midi",
        # 1 chunk (short) — will be padded to 3 chunks inside Batch 1
        "Emerald green structured pleated satin midi dress with square neckline and fitted waist, "
        "invisible ghost mannequin studio product photography, clean white background, crisp silk folds, sharp focus",
    ),
    (
        "d2_med_crochet_cutout",
        # 2 chunks (complex texture + spatial cut-outs)
        "Deep royal indigo-blue long-sleeve open-knit floral crochet lace midi dress with boat neckline, "
        "intricate handmade openwork botanical crochet texture across the bodice and sleeves, "
        "flattering symmetrical side waist cut-outs with clean scalloped edges, flowing crochet-knit A-line skirt, "
        "invisible ghost mannequin garment product photography on light neutral studio backdrop, "
        "soft diffused studio lighting, ultra detailed cotton yarn stitchwork, sharp focus",
    ),
    (
        "d3_long3_couture_gown",
        # 3 chunks (>155 tokens) — extreme multi-detail couture dress
        "Haute couture champagne-ivory silk organza tiered evening gown displayed on invisible ghost mannequin, "
        "structured sweetheart corseted bodice overlaid with dense hand-beaded antique gold botanical embroidery, "
        "micro-seed pearls, delicate metallic threadwork vines wrapping asymmetrically from the left shoulder down to the natural waist, "
        "sheer voluminous bishop sleeves gathered into narrow fitted cuffs fastened with twelve tiny silk-covered pearl buttons, "
        "architectural pleated satin cummerbund waist sash tied into an oversized sculptural bow at the side, "
        "dramatic five-tier cascading ruffled organza A-line skirt with horsehair-braid stiffened scalloped hem trim and delicate Chantilly lace edging, "
        "centered full-length front garment photography on seamless warm light-grey studio backdrop, "
        "even high-CRI museum lighting revealing translucent organza layers, bead sparkle, and fine seam tailoring, 8k product catalog sharpness",
    ),
    (
        "d4_med_houndstooth_tweed",
        # 2 chunks (high-frequency repeating micro-pattern + hardware)
        "Tailored black-and-ivory micro-houndstooth bouclé tweed sheath midi dress with structured cap sleeves, "
        "crisp notched collar, fine vertical pin-tuck pleats down the front bodice, contrasting black velvet waist piping, "
        "double-breasted row of embossed antique brass dome buttons, neatly tailored front patch pockets with frayed tweed trim, "
        "invisible ghost mannequin garment photography on clean studio background, crisp fabric weave detail, sharp focus",
    ),
    (
        "d5_short_smocked_linen",
        # 1 chunk (short) — will be padded to 3 chunks inside Batch 2
        "Dusty rose hand-smocked organic linen midi sundress with puffed short sleeves and broderie anglaise eyelet hem, "
        "invisible ghost mannequin studio product photography, clean neutral background, visible slub linen weave, sharp focus",
    ),
    (
        "d6_med_asymmetric_satin",
        # 2 chunks (asymmetric geometry + specular liquid drape)
        "Sculptural pearl-ivory heavy duchesse silk satin asymmetric one-shoulder column evening dress, "
        "architectural diagonal origami-pleated bodice folding across the chest, sleek contoured waist seam, "
        "elongated floor-length column skirt with a dramatic high diagonal left-side slit revealing lined interior hem, "
        "invisible ghost mannequin studio product photography on soft warm grey seamless background, "
        "controlled studio rim lighting highlighting smooth satin sheen and sharp crease lines, sharp focus",
    ),
    (
        "d7_med_chantilly_overlay",
        # 2 chunks (high-contrast sheer black overlay over crimson slip)
        "Sheer jet-black French Chantilly floral lace overlay midi dress layered over a vibrant crimson-red silk charmeuse slip dress, "
        "high mock lace neckline, sheer unlined lace bell sleeves with delicate eyelash scalloped cuffs, "
        "cinched black silk velvet waist ribbon with trailing ends, semi-sheer lace skirt extending past the crimson lining hem, "
        "invisible ghost mannequin studio product photography on clean light studio backdrop, "
        "sharp contrast between crisp black lace motifs and glossy red silk underneath, zero color bleed, sharp focus",
    ),
    (
        "d8_long3_wide_ballgown",
        # 3 chunks (>155 tokens) + VERY WIDE ballgown silhouette (stresses 2:3 vertical frame + cropping)
        "Extra-wide dramatic couture midnight-navy pleated silk tulle ballgown displayed full-length on invisible ghost mannequin, "
        "wide off-the-shoulder portrait neckline with sculpted folded duchesse satin collar wrapping broadly across the upper bodice, "
        "boned basque-waist V-shaped corset bodice adorned with intricate silver-blue metallic jacquard brocade floral motifs, "
        "enormous full-volume bell-shaped crinoline ballgown skirt flaring very wide outward to both sides with hundreds of accordion micro-pleats, "
        "layered sheer starry tulle overskirt cascading to a wide circular floor-sweeping hemline with delicate metallic piping, "
        "full-length wide-framed front studio garment catalog photograph on seamless pale grey studio backdrop showing the entire width of the skirt from edge to edge, "
        "bright even commercial fashion lighting, crisp tulle texture and sharp brocade weave, ultra detailed",
    ),
]

NEG = (
    "human model, face, head, hands, arms, legs, skin, mannequin head, blurry, low quality, "
    "cropped dress, cut off hem, deformed, watermark, text, logo, cluttered background"
)
W, H = server.ASPECT_RATIOS["2:3"]  # 832x1216
STEPS, CFG = 25, 6.0


def _parity(a_img: Image.Image, b_img: Image.Image) -> tuple[float, float]:
    a = np.asarray(a_img.convert("RGB"), dtype=np.float32)
    b = np.asarray(b_img.convert("RGB"), dtype=np.float32)
    mae = float(np.abs(a - b).mean())
    mse = float(np.mean((a - b) ** 2))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)
    return mae, psnr


def _make_job(prompt: str, seed: int) -> server._BatchJob:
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


def _center_crop_aspect(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Simulate backend uniform-scale + center-crop from 2:3 to another aspect ratio."""
    iw, ih = img.size
    target_ratio = target_w / target_h
    cur_ratio = iw / ih
    if target_ratio > cur_ratio:
        new_h = int(round(iw / target_ratio))
        top = (ih - new_h) // 2
        cropped = img.crop((0, top, iw, top + new_h))
    else:
        new_w = int(round(ih * target_ratio))
        left = (iw - new_w) // 2
        cropped = img.crop((left, 0, left + new_w, ih))
    return cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _build_contact_sheet(
    solo_imgs: list[Image.Image],
    batch_imgs: list[Image.Image],
    chunks: list[int],
    parities: list[tuple[float, float]],
) -> Path:
    """Build a visual comparison sheet of (1) Solo vs Padded BS=4 dresses, and (2) crop damage."""
    # Row 1 & 2: compare 4 key dresses (d1 short padded 1->3, d2 crochet, d3 3-chunk couture, d8 wide ballgown)
    pick = [0, 1, 2, 7]
    tw, th = 276, 404
    pad = 14
    header_h = 34
    cols = 4
    rows = 3  # Row 0: Solo, Row 1: Forced BS=4 (padded), Row 2: Crop damage demo

    sheet_w = cols * tw + (cols + 1) * pad
    sheet_h = rows * (th + header_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (sheet_w, sheet_h), (245, 246, 248))
    draw = ImageDraw.Draw(sheet)

    for c, idx in enumerate(pick):
        x = pad + c * (tw + pad)
        name = DRESS_SPECS[idx][0]
        ch = chunks[idx]
        mae, psnr = parities[idx]

        # Row 0: Solo
        y0 = pad
        draw.text((x, y0 + 8), f"SOLO: {name} ({ch}ch)", fill=(20, 20, 25))
        sheet.paste(solo_imgs[idx].resize((tw, th), Image.Resampling.LANCZOS), (x, y0 + header_h))

        # Row 1: Forced BS=4 (padded to 3ch)
        y1 = pad + (th + header_h + pad)
        draw.text((x, y1 + 8), f"BS=4 (pad->3ch) MAE={mae:.1f} {psnr:.1f}dB", fill=(180, 30, 30) if mae > 12 else (20, 100, 50))
        sheet.paste(batch_imgs[idx].resize((tw, th), Image.Resampling.LANCZOS), (x, y1 + header_h))

    # Row 2: Aspect-ratio crop damage on full-length dresses (d3 couture & d8 wide ballgown)
    y2 = pad + 2 * (th + header_h + pad)
    crop_demos = [
        ("d3 2:3 -> 1:1 crop (-32% H)", _center_crop_aspect(solo_imgs[2], 276, 276)),
        ("d3 2:3 -> 16:9 crop (-62% H!)", _center_crop_aspect(solo_imgs[2], 276, 155)),
        ("d8 Ballgown -> 1:1 (-32% H)", _center_crop_aspect(solo_imgs[7], 276, 276)),
        ("d8 Ballgown -> 16:9 (-62% H!)", _center_crop_aspect(solo_imgs[7], 276, 155)),
    ]
    for c, (label, cimg) in enumerate(crop_demos):
        x = pad + c * (tw + pad)
        draw.text((x, y2 + 8), label, fill=(180, 30, 30))
        # Paste centered vertically inside the cell
        cy = y2 + header_h + (th - cimg.height) // 2
        sheet.paste(cimg, (x, cy))

    out_path = OUT_DIR / "bench_hurt_compare.jpg"
    sheet.save(out_path, format="JPEG", quality=92, subsampling=0)
    return out_path


async def run_benchmark() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    headers = {"Authorization": f"Bearer {server.SDXL_API_TOKEN}"}

    async with server.lifespan(server.app):
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            while True:
                r = await client.get("/health")
                if r.status_code == 200:
                    log(f"HEALTH: {r.json()}")
                    break
                if r.status_code == 500:
                    raise RuntimeError(f"Load failed: {r.json()}")
                await asyncio.sleep(0.5)

            # Inspect exact token & chunk counts for each dress prompt
            log("\n=== Prompt Token & Chunk Profile (Focus: Dress Only) ===")
            chunks: list[int] = []
            for i, (name, prompt) in enumerate(DRESS_SPECS):
                t1 = len(server.state.pipe.tokenizer(prompt, add_special_tokens=False, verbose=False)["input_ids"])
                t2 = len(server.state.pipe.tokenizer_2(prompt, add_special_tokens=False, verbose=False)["input_ids"])
                ch = server._count_prompt_chunks(prompt, NEG)
                chunks.append(ch)
                log(f"  [{i}] {name:26s} | tok1={t1:3d} tok2={t2:3d} | chunks={ch} (seq={ch*77})")

            # Warmup 1 pass
            _ = await asyncio.to_thread(
                server._infer_sync, DRESS_SPECS[0][1], NEG, W, H, STEPS, CFG, 1, 42
            )
            torch.cuda.synchronize()

            # 1. Solo Baseline (BS=1 x 8 dresses)
            log("\n=== Scenario A: Solo BS=1 x 8 Dresses (Ground Truth) ===")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            solo_imgs: list[Image.Image] = []
            solo_times: list[float] = []
            t_solo_all0 = time.monotonic()
            for i, (name, prompt) in enumerate(DRESS_SPECS):
                torch.cuda.synchronize()
                t0 = time.monotonic()
                img = (await asyncio.to_thread(server._infer_sync, prompt, NEG, W, H, STEPS, CFG, 1, 42 + i))[0]
                torch.cuda.synchronize()
                dt = time.monotonic() - t0
                solo_imgs.append(img)
                solo_times.append(dt)
                img.save(OUT_DIR / f"solo_{name}.jpg", quality=92, subsampling=0)
                log(f"  SOLO [{i}] {name:26s} ({chunks[i]}ch): {dt:.2f}s")
            solo_wall = time.monotonic() - t_solo_all0
            solo_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            log(
                f"SOLO_8 TOTAL: wall_s={solo_wall:.2f} avg_s_per_img={solo_wall/8:.2f} "
                f"img_per_s={8/solo_wall:.2f} peak_vram_gb={solo_peak_gb:.2f}"
            )

            # 2. Forced BS=4 (2 batches of 4, mixed 1/2/3 chunks padded to 3 chunks!)
            log("\n=== Scenario B: Forced BS=4 (2 Batches of 4, Mixed 1/2/3-Chunk Prompts Padded -> 3ch) ===")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            batch_imgs: list[Image.Image] = []
            t_b_all0 = time.monotonic()
            for b_idx, sl in enumerate((slice(0, 4), slice(4, 8))):
                jobs = [_make_job(DRESS_SPECS[i][1], 42 + i) for i in range(*sl.indices(8))]
                max_ch = max(j.num_chunks for j in jobs)
                torch.cuda.synchronize()
                t0 = time.monotonic()
                grouped = await asyncio.to_thread(server._infer_batch_sync, jobs)
                torch.cuda.synchronize()
                dt = time.monotonic() - t0
                log(
                    f"  BATCH {b_idx+1} (indices {list(range(*sl.indices(8)))}, max_chunks={max_ch}): "
                    f"wall_s={dt:.2f} ({dt/4:.2f} s/img)"
                )
                for offset, imgs in enumerate(grouped):
                    idx = sl.start + offset
                    batch_imgs.append(imgs[0])
                    imgs[0].save(OUT_DIR / f"bs4_{DRESS_SPECS[idx][0]}.jpg", quality=92, subsampling=0)
            b_wall = time.monotonic() - t_b_all0
            b_peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            log(
                f"FORCED_BS4_8 TOTAL: wall_s={b_wall:.2f} avg_s_per_img={b_wall/8:.2f} "
                f"img_per_s={8/b_wall:.2f} peak_vram_gb={b_peak_gb:.2f} "
                f"speedup_vs_solo={solo_wall/b_wall:.2f}x"
            )

            log("\n=== Parity Drift: Solo (native chunks) vs Forced BS=4 (padded to 3 chunks) ===")
            parities: list[tuple[float, float]] = []
            for i, (name, _) in enumerate(DRESS_SPECS):
                mae, psnr = _parity(solo_imgs[i], batch_imgs[i])
                parities.append((mae, psnr))
                pad_note = f"PADDED {chunks[i]}ch->3ch" if chunks[i] < 3 else "native 3ch"
                log(f"  [{i}] {name:26s} | {pad_note:15s} | MAE={mae:5.2f} | PSNR={psnr:5.1f} dB")

            # 3. Live HTTP 8-Request Concurrent Burst through server.py (chunk-bucketed!)
            log("\n=== Scenario C: Live HTTP 8-Request Concurrent Burst (server.py chunk-bucketed, BS<=4) ===")
            t_http0 = time.monotonic()

            async def _send_v2(i: int) -> tuple[int, int, float, int]:
                ts = time.monotonic()
                resp = await client.post(
                    "/v2beta/stable-image/generate/core",
                    headers=headers,
                    files={
                        "prompt": (None, DRESS_SPECS[i][1]),
                        "negative_prompt": (None, NEG),
                        "aspect_ratio": (None, "2:3"),
                        "output_format": (None, "jpeg"),
                        "seed": (None, str(42 + i)),
                    },
                )
                return i, resp.status_code, time.monotonic() - ts, len(resp.content)

            http_res = await asyncio.gather(*[_send_v2(i) for i in range(8)])
            http_wall = time.monotonic() - t_http0
            assert all(r[1] == 200 for r in http_res), f"HTTP failed: {http_res}"
            lats = sorted(r[2] for r in http_res)
            for idx, code, lat, nbytes in sorted(http_res, key=lambda x: x[2]):
                log(f"  HTTP [{idx}] {DRESS_SPECS[idx][0]:26s} ({chunks[idx]}ch): latency={lat:.2f}s size={nbytes//1024}KB")
            log(
                f"HTTP_BURST_8 TOTAL: wall_s={http_wall:.2f} avg_s_per_img={http_wall/8:.2f} "
                f"min_lat={lats[0]:.2f}s p50_lat={lats[3]:.2f}s p99_lat={lats[-1]:.2f}s"
            )

            # Inspect /metrics to show exact batch count executed during Scenario C
            r_m = await client.get("/metrics")
            for line in r_m.text.splitlines():
                if line.startswith(("sdxl_batches_total ", "sdxl_batch_images_total ", "sdxl_queue_duration_seconds_sum ", "sdxl_infer_duration_seconds_sum ")):
                    log("  METRIC: " + line)

            # 4. Build visual contact sheet
            sheet_path = _build_contact_sheet(solo_imgs, batch_imgs, chunks, parities)
            log(f"\nSaved comparison contact sheet to {sheet_path}")

    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"Saved log to {LOG_PATH}")


if __name__ == "__main__":
    asyncio.run(run_benchmark())
