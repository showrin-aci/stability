"""Experiments A & B: 6-Resolution Performance + 40-Prompt Multi-Seed Dress Quality Evaluation.

Fixed winning configuration:
  - SG161222/RealVisXL_V5.0 + madebyollin/sdxl-vae-fp16-fix
  - FP8 W8A8 PerRow (UNet) + FP8 WO (CLIP/VAE)
  - compile_repeated_blocks(dynamic=True) + VAE tiling & slicing
  - Similar Chunk Bucketing + BS=4, 25 steps, CFG 6.0

Experiment A: All 6 candidate resolutions (AR1..AR6) x 16 dress prompts (4 BS=4 chunk-bucketed batches),
  measuring wall time, images/sec, p50/p95 latency, Peak VRAM, GPU SM util, DRAM BW, power,
  plus pixel count & 32/64-multiple compatibility.

Experiment B: 40 prompts across 4 dress categories (10 Long, 10 Short, 10 Wide gown, 10 Fitted/Pattern-heavy)
  plus multi-seed consistency checks and BF16 native reference PSNR/MAE + visual contact sheets.

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=2 .venv/bin/python benchmarks/exp_ab_aspect_ratios.py
"""

import gc
import json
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

LOG_PATH = ROOT / "benchmarks" / "logs" / "exp_ab_aspect_ratios.log"
JSON_PATH = ROOT / "benchmarks" / "logs" / "exp_ab_results.json"
OUT_DIR = ROOT / "benchmarks" / "outputs" / "ar_study"

PEAK_GDDR7_GBS = 1597.0
GPU_INDEX = int(os.getenv("CUDA_VISIBLE_DEVICES", "2").split(",")[0])
STEPS, CFG = 25, 6.0

RESOLUTIONS = [
    ("AR1", "2:3", 832, 1216, "Current baseline"),
    ("AR2", "2:3", 768, 1152, "Lower resolution"),
    ("AR3", "2:3", 896, 1344, "Higher resolution"),
    ("AR4", "1:1", 1024, 1024, "Square catalogue"),
    ("AR5", "4:5", 896, 1120, "Portrait catalogue"),
    ("AR6", "16:9", 1024, 576, "Landscape banner"),
]

# 40 Dress Prompts: 10 per category (Long, Short, Wide gown, Fitted/Pattern-heavy)
# Includes varied prompt lengths (1ch, 2ch) for realistic chunk bucketing.
CATEGORY_PROMPTS: dict[str, list[tuple[str, str]]] = {
    "long_dress": [
        ("long_01_emerald_pleated", "Emerald green structured pleated satin midi-to-maxi dress with square neckline, puffed three-quarter sleeves, defined cinched waist, full-length flowing pleated skirt, clean studio e-commerce fashion lookbook on light neutral grey backdrop, sharp silk texture"),
        ("long_02_indigo_crochet", "Deep royal indigo-blue long-sleeve open-knit floral crochet lace maxi dress with boat neckline, intricate handmade openwork botanical crochet texture across bodice and sleeves, flowing scalloped crochet hem, studio fashion photography on light neutral backdrop, ultra detailed cotton stitchwork"),
        ("long_03_terracotta_linen", "Terracotta rust organic linen full-length wrap maxi dress with V-neckline, cuffed long sleeves, wide tied waist sash, softly gathered tiered ankle-length skirt, bright minimalist e-commerce studio photography, visible slub linen weave, sharp focus"),
        ("long_04_ivory_silk_bias", "Pearl ivory bias-cut silk charmeuse floor-length evening dress with cowl neckline, delicate spaghetti straps, subtle fluid drape skimming the waist and hips to a clean floor hemline, studio catalogue photography on neutral background, liquid silk sheen"),
        ("long_05_burgundy_velvet", "Deep burgundy crushed velvet long-sleeve maxi dress with mock collar, tailored fitted bodice, softly flared A-line floor-length skirt, clean commercial fashion studio lighting showing plush velvet nap and rich folds, sharp focus"),
        ("long_06_sage_chiffon", "Sage green pleated silk chiffon full-length gown with flutter cape sleeves, empire waist band with delicate tonal stitching, airy cascading floor-sweeping accordion pleats, clean studio fashion catalogue photography on pale grey seamless background"),
        ("long_07_navy_shirtdress", "Tailored midnight navy cotton poplin belted maxi shirt dress with crisp pointed collar, full-length concealed button placket, rolled cuffs, wide A-line skirt with side pockets, bright e-commerce studio lookbook, crisp cotton weave"),
        ("long_08_black_chantilly", "Sheer jet-black French Chantilly floral lace overlay maxi dress over crimson silk lining, high mock lace neckline, sheer bell sleeves with eyelash scalloped cuffs, black velvet waist ribbon, clean studio e-commerce photography, sharp contrast"),
        ("long_09_cobalt_crepe", "Vibrant cobalt blue heavy crepe column maxi dress with architectural boat neckline, structured long tailored sleeves, vertical princess seams, clean straight floor-length hemline, minimalist studio fashion photography, sharp focus"),
        ("long_10_floral_jacquard", "Champagne and botanical olive brocade jacquard full-length A-line dress with scoop neckline, elbow sleeves, structured box-pleated maxi skirt showing woven botanical motif, bright studio catalogue lighting, crisp jacquard thread detail"),
    ],
    "short_dress": [
        ("short_01_tweed_buttons", "Black-and-ivory micro-houndstooth bouclé tweed button-front mini waisted dress with notched collar, structured cap sleeves, black velvet waist belt, double-breasted antique brass buttons, front patch pockets with frayed tweed trim, clean studio e-commerce photography"),
        ("short_02_ivory_boucle", "Ivory textured bouclé tweed A-line mini shift dress with round jewel neckline, braided navy-and-gold trim along cuffs and four front patch pockets, embossed gold crest buttons, studio fashion catalogue photography on light grey background, sharp weave"),
        ("short_03_rose_smocked", "Dusty rose hand-smocked organic linen mini sundress with puffed short sleeves, square neckline, ruffled broderie anglaise eyelet hem above the knee, bright studio e-commerce lookbook, visible slub linen weave and smocking stitches"),
        ("short_04_camel_utility", "Warm camel cotton twill belted mini safari dress with sharp shirt collar, tortoiseshell button front, twin chest flap pockets, wide buckled waist belt, tailored above-knee skirt, clean commercial studio lighting, crisp topstitching"),
        ("short_05_black_velvet_bow", "Jet-black silk velvet fitted mini cocktail dress with sweetheart neckline, delicate off-shoulder straps, structured satin bow accent at natural waist, crisp mini A-line hem, studio e-commerce photography on pale backdrop, plush velvet sheen"),
        ("short_06_gingham_poplin", "Navy-and-white crisp micro-gingham cotton poplin fit-and-flare mini dress with Peter Pan collar, pearl front buttons, fitted bodice, pleated skater skirt above the knee, bright studio catalogue photography, razor-sharp check pattern alignment"),
        ("short_07_red_crepe_shift", "Scarlet red tailored wool-crepe sleeveless mini shift dress with sculpted crew neckline, precise vertical dart seams, subtle gold back-zip detail, crisp above-knee hemline, minimalist e-commerce studio photography, sharp focus"),
        ("short_08_denim_stitch", "Dark indigo raw selvedge denim structured mini dress with contrast tobacco topstitching, square neckline, copper shank buttons down front placket, fitted waist, clean studio garment catalogue photography, authentic twill weave"),
        ("short_09_blush_lace_mini", "Blush pink guipure floral lace mini dress with scalloped crew neckline, sheer three-quarter lace sleeves, tonal grosgrain ribbon waistband, scalloped lace hem above knee, bright studio fashion photography, ultra detailed lace openwork"),
        ("short_10_plaid_pleated", "Heritage tartan plaid wool mini dress with crisp white contrast collar, fitted waist with narrow leather belt, sharp knife-pleated mini skirt, clean studio e-commerce lookbook photography, consistent aligned plaid stripes"),
    ],
    "wide_gown": [
        ("wide_01_gold_glitter_ball", "Champagne gold glitter tulle strapless couture ball gown with structured sweetheart boned corset bodice, dense gold sequin and metallic embroidery cascading from waist, enormous full-volume wide flared layered tulle skirt sweeping the floor, bright studio fashion photography showing full wide skirt"),
        ("wide_02_navy_pleated_tulle", "Midnight navy pleated silk tulle dramatic ball gown with wide off-the-shoulder folded duchesse satin portrait collar, boned basque-waist jacquard bodice, huge bell-shaped accordion-pleated crinoline skirt flaring wide to both sides, full-length studio catalogue photography"),
        ("wide_03_champagne_tiered", "Haute couture champagne-ivory silk organza five-tier ruffled ball gown with sweetheart beaded corset bodice, antique gold botanical embroidery, sheer puff sleeves, wide cascading horsehair-braid stiffened ruffled skirt, full-length studio photography on warm grey backdrop"),
        ("wide_04_crimson_taffeta", "Deep crimson silk taffeta architectural couture ball gown with sculptural strapless folded neckline, fitted bodice, dramatic wide box-pleated cathedral skirt with crisp luminous taffeta folds spreading wide across the floor, full-length studio fashion lookbook"),
        ("wide_05_emerald_organza", "Jewel emerald green layered silk organza wide ball gown with V-neck draped bodice, belted satin waist, voluminous wide circular skirt with structured layered ruffles and subtle sheen, full-length studio fashion photography"),
        ("wide_06_silver_brocade", "Silver-ice metallic floral brocade full-skirted couture ball gown with square neckline, structured cap sleeves, wide pleated bell skirt holding dramatic architectural volume, bright studio e-commerce photography showing complete wide hemline"),
        ("wide_07_blush_tulle_tiers", "Soft blush-pink multi-layered ruffled tulle couture ball gown with delicate lace applique corset bodice, satin waist ribbon, extra-wide frothy cloud-like full skirt sweeping the studio floor, full-length catalogue photography"),
        ("wide_08_black_duchesse", "Jet-black heavy duchesse satin dramatic wide-skirted evening ball gown with sculpted portrait neckline, fitted boned waist, wide sweeping pleated skirt with deep side pockets and luminous satin folds, full-length studio fashion photography"),
        ("wide_09_lavender_floral", "Pastel lavender embroidered tulle wide A-line ball gown with sheer illusion neckline, 3D botanical silk floral appliques across bodice and cascading down an expansive wide full-volume skirt, bright studio catalogue photography"),
        ("wide_10_ivory_mikado", "Ivory silk mikado bridal-style architectural ball gown with clean boat neckline, pleated cummerbund waist, enormous wide sculpted box-pleated skirt with crisp structured folds from waist to floor, full-length studio photography"),
    ],
    "fitted_dress": [
        ("fit_01_cream_asymmetric", "Cream pearl-ivory heavy duchesse silk satin asymmetric one-shoulder draped fitted dress with diagonal origami-pleated bodice, contoured sculpted waist, sleek midi column skirt with diagonal thigh-high side slit, clean studio e-commerce photography, luminous satin drape"),
        ("fit_02_black_ribknit", "Jet-black fine-gauge merino rib-knit bodycon midi dress with sculpted square neckline, long fitted sleeves, vertical engineered ribbing highlighting clean tailored waist silhouette, minimalist studio catalogue photography, sharp knit ribs"),
        ("fit_03_ruby_ruched_jersey", "Deep ruby red matte silk-jersey fitted sheath dress with asymmetric draped neckline, fine side-seam ruching sculpting the waist and hips, clean below-knee hem, studio fashion lookbook photography on neutral grey backdrop"),
        ("fit_04_olive_corset_midi", "Deep olive-green structured cotton-sateen boned corset fitted pencil dress with sweetheart neckline, visible vertical boning seams, tapered waist, sleek midi pencil skirt with back vent, studio e-commerce photography"),
        ("fit_05_houndstooth_sheath", "Black-and-white tailored micro-houndstooth wool fitted sheath midi dress with sharp notched lapel V-neck, cap sleeves, black piping at waist, precise dart tailoring, studio catalogue photography showing crisp continuous houndstooth weave"),
        ("fit_06_espresso_leather", "Rich espresso-brown supple lambskin leather fitted midi dress with clean scoop neckline, sleeveless structured shoulders, geometric panel topstitching around waist, sleek pencil skirt, studio fashion lookbook, natural leather grain"),
        ("fit_07_stripe_knit_column", "Navy-and-ecru fine Breton-stripe merino knit fitted column dress with boat neckline, three-quarter sleeves, crisp horizontal stripe alignment across side seams and waist, studio e-commerce photography, sharp knit texture"),
        ("fit_08_champagne_sequin", "Champagne-silver micro-sequin fitted evening sheath dress with halter neckline, sculpted hourglass waist tailoring, sleek knee-to-calf silhouette, clean commercial studio lighting showing even sequin grid pattern"),
        ("fit_09_cobalt_scuba_wrap", "Cobalt blue structured crepe fitted tulip-wrap midi dress with crisp asymmetric folded collar, contoured waist pleating, sleek overlapping tulip hemline, bright studio e-commerce photography, clean seam finish"),
        ("fit_10_paisley_silk_sheath", "Burgundy-and-gold intricate woven silk jacquard paisley fitted sheath midi dress with tailored V-neckline, elbow sleeves, structured waist darts, studio catalogue photography showing sharp consistent paisley motif"),
    ],
}

NEG = (
    "blurry, low quality, cropped dress, cut off hem, deformed, extra limbs, bad hands, "
    "watermark, text, logo, distorted pattern, cluttered background"
)

# 16 prompts for Experiment A (4 from each category)
EXP_A_SPECS = [
    CATEGORY_PROMPTS[cat][i]
    for cat in ("long_dress", "short_dress", "wide_gown", "fitted_dress")
    for i in range(4)
]


class _NVMLSampler:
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
        active = [s for s in self.samples if s[0] >= 5.0] or self.samples
        if not active:
            return {"gpu_avg": 0.0, "gpu_max": 0.0, "mem_avg": 0.0, "mem_max": 0.0, "bw_avg_gbs": 0.0, "bw_max_gbs": 0.0, "power_avg_w": 0.0}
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


def _make_job(prompt: str, w: int, h: int, seed: int) -> server._BatchJob:
    return server._BatchJob(
        request=None,  # type: ignore[arg-type]
        endpoint="bench",
        prompt=prompt,
        negative_prompt=NEG,
        width=w,
        height=h,
        steps=STEPS,
        cfg_scale=CFG,
        samples=1,
        seed=seed,
        num_chunks=server._count_prompt_chunks(prompt, NEG),
        priority=0,
        enqueued_at=time.monotonic(),
        future=None,  # type: ignore[arg-type]
    )


def _run_chunk_bucketed_bs4(
    items: list[tuple[str, str, int]], w: int, h: int
) -> tuple[dict[str, Image.Image], list[float], float]:
    """Group items by num_chunks and execute in BS<=4 batches. Returns (images_by_key, per_item_lats, wall_s)."""
    buckets: dict[int, list[tuple[str, server._BatchJob]]] = {}
    for key, prompt, seed in items:
        job = _make_job(prompt, w, h, seed)
        buckets.setdefault(job.num_chunks, []).append((key, job))

    out: dict[str, Image.Image] = {}
    lats: list[float] = []
    torch.cuda.synchronize()
    t_all = time.monotonic()
    for ch in sorted(buckets):
        entries = buckets[ch]
        for start in range(0, len(entries), 4):
            chunk_slice = entries[start : start + 4]
            jobs = [j for _, j in chunk_slice]
            torch.cuda.synchronize()
            t0 = time.monotonic()
            grouped = server._infer_batch_sync(jobs)
            torch.cuda.synchronize()
            dt = time.monotonic() - t0
            lats.extend([dt] * len(jobs))
            for (key, _), imgs in zip(chunk_slice, grouped):
                out[key] = imgs[0]
    torch.cuda.synchronize()
    return out, lats, time.monotonic() - t_all


def _make_ar_comparison_sheet(
    ar_images: dict[str, dict[str, Image.Image]],
    sample_keys: list[tuple[str, str]],
    out_path: Path,
) -> None:
    """Create a 6-column (AR1..AR6) x 4-row (Long, Short, Wide, Fitted) visual sheet preserving true aspect ratios."""
    cell_w, cell_h = 260, 340
    pad, hdr = 12, 32
    cols = len(RESOLUTIONS)
    rows = len(sample_keys)
    sheet = Image.new(
        "RGB",
        (cols * cell_w + (cols + 1) * pad, rows * (cell_h + hdr) + (rows + 1) * pad + 26),
        (246, 247, 250),
    )
    draw = ImageDraw.Draw(sheet)

    for c, (ar_id, ratio, w, h, _) in enumerate(RESOLUTIONS):
        x = pad + c * (cell_w + pad)
        draw.text((x + 4, 8), f"{ar_id} {ratio} ({w}x{h})", fill=(15, 25, 60))

    for r, (cat_label, key) in enumerate(sample_keys):
        y = 26 + pad + r * (cell_h + hdr + pad)
        for c, (ar_id, _, _, _, _) in enumerate(RESOLUTIONS):
            x = pad + c * (cell_w + pad)
            draw.text((x + 4, y + 8), f"{cat_label}", fill=(40, 45, 55))
            img = ar_images[ar_id][key]
            # Fit inside (cell_w, cell_h) preserving exact native aspect ratio (letterboxed on neutral bg)
            scale = min(cell_w / img.width, cell_h / img.height)
            nw, nh = int(round(img.width * scale)), int(round(img.height * scale))
            resized = img.resize((nw, nh), Image.Resampling.LANCZOS)
            # Draw subtle frame
            draw.rectangle((x, y + hdr, x + cell_w, y + hdr + cell_h), fill=(228, 231, 236))
            px = x + (cell_w - nw) // 2
            py = y + hdr + (cell_h - nh) // 2
            sheet.paste(resized, (px, py))

    sheet.save(out_path, format="JPEG", quality=92, subsampling=0)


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

    # 1. Pixel count & compatibility check
    log("\n=== Resolution Pixel Count & SDXL Compatibility Check ===")
    compat_info = {}
    for ar_id, ratio, w, h, purpose in RESOLUTIONS:
        px = w * h
        mp = px / 1e6
        div64 = (w % 64 == 0) and (h % 64 == 0)
        div32 = (w % 32 == 0) and (h % 32 == 0)
        lat_w, lat_h = w // 8, h // 8
        note = "OK (div64)" if div64 else ("OK in UNet (div32, NOT div64 -> _round_to_64 rounds 1120->1152)" if div32 else "INCOMPATIBLE")
        if mp < 0.70:
            note += " | LOW-MP (<0.7MP SDXL prior risk)"
        elif mp > 1.15:
            note += " | HIGH-MP (>1.15MP)"
        compat_info[ar_id] = {"ratio": ratio, "w": w, "h": h, "pixels": px, "mp": round(mp, 3), "div64": div64, "div32": div32, "latent": f"{lat_w}x{lat_h}", "note": note}
        log(f"  {ar_id} ({ratio:4s}) {w:4d}x{h:<4d} = {px:>9,d} px ({mp:.2f} MP) | latent={lat_w:3d}x{lat_h:<3d} | {note}")

    # 2. BF16 native reference on 4 key representative dresses (1 per category) across all 6 ARs
    rep_keys = [
        ("Long: emerald", CATEGORY_PROMPTS["long_dress"][0][0], CATEGORY_PROMPTS["long_dress"][0][1], 42),
        ("Short: tweed", CATEGORY_PROMPTS["short_dress"][0][0], CATEGORY_PROMPTS["short_dress"][0][1], 52),
        ("Wide: gold ball", CATEGORY_PROMPTS["wide_gown"][0][0], CATEGORY_PROMPTS["wide_gown"][0][1], 62),
        ("Fitted: cream", CATEGORY_PROMPTS["fitted_dress"][0][0], CATEGORY_PROMPTS["fitted_dress"][0][1], 72),
    ]
    log("\n=== Generating Native BF16 Reference (4 representative category dresses x 6 ARs) ===")
    pipe = _load_pipe("none", False)
    server.state.pipe = pipe
    server.state.device = "cuda"
    bf16_refs: dict[str, dict[str, Image.Image]] = {}
    for ar_id, _, w, h, _ in RESOLUTIONS:
        bf16_refs[ar_id] = {}
        items = [(key, prompt, seed) for _, key, prompt, seed in rep_keys]
        imgs, _, _ = _run_chunk_bucketed_bs4(items, w, h)
        bf16_refs[ar_id] = imgs
    log("BF16 native references complete (24 images).")
    server.state.pipe = None
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Load Winning FP8 W8A8 + compile_repeated_blocks(dynamic=True)
    log("\n=== Loading Winning Config: RealVisXL V5.0 + FP8 W8A8 + compile_repeated_blocks(dynamic=True) ===")
    pipe = _load_pipe("fp8_w8a8", True)
    server.state.pipe = pipe
    server.state.device = "cuda"
    model_vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    log(f"Model loaded: model_vram={model_vram_gb:.2f} GB")

    # Warmup symbolic compiled graphs
    _ = server._infer_sync(EXP_A_SPECS[0][1], NEG, 832, 1216, 1, CFG, 1, 42)
    _ = server._infer_batch_sync([_make_job(EXP_A_SPECS[i][1], 832, 1216, 42 + i) for i in range(4)])
    torch.cuda.synchronize()
    log("Warmup complete.")

    # ------------------------------------------------------------------
    # EXPERIMENT A: 6 Resolutions x 16 Prompts (BS=4 + Similar Chunk Bucketing)
    # ------------------------------------------------------------------
    log("\n=== EXPERIMENT A: Resolution Performance (16 dresses, BS=4 + Similar Chunk Bucketing) ===")
    exp_a_results: dict[str, dict] = {}
    ar_rep_fp8: dict[str, dict[str, Image.Image]] = {}

    exp_a_items = [(name, prompt, 42 + i) for i, (name, prompt) in enumerate(EXP_A_SPECS)]
    # Ensure rep_keys seeds match so we can also compute BF16 parity directly
    rep_seed_map = {key: seed for _, key, _, seed in rep_keys}
    exp_a_items = [(name, prompt, rep_seed_map.get(name, 42 + i)) for i, (name, prompt) in enumerate(EXP_A_SPECS)]

    for ar_id, ratio, w, h, purpose in RESOLUTIONS:
        # 1-step shape warmup so first batch isn't penalized by allocator setup
        _ = server._infer_sync(EXP_A_SPECS[0][1], NEG, w, h, 1, CFG, 1, 42)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        sampler = _NVMLSampler(GPU_INDEX)
        sampler.start()
        imgs_map, lats, wall_s = _run_chunk_bucketed_bs4(exp_a_items, w, h)
        tel = sampler.stop()
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        p50 = float(np.percentile(lats, 50))
        p95 = float(np.percentile(lats, 95))

        # Parity vs native BF16 on the 4 category representatives
        maes, psnrs = [], []
        for _, key, _, _ in rep_keys:
            m, p = _parity(bf16_refs[ar_id][key], imgs_map[key])
            maes.append(m)
            psnrs.append(p)
        ar_rep_fp8[ar_id] = imgs_map

        # Save the 4 representative images per AR
        ar_dir = OUT_DIR / f"expA_{ar_id}_{w}x{h}"
        ar_dir.mkdir(parents=True, exist_ok=True)
        for _, key, _, _ in rep_keys:
            imgs_map[key].save(ar_dir / f"{key}.jpg", quality=92, subsampling=0)

        res = {
            "ar_id": ar_id,
            "ratio": ratio,
            "w": w,
            "h": h,
            "pixels": w * h,
            "wall_s": round(wall_s, 2),
            "img_per_s": round(16.0 / wall_s, 3),
            "s_per_img": round(wall_s / 16.0, 2),
            "p50_s": round(p50, 2),
            "p95_s": round(p95, 2),
            "peak_vram_gb": round(peak_gb, 2),
            "gpu_util_avg": round(tel["gpu_avg"], 1),
            "gpu_util_max": round(tel["gpu_max"], 0),
            "dram_util_avg": round(tel["mem_avg"], 1),
            "dram_bw_avg_gbs": round(tel["bw_avg_gbs"], 0),
            "dram_bw_max_gbs": round(tel["bw_max_gbs"], 0),
            "power_avg_w": round(tel["power_avg_w"], 0),
            "vs_bf16_mae": round(float(np.mean(maes)), 2),
            "vs_bf16_psnr_db": round(float(np.mean(psnrs)), 1),
        }
        exp_a_results[ar_id] = res
        log(
            f"  {ar_id} {ratio:4s} ({w:4d}x{h:<4d}): wall={res['wall_s']:5.2f}s | {res['img_per_s']:.3f} img/s "
            f"| p50={res['p50_s']:.2f}s p95={res['p95_s']:.2f}s | peakVRAM={res['peak_vram_gb']:.2f}GB "
            f"| GPU={res['gpu_util_avg']:.1f}% | DRAM={res['dram_util_avg']:.1f}% ({res['dram_bw_avg_gbs']:.0f} GB/s) "
            f"| Pwr={res['power_avg_w']:.0f}W | vsBF16 MAE={res['vs_bf16_mae']:.2f} PSNR={res['vs_bf16_psnr_db']:.1f}dB"
        )

    # Build 6-AR x 4-category visual comparison sheet
    _make_ar_comparison_sheet(
        ar_rep_fp8,
        [(lbl, key) for lbl, key, _, _ in rep_keys],
        OUT_DIR / "expA_6ar_4categories.jpg",
    )
    log(f"Saved 6-AR visual sheet -> {OUT_DIR / 'expA_6ar_4categories.jpg'}")

    # ------------------------------------------------------------------
    # EXPERIMENT B: Full 40-Prompt Quality Suite (10 per category) + Multi-Seed
    # Run across the 3 primary catalogue candidates (AR1 2:3, AR5 4:5, AR4 1:1)
    # + multi-seed check (2 seeds: 42 & 1042) on 2 dresses/category across all 6 ARs
    # ------------------------------------------------------------------
    log("\n=== EXPERIMENT B: 40-Prompt Dress Quality Suite (10/category) + Multi-Seed Consistency ===")
    all_40_items = [
        (name, prompt, 100 + idx)
        for idx, (cat, plist) in enumerate(CATEGORY_PROMPTS.items())
        for name, prompt in plist
    ]
    # Give each prompt a unique deterministic seed (100..139)
    all_40_items = []
    seed_i = 100
    for cat in ("long_dress", "short_dress", "wide_gown", "fitted_dress"):
        for name, prompt in CATEGORY_PROMPTS[cat]:
            all_40_items.append((name, prompt, seed_i))
            seed_i += 1

    exp_b_summary: dict[str, dict] = {}
    primary_ars = [("AR1", 832, 1216), ("AR5", 896, 1120), ("AR4", 1024, 1024)]
    exp_b_imgs: dict[str, dict[str, Image.Image]] = {}

    for ar_id, w, h in primary_ars:
        # 40 prompts (seed A) + 8 multi-seed repeats (2 per category, seed B = seed + 1000) = 48 images
        multiseed_items = []
        for cat in ("long_dress", "short_dress", "wide_gown", "fitted_dress"):
            for k in (0, 1):
                name, prompt = CATEGORY_PROMPTS[cat][k]
                multiseed_items.append((f"{name}_seed2", prompt, 1100 + hash(name) % 500))
        combined = all_40_items + multiseed_items
        imgs_map, _, wall_s = _run_chunk_bucketed_bs4(combined, w, h)
        exp_b_imgs[ar_id] = imgs_map

        # Compute edge-clipping proxy (border non-background saturation/contrast at top & bottom 2% rows)
        # Helps detect cut-off hemlines or cropped tops quantitatively alongside visual inspection!
        cat_stats: dict[str, dict] = {}
        for cat in ("long_dress", "short_dress", "wide_gown", "fitted_dress"):
            bottom_clip_scores = []
            side_clip_scores = []
            for name, _ in CATEGORY_PROMPTS[cat]:
                arr = np.asarray(imgs_map[name].convert("RGB"), dtype=np.float32)
                # Estimate backdrop color from top-left & top-right 16x16 corners
                bg = np.median(np.concatenate([arr[:16, :16].reshape(-1, 3), arr[:16, -16:].reshape(-1, 3)]), axis=0)
                # Fraction of bottom 1.5% strip differing significantly from backdrop (indicates garment touching/clipped at bottom edge)
                bot_strip = arr[int(h * 0.985) :, int(w * 0.15) : int(w * 0.85)]
                bot_diff = np.linalg.norm(bot_strip - bg, axis=-1)
                bottom_clip_scores.append(float((bot_diff > 35.0).mean()))
                # Fraction of left/right 1.5% strips differing from backdrop (wide skirt clipped at side edges)
                left_s = arr[int(h * 0.25) : int(h * 0.95), : max(8, int(w * 0.015))]
                right_s = arr[int(h * 0.25) : int(h * 0.95), -max(8, int(w * 0.015)) :]
                side_diff = np.concatenate([
                    np.linalg.norm(left_s - bg, axis=-1).ravel(),
                    np.linalg.norm(right_s - bg, axis=-1).ravel(),
                ])
                side_clip_scores.append(float((side_diff > 35.0).mean()))
            cat_stats[cat] = {
                "bottom_edge_touch_pct": round(100.0 * float(np.mean(bottom_clip_scores)), 1),
                "side_edge_touch_pct": round(100.0 * float(np.mean(side_clip_scores)), 1),
            }

        exp_b_summary[ar_id] = {"n_images": len(combined), "wall_s": round(wall_s, 2), "img_per_s": round(len(combined) / wall_s, 3), "edge_stats": cat_stats}
        log(f"  EXP B {ar_id} ({w}x{h}): 48 imgs (40 prompts + 8 multi-seed) in {wall_s:.1f}s ({len(combined)/wall_s:.2f} img/s)")
        for cat, st in cat_stats.items():
            log(f"     {cat:12s} | bottom_edge_touch={st['bottom_edge_touch_pct']:4.1f}% | side_edge_touch={st['side_edge_touch_pct']:4.1f}%")

        # Save a category gallery sheet for visual inspection (4 rows x 5 dresses = 20 dresses per AR)
        tw, th = 220, int(round(220 * h / w))
        pad = 10
        g_sheet = Image.new("RGB", (5 * tw + 6 * pad, 4 * (th + 22) + 5 * pad), (246, 247, 250))
        g_draw = ImageDraw.Draw(g_sheet)
        for r, cat in enumerate(("long_dress", "short_dress", "wide_gown", "fitted_dress")):
            y = pad + r * (th + 22 + pad)
            for c in range(5):
                name, _ = CATEGORY_PROMPTS[cat][c]
                x = pad + c * (tw + pad)
                g_draw.text((x + 2, y + 4), name[:22], fill=(25, 25, 35))
                g_sheet.paste(imgs_map[name].resize((tw, th), Image.Resampling.LANCZOS), (x, y + 22))
        g_path = OUT_DIR / f"expB_gallery_{ar_id}.jpg"
        g_sheet.save(g_path, format="JPEG", quality=90, subsampling=0)
        log(f"     Saved visual gallery -> {g_path}")

    # Save multi-seed comparison sheet for AR1 vs AR5 vs AR4 (seed 1 vs seed 2 on 4 categories)
    tw, th = 220, 300
    pad = 10
    ms_sheet = Image.new("RGB", (6 * tw + 7 * pad, 4 * (th + 24) + 5 * pad), (246, 247, 250))
    ms_draw = ImageDraw.Draw(ms_sheet)
    for r, cat in enumerate(("long_dress", "short_dress", "wide_gown", "fitted_dress")):
        name, _ = CATEGORY_PROMPTS[cat][0]
        y = pad + r * (th + 24 + pad)
        col = 0
        for ar_id, _, _ in primary_ars:
            for suffix, s_lbl in (("", "S1"), ("_seed2", "S2")):
                x = pad + col * (tw + pad)
                img = exp_b_imgs[ar_id][f"{name}{suffix}"]
                ms_draw.text((x + 2, y + 4), f"{ar_id} {s_lbl} ({cat[:5]})", fill=(20, 25, 40))
                scale = min(tw / img.width, th / img.height)
                nw, nh = int(round(img.width * scale)), int(round(img.height * scale))
                ms_draw.rectangle((x, y + 24, x + tw, y + 24 + th), fill=(228, 231, 236))
                ms_sheet.paste(img.resize((nw, nh), Image.Resampling.LANCZOS), (x + (tw - nw) // 2, y + 24 + (th - nh) // 2))
                col += 1
    ms_path = OUT_DIR / "expB_multiseed_compare.jpg"
    ms_sheet.save(ms_path, format="JPEG", quality=90, subsampling=0)
    log(f"Saved multi-seed sheet -> {ms_path}")

    payload = {"compat": compat_info, "exp_a": exp_a_results, "exp_b": exp_b_summary}
    JSON_PATH.write_text(json.dumps(payload, indent=2))
    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"Saved results to {JSON_PATH} and {LOG_PATH}")


if __name__ == "__main__":
    main()
