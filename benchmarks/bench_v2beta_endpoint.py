"""Apples-to-apples benchmark of the live v2beta Core HTTP endpoint (INT8 Weight-Only + VAE tiling/slicing).

Uses the exact same royal-blue crochet dress prompt, 2:3 (832x1216), 25 steps, CFG 6.0, seed 42
as benchmarks/results.csv so rows are directly comparable.

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 SDXL_API_TOKEN=bench-token \
      .venv/bin/python benchmarks/bench_v2beta_endpoint.py
"""

from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

OUT_PATH = ROOT / "benchmarks" / "outputs" / "bench_v2beta_int8_tiled.jpg"
LOG_PATH = ROOT / "benchmarks" / "logs" / "bench_v2beta_endpoint.log"

PROMPT = (
    "Deep royal indigo-blue long-sleeve open-knit floral crochet lace midi dress with boat neckline, "
    "intricate handmade openwork botanical crochet texture across the bodice and sleeves, "
    "flattering symmetrical side waist cut-outs exposing the midriff sides, "
    "flowing crochet-knit A-line skirt, editorial golden-hour coastal fashion photography on blonde model, "
    "ultra detailed yarn stitchwork, sharp focus"
)
NEG = "blurry, low quality, deformed, distorted anatomy, extra limbs, bad hands, watermark, text"


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    headers = {"Authorization": f"Bearer {server.SDXL_API_TOKEN}"} if server.SDXL_API_TOKEN else {}

    with TestClient(server.app) as client:
        while True:
            r = client.get("/health")
            if r.status_code == 200:
                log(f"HEALTH: {r.json()}")
                break
            if r.status_code == 500:
                raise RuntimeError(f"Model load failed: {r.json()}")
            time.sleep(0.5)

        model_vram_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        torch.cuda.reset_peak_memory_stats()

        def call_v2beta() -> tuple[float, bytes]:
            torch.cuda.synchronize()
            t0 = time.monotonic()
            resp = client.post(
                "/v2beta/stable-image/generate/core",
                headers=headers,
                files={
                    "prompt": (None, PROMPT),
                    "negative_prompt": (None, NEG),
                    "aspect_ratio": (None, "2:3"),
                    "output_format": (None, "jpeg"),
                    "seed": (None, "42"),
                },
            )
            torch.cuda.synchronize()
            dt = time.monotonic() - t0
            assert resp.status_code == 200, f"HTTP {resp.status_code}: {resp.text}"
            return dt, resp.content

        t_first, _ = call_v2beta()
        t_s1, _ = call_v2beta()
        t_s2, jpg_bytes = call_v2beta()
        t_steady = min(t_s1, t_s2)
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

        OUT_PATH.write_bytes(jpg_bytes)
        log(
            f"RESULT: endpoint='v2beta/core' model_vram_gb={model_vram_gb:.2f} "
            f"peak_vram_gb={peak_vram_gb:.2f} first_s={t_first:.2f} steady_s={t_steady:.2f} "
            f"jpeg_kb={len(jpg_bytes)//1024} out={OUT_PATH}"
        )

    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nSaved log to {LOG_PATH}")


if __name__ == "__main__":
    main()
