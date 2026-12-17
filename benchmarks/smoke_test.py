"""End-to-end smoke test for server.py (/health, auth, v2beta core, v1 txt2img).

Run:
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 SDXL_API_TOKEN=test-secret \
      .venv/bin/python benchmarks/smoke_test.py
"""

import base64
from pathlib import Path
import sys
import time

from fastapi.testclient import TestClient
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import server  # noqa: E402

OUT_DIR = ROOT / "benchmarks" / "outputs"
LOG_PATH = ROOT / "benchmarks" / "logs" / "smoke_test.log"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    headers = {"Authorization": f"Bearer {server.SDXL_API_TOKEN}"} if server.SDXL_API_TOKEN else {}

    with TestClient(server.app) as client:
        # 1. Wait for non-blocking background loader to become ready via /health
        t0 = time.monotonic()
        saw_loading = False
        while True:
            r = client.get("/health")
            if r.status_code == 200:
                log(f"HEALTH OK ({time.monotonic() - t0:.1f}s): {r.json()}")
                break
            if r.status_code == 503 and not saw_loading:
                log(f"HEALTH LOADING: {r.status_code} {r.json()}")
                saw_loading = True
            elif r.status_code == 500:
                raise RuntimeError(f"Model load failed: {r.json()}")
            time.sleep(0.5)

        # 2. Verify auth rejects missing & bad tokens when SDXL_API_TOKEN is set
        if server.SDXL_API_TOKEN:
            r_unauth = client.post("/v2beta/stable-image/generate/core", data={"prompt": "test"})
            assert r_unauth.status_code == 401, f"Expected 401, got {r_unauth.status_code}"
            r_bad = client.post(
                "/v2beta/stable-image/generate/core",
                headers={"Authorization": "Bearer wrong-token"},
                data={"prompt": "test"},
            )
            assert r_bad.status_code == 401, f"Expected 401, got {r_bad.status_code}"
            log("AUTH CHECK OK: missing & wrong tokens rejected with 401")

        torch.cuda.reset_peak_memory_stats()

        # 3. Test v2beta Core (exact StyleGenAI multipart format)
        t1 = time.monotonic()
        r_v2 = client.post(
            "/v2beta/stable-image/generate/core",
            headers=headers,
            files={
                "prompt": (None, "Editorial resort fashion photo of a white linen blazer dress, sunlit terrace, sharp focus"),
                "negative_prompt": (None, "blurry, low quality, watermark"),
                "aspect_ratio": (None, "2:3"),
                "output_format": (None, "jpeg"),
                "seed": (None, "42"),
            },
        )
        assert r_v2.status_code == 200, f"v2beta failed: {r_v2.status_code} {r_v2.text}"
        assert r_v2.headers["content-type"] == "image/jpeg"
        assert r_v2.content[:2] == b"\xff\xd8", "Response does not start with JPEG magic bytes"
        v2_path = OUT_DIR / "smoke_v2beta.jpg"
        v2_path.write_bytes(r_v2.content)
        log(f"V2BETA OK: {len(r_v2.content)//1024} KB JPEG in {time.monotonic() - t1:.2f}s -> {v2_path}")

        # 4. Test v1 Text-to-Image (exact StyleGenAI JSON format)
        t2 = time.monotonic()
        r_v1 = client.post(
            "/v1/generation/stable-diffusion-xl-1024-v1-0/text-to-image",
            headers=headers,
            json={
                "text_prompts": [
                    {"text": "Minimalist tailored navy wool coat on studio model, editorial fashion", "weight": 1.0},
                    {"text": "blurry, deformed, watermark", "weight": -1.0},
                ],
                "cfg_scale": 6.0,
                "steps": 25,
                "samples": 1,
                "width": 1024,
                "height": 1024,
                "seed": 123456,
            },
        )
        assert r_v1.status_code == 200, f"v1 failed: {r_v1.status_code} {r_v1.text}"
        body = r_v1.json()
        png_bytes = base64.b64decode(body["artifacts"][0]["base64"])
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n", "Decoded bytes are not valid PNG"
        v1_path = OUT_DIR / "smoke_v1_txt2img.png"
        v1_path.write_bytes(png_bytes)
        log(f"V1 TXT2IMG OK: {len(png_bytes)//1024} KB PNG in {time.monotonic() - t2:.2f}s -> {v1_path}")

        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3)
        log(f"VRAM: allocated={alloc_gb:.2f} GB, peak={peak_gb:.2f} GB")

    LOG_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nSaved smoke test log to {LOG_PATH}")


if __name__ == "__main__":
    main()
