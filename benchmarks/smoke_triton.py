"""Smoke test for a running Triton stack (docker-compose.triton.yml). Uses HTTP only; needs no GPU here.

Run:
    SDXL_API_TOKEN=... .venv/bin/python benchmarks/smoke_triton.py [http://localhost:8009]
"""

import base64
import io
import os
import sys
import time

import httpx
from PIL import Image

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8009"
HEADERS = {"Authorization": f"Bearer {os.environ['SDXL_API_TOKEN']}"}
V2 = "/v2beta/stable-image/generate/core"


def main() -> None:
    with httpx.Client(base_url=BASE, timeout=300) as c:
        health = c.get("/health")
        assert health.status_code == 200 and health.json()["device"] == "triton", health.text
        print("HEALTH OK:", health.json())

        assert c.post(V2, data={"prompt": "x"}).status_code == 401
        print("AUTH OK")

        data = {"prompt": "photo of a white linen dress, sunlit terrace", "aspect_ratio": "2:3",
                "output_format": "png", "seed": "42"}
        shots = []
        for _ in range(2):
            t = time.monotonic()
            r = c.post(V2, headers=HEADERS, data=data)
            assert r.status_code == 200, r.text
            shots.append(r.content)
            print(f"V2BETA OK: {time.monotonic() - t:.2f}s")
        img = Image.open(io.BytesIO(shots[0]))
        assert img.size == (832, 1216), img.size
        assert max(hi - lo for lo, hi in img.convert("RGB").getextrema()) > 50, "image is blank"
        assert shots[0] == shots[1], "same seed gave different images"

        r = c.post("/v1/generation/any/text-to-image", headers=HEADERS, json={
            "text_prompts": [{"text": "navy wool coat, " * 40}, {"text": "blurry", "weight": -1}],
            "width": 768, "height": 768, "steps": 10, "samples": 2, "seed": 7})
        assert r.status_code == 200, r.text
        arts = r.json()["artifacts"]
        assert [a["seed"] for a in arts] == [7, 8]
        assert base64.b64decode(arts[0]["base64"])[:4] == b"\x89PNG"
        assert arts[0]["base64"] != arts[1]["base64"]
        print("V1 OK: long prompt, 2 samples")

        r = c.post("/batch", headers=HEADERS, json={"items": [
            {"prompt": "red scarf", "steps": 5, "width": 512, "height": 512}, {"prompt": " "}]})
        assert r.status_code == 200 and (r.json()["succeeded"], r.json()["failed"]) == (1, 1), r.text
        print("BATCH OK: bad item isolated")


if __name__ == "__main__":
    main()
