"""Benchmark the deployed FP8 W8A8 + regional torch.compile path against INT8 WO and BF16 (Exp 7).

Loads the model through server.py, so it measures what the service runs: solo and batched latency,
latency on other resolutions / prompt lengths, recompiles after warm-up, and peak VRAM.

Run one mode per process (fp8, int8 or bf16):
    HF_HOME="$HOME/.cache/huggingface" CUDA_VISIBLE_DEVICES=1 SDXL_API_TOKEN=bench-token \
      .venv/bin/python benchmarks/bench_regional_compile.py fp8
"""

import os
from pathlib import Path
import sys
import time

MODES = {"fp8": ("fp8_w8a8", "true"), "int8": ("int8_weight_only", "false"), "bf16": ("none", "false")}
MODE = sys.argv[1] if len(sys.argv) > 1 else "fp8"
os.environ["SDXL_QUANTIZATION"], os.environ["SDXL_COMPILE"] = MODES[MODE]

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "benchmarks"))
import torch  # noqa: E402
from torch._dynamo.utils import counters  # noqa: E402

from bench_fp8_vs_int8 import NEG, PROMPT  # noqa: E402
import server  # noqa: E402

OUT_DIR = ROOT / "benchmarks" / "outputs"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    server._load_pipeline()
    if not server.state.ready:
        raise RuntimeError(server.state.load_error)
    print(f"{MODE}: ready in {time.monotonic() - t0:.1f}s", flush=True)
    graphs = counters["stats"].get("unique_graphs", 0)

    def run(size: str, batch: int = 1, prompt: str = PROMPT, repeat: int = 1) -> list:
        w, h = server.ASPECT_RATIOS[size]
        chunks = server._count_prompt_chunks(prompt, NEG)
        jobs = [
            server._BatchJob(None, "bench", prompt, NEG, w, h, 25, 6.0, 1, 42 + i, chunks, 0, 0.0, None)
            for i in range(batch)
        ]
        torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(repeat):
            t = time.monotonic()
            images = server._infer_batch_sync(jobs)
            times.append(time.monotonic() - t)
        print(
            f"{MODE} {size} bs={batch} chunks={chunks}: {min(times):.2f}s ({min(times) / batch:.2f} s/img) "
            f"peak={torch.cuda.max_memory_allocated() / 1024**3:.2f} GB "
            f"recompiles={counters['stats'].get('unique_graphs', 0) - graphs}",
            flush=True,
        )
        return images

    solo = run("2:3", repeat=3)[0][0]
    solo.save(OUT_DIR / f"bench_regional_{MODE}.png")
    for batch in (2, 4, 8):
        run("2:3", batch)
    for size in ("1:1", "16:9", "9:21"):
        run(size)
    run("2:3", prompt=f"{PROMPT}, {PROMPT}")


if __name__ == "__main__":
    main()
