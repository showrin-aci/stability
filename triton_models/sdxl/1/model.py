"""Triton Python-backend model: runs the SDXL pipeline from server.py inside Triton.

Input `request` is JSON {"jobs": [...]}; all jobs must share one shape_key. Output `images` holds
every image in job order. An empty job list returns no images, only `info`.
"""

import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import triton_python_backend_utils as pb_utils

# The backend embeds Python, so sys.executable is not an interpreter torch.compile can spawn.
sys.executable = "/usr/bin/python3"

import server  # noqa: E402


class TritonPythonModel:
    def initialize(self, args):
        limit_gb = float(os.getenv("SDXL_VRAM_LIMIT_GB") or 0)
        if limit_gb > 0:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, limit_gb * 1024**3 / total), 0)

        server._load_pipeline()
        if not server.state.ready:
            raise RuntimeError(f"SDXL failed to load: {server.state.load_error}")
        s = server.state
        self.info = json.dumps(
            {
                "dtype": s.dtype,
                "quantization": s.quantization,
                "compiled": s.compiled,
                "gpu_name": s.gpu_name,
                "compute_percent": os.getenv("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", "100"),
            }
        )

    def execute(self, requests):
        return [self._run(r) for r in requests]

    def _run(self, request):
        try:
            raw = pb_utils.get_input_tensor_by_name(request, "request").as_numpy()[0]
            jobs = [SimpleNamespace(**j) for j in json.loads(raw)["jobs"]]
            images = np.zeros((0, 0, 0, 3), dtype=np.uint8)
            if jobs:
                groups = server._infer_batch_sync(jobs)
                images = np.stack([np.asarray(img.convert("RGB")) for g in groups for img in g])
            return pb_utils.InferenceResponse(
                [
                    pb_utils.Tensor("images", images),
                    pb_utils.Tensor("info", np.array([self.info], dtype=object)),
                ]
            )
        except Exception as exc:
            server.logger.exception("SDXL inference failed")
            torch.cuda.empty_cache()
            return pb_utils.InferenceResponse(error=pb_utils.TritonError(repr(exc)))
