FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface

# g++ (which brings gcc) is needed at runtime: torch.compile builds small kernel launchers.
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl g++ && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install PyTorch cu128 first (required for NVIDIA Blackwell sm_120 GPUs)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .

EXPOSE 8009

HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://localhost:8009/health || exit 1

# Always run 1 worker: each worker loads its own copy of the model into VRAM.
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8009", "--workers", "1"]
