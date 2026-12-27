# SDXL Image API: production deployment

Self-hosted SDXL text-to-image service that StyleGenAI calls in place of the Stability AI API.

**Maintainer:** Showrin (Showrin@aci-bd.com)

| Container | Image | Purpose |
|---|---|---|
| `sdxl_prod_api` | `registry.acimisai.com/sdxl-api` | Image generation API (needs a GPU) |
| `sdxl_prod_prometheus` | `prom/prometheus:v3.13.1` | Collects metrics; not exposed on the host |
| `sdxl_prod_grafana` | `grafana/grafana:13.2.0` | "SDXL API" dashboard, set up automatically |

## Requirements

- NVIDIA GPU with FP8 support (tested on RTX PRO 6000 Blackwell) and about 8 GB of free VRAM
- Docker with Compose v2 and the NVIDIA Container Toolkit
- Access to `registry.acimisai.com`
- About 7 GB of disk for model weights, plus the images

## Setup

```bash
git clone -b deploy <repository-url> sdxl-deploy
cd sdxl-deploy
cp env.example .env        # set SDXL_API_TOKEN, GRAFANA_ADMIN_PASSWORD, SDXL_GPU_ID and the ports
docker login registry.acimisai.com
docker compose -f prod.docker-compose.yml pull
docker compose -f prod.docker-compose.yml up -d
```

### Model weights

Weights are not in git. The first start downloads them from Hugging Face (public models, no token needed) into `volume_data/huggingface_hub`. On a server without internet access, copy that folder over from another machine before starting.

### Database

The service has no database and no seed data, so there is no `init.sql`.

## Check that it works

```bash
curl http://localhost:8009/health      # 503 while loading, 200 when ready

curl -X POST http://localhost:8009/v2beta/stable-image/generate/core \
  -H "Authorization: Bearer <SDXL_API_TOKEN>" \
  -F "prompt=studio photo of a navy wool coat" \
  -F "aspect_ratio=2:3" -F "output_format=jpeg" \
  --output test.jpg
```

Grafana is at `http://<server>:3009`. Log in with `GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD`.

`/health` and `/metrics` on the API port need no key, so do not expose them to the internet.

## Connect StyleGenAI

```bash
STABILITY_API_HOST=http://<server>:8009
STABILITYAI_API_KEY_1=<SDXL_API_TOKEN>
```

## Update or roll back

Set `VERSION` in `.env`, then run `pull` and `up -d` again.

## Logs and stopping

```bash
docker compose -f prod.docker-compose.yml logs -f api
docker compose -f prod.docker-compose.yml down
```
