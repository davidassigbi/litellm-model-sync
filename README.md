# lmstudio-to-litellm

Keeps LiteLLM model lists in sync with local model servers — LM Studio and/or llama-swap. A single-file Python service that runs as a Docker container, polls the enabled sources' APIs and the LiteLLM management API, and reconciles the two.

A source is enabled by setting its base URL: LM Studio via `LMS_BASE_URL`, llama-swap via `LLAMASWAP_BASE_URL`. Both can be enabled at the same time.

## What it does each cycle

For every **enabled source**:

1. Reads the source's model list — `GET {LMS_BASE_URL}/api/v1/models` for LM Studio (only entries with `"type": "llm"`), or `GET {LLAMASWAP_BASE_URL}/v1/models` for llama-swap (all callable models; entries of type `peer` and ids containing `*` are skipped).
2. Reads `GET /model/info` from LiteLLM and keeps only managed entries — those whose `model_name` starts with the source's prefix (`MODEL_PREFIX` / `LLAMASWAP_MODEL_PREFIX`), or that carry the source's tag (`MODEL_TAG` / `LLAMASWAP_MODEL_TAG`). The source model key is stored in each entry's `litellm_params.model` (llama-swap models are registered as `openai/<id>` with `api_base` pointing at the llama-swap instance).
3. Adds models present in the source but missing in LiteLLM (`POST /model/new`).
4. Deletes managed models no longer present in the source (`POST /model/delete`).
5. Refreshes changed entries via `PATCH /model/{id}/update`: the full source model info is stored under `model_info.lmstudio_info` / `model_info.llamaswap_info`, and `model_name` is reset to `{prefix}{key}` if it has drifted (e.g. after a prefix change). Volatile fields (`status`, and llama-swap's per-request `created` timestamp) are excluded so idle servers don't cause constant updates.

Safety rule: if a source cannot be read, that source's whole cycle is skipped and nothing is ever deleted.

By default it runs forever, one cycle every `POLL_INTERVAL` seconds; pass `--once` to run a single cycle and exit (for testing).

To remove **all** managed models (across all enabled sources) in one shot — even those still present in the sources — run `python3 main.py --once --delete-all`. Without `--yes` it only lists the targets and deletes nothing; with `--yes` it deletes them.

## Configuration

All configuration is via environment variables. Copy `.env.example` to `.env` in this directory and fill in real values — or fetch the example straight from GitHub:

```sh
curl -o .env https://raw.githubusercontent.com/davidassigbi/lmstudio-to-litellm/main/.env.example
```

`.env` is gitignored (chmod 600) and never committed or baked into the image. Docker Compose reads it automatically, and standalone runs use `--env-file .env`.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `LITELLM_BASE_URL` | yes | — | LiteLLM proxy base URL, e.g. `http://localhost:4000` |
| `LITELLM_MASTER_KEY` | yes | — | Master key for the management endpoints (`/model/new`, `/model/info`, `/model/delete`) |
| `LMS_BASE_URL` | no | *(unset)* | LM Studio native API base URL (no `/v1` suffix), e.g. `http://192.168.1.50:1234`; enables the LM Studio source when set |
| `LMS_API_TOKEN` | no | *(empty)* | Optional LM Studio API token; sent as Bearer auth on LM Studio requests when set |
| `LITELLM_CREDENTIAL_NAME` | LM Studio source | — | Name of the LiteLLM credential holding the LM Studio API token; required when `LMS_BASE_URL` is set |
| `MODEL_TAG` | no | `lmstudio-to-litellm` | Tag applied to managed LM Studio models; also used for matching |
| `MODEL_PREFIX` | no | *(empty)* | Prefix on managed LM Studio model names; also used for matching |
| `LLAMASWAP_BASE_URL` | no | *(unset)* | llama-swap base URL, with or without a `/v1` suffix, e.g. `http://192.168.1.50:9292`; enables the llama-swap source when set |
| `LLAMASWAP_API_TOKEN` | no | *(empty)* | Optional llama-swap API token; sent as Bearer auth on `/v1/models` and used as the `api_key` of registered models; when empty, registered models get `api_key` `no-key-required` |
| `LLAMASWAP_MODEL_TAG` | no | `llamaswap-to-litellm` | Tag applied to managed llama-swap models; also used for matching |
| `LLAMASWAP_MODEL_PREFIX` | no | *(empty)* | Prefix on managed llama-swap model names; also used for matching |
| `HTTP_TIMEOUT` | no | `60` | Seconds per HTTP request |
| `POLL_INTERVAL` | no | `300` | Seconds between cycles |
| `LOG_LEVEL` | no | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, ...) |

At least one source must be enabled (`LMS_BASE_URL` and/or `LLAMASWAP_BASE_URL`), and per source at least one of its prefix and tag must be non-empty — with both empty there is no way to identify managed models, so the service exits on startup. The two sources must not share (or prefix-overlap) their tag/prefix values, otherwise each would treat the other's models as stale and delete them; the service refuses to start on a conflict.

## Running (dev)

Builds the image locally and mounts this directory into `/app`, so edits to `main.py` are live without rebuilding:

```sh
docker compose -f docker-compose.dev.yml up -d --build
docker compose -f docker-compose.dev.yml exec lmstudio-to-litellm sh
docker compose -f docker-compose.dev.yml exec lmstudio-to-litellm python3 main.py --once   # one cycle and exit
```

## Running (prod)

Runs the published registry image; no local build, no volume mount. Set `LMSTUDIO_LITELLM_IMAGE` to your published image:

```sh
docker compose -f docker-compose.prod.yml up -d
```

## Running without compose

**With a `.env` file (day-to-day):**
```sh
curl -o .env https://raw.githubusercontent.com/davidassigbi/lmstudio-to-litellm/main/.env.example
docker run -d --name lmstudio-to-litellm --restart unless-stopped \
  --env-file .env ghcr.io/davidassigbi/lmstudio-to-litellm:latest
```

**With env vars inlined (no file at all):** only the four required vars shown; optional ones have defaults in `main.py`. Inline secrets land in your shell history, so prefer `.env` for day-to-day use:
```sh
docker run -d --name lmstudio-to-litellm --restart unless-stopped \
  -e LMS_BASE_URL=http://<windows-ip>:1234 \
  -e LITELLM_BASE_URL=http://localhost:4000 \
  -e LITELLM_MASTER_KEY=sk-... \
  -e LITELLM_CREDENTIAL_NAME=lms-token \
  ghcr.io/davidassigbi/lmstudio-to-litellm:latest
```


## Files

- `main.py` — the sync service (stdlib + `requests`)
- `Dockerfile` — `python:3.12-slim`, unprivileged user, outbound-only HTTP
- `requirements.txt` — runtime dependencies
- `docker-compose.dev.yml` / `docker-compose.prod.yml` — dev/prod compose files
