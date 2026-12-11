# litellm-model-sync

Keeps LiteLLM model lists in sync with local model servers — currently LM Studio and llama-swap, an arbitrary number of each. A single-file Python service that runs as a Docker container, polls the configured sources' APIs and the LiteLLM management API, and reconciles the two.

Sources are configured as a list: `SOURCE_1_TYPE` + `SOURCE_1_BASE_URL` + `SOURCE_1_PREFIX`/`SOURCE_1_TAG`/…, then `SOURCE_2_*`, and so on.

## What it does each cycle

For every **enabled source**:

1. Reads the source's model list — `GET {base}/api/v1/models` for LM Studio sources (only entries with `"type": "llm"`), or `GET {base}/v1/models` for llama-swap sources (all callable models; entries of type `peer` and ids containing `*` are skipped).
2. Reads `GET /model/info` from LiteLLM and keeps only managed entries — those whose `model_name` starts with the source's prefix (`SOURCE_N_PREFIX`), or that carry the source's tag (`SOURCE_N_TAG`). The source model key is stored in each entry's `litellm_params.model` (llama-swap models are registered as `openai/<id>` with `api_base` pointing at the llama-swap instance).
3. Adds models present in the source but missing in LiteLLM (`POST /model/new`).
4. Deletes managed models no longer present in the source (`POST /model/delete`).
5. Refreshes changed entries via `PATCH /model/{id}/update`: the full source model info is stored under `model_info.lmstudio_info` / `model_info.llamaswap_info`, and `model_name` is reset to `{prefix}{key}` if it has drifted (e.g. after a prefix change). Volatile fields (`status`, and llama-swap's per-request `created` timestamp) are excluded so idle servers don't cause constant updates.

Safety rule: if a source cannot be read, that source's whole cycle is skipped and nothing is ever deleted.

By default it runs forever, one cycle every `POLL_INTERVAL` seconds; pass `--once` to run a single cycle and exit (for testing).

To remove **all** managed models (across all enabled sources) in one shot — even those still present in the sources — run `python3 main.py --once --delete-all`. Without `--yes` it only lists the targets and deletes nothing; with `--yes` it deletes them.

## Configuration

All configuration is via environment variables. Copy `.env.example` to `.env` in this directory and fill in real values — or fetch the example straight from GitHub:

```sh
curl -o .env https://raw.githubusercontent.com/davidassigbi/litellm-model-sync/main/.env.example
```

`.env` is gitignored (chmod 600) and never committed or baked into the image. Docker Compose reads it automatically, and standalone runs use `--env-file .env`.

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `LITELLM_BASE_URL` | yes | — | LiteLLM proxy base URL, e.g. `http://localhost:4000` |
| `LITELLM_MASTER_KEY` | yes | — | Master key for the management endpoints (`/model/new`, `/model/info`, `/model/delete`) |
| `SOURCE_N_TYPE` | yes (per source) | — | Source kind: `lmstudio` or `llamaswap` |
| `SOURCE_N_BASE_URL` | yes (per source) | — | Server base URL; the source list stops at the first entry without a base URL |
| `SOURCE_N_PREFIX` | no | *(empty)* | Prefix on managed model names; also used for matching |
| `SOURCE_N_TAG` | no | `<type>-to-litellm` | Tag applied to managed models; also used for matching |
| `SOURCE_N_API_TOKEN` | no | *(empty)* | Optional server auth token; for llama-swap sources also used as the `api_key` of registered models (empty → `no-key-required`) |
| `SOURCE_N_CREDENTIAL_NAME` | lmstudio, llamaswap | — | LiteLLM credential name for this source; required for `lmstudio`, optional for `llamaswap` (registers models with `litellm_credential_name` instead of an inline api_key) |
| `HTTP_TIMEOUT` | no | `60` | Seconds per HTTP request |
| `POLL_INTERVAL` | no | `300` | Seconds between cycles |
| `LOG_LEVEL` | no | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, ...) |

At least one source must be configured, and per source at least one of its prefix and tag must be non-empty — with both empty there is no way to identify managed models, so the service exits on startup. Sources must not share (or prefix-overlap) their tag/prefix values, otherwise each would treat the other's models as stale and delete them; the service refuses to start on a conflict (this includes two sources of the same type falling back to the same default tag — give them explicit tags).

## Running (dev)

Builds the image locally and mounts this directory into `/app`, so edits to `main.py` are live without rebuilding:

```sh
docker compose -f docker-compose.dev.yml up -d --build
docker compose -f docker-compose.dev.yml exec litellm-model-sync sh
docker compose -f docker-compose.dev.yml exec litellm-model-sync python3 main.py --once   # one cycle and exit
```

## Running (prod)

Runs the published registry image; no local build, no volume mount. Set `LITELLM_MODEL_SYNC_IMAGE` to your published image:

```sh
docker compose -f docker-compose.prod.yml up -d
```

## Running without compose

**With a `.env` file (day-to-day):**
```sh
curl -o .env https://raw.githubusercontent.com/davidassigbi/litellm-model-sync/main/.env.example
docker run -d --name litellm-model-sync --restart unless-stopped \
  --env-file .env ghcr.io/davidassigbi/litellm-model-sync:latest
```

**With env vars inlined (no file at all):** only the required vars shown; optional ones have defaults in `main.py`. Inline secrets land in your shell history, so prefer `.env` for day-to-day use:
```sh
docker run -d --name litellm-model-sync --restart unless-stopped \
  -e SOURCE_1_TYPE=llamaswap \
  -e SOURCE_1_BASE_URL=http://<llamaswap-host>:9292 \
  -e SOURCE_1_PREFIX=lt-ls/ \
  -e LITELLM_BASE_URL=http://localhost:4000 \
  -e LITELLM_MASTER_KEY=sk-... \
  ghcr.io/davidassigbi/litellm-model-sync:latest
```


## Releases

Releases are automated with [semantic-release](https://github.com/semantic-release/semantic-release). Every push to `main` analyzes the new conventional commits; if any warrant a release it bumps the version, pushes the `vX.Y.Z` tag and publishes a GitHub Release with changelog:

| Commit prefix | Bump |
| --- | --- |
| `fix:` | patch — 0.1.x |
| `feat:` | minor — 0.x.0 |
| `feat!:` or `BREAKING CHANGE:` footer | major — x.0.0 |
| anything else (`chore:`, `docs:`, `ci:`…) | no release |

The same workflow then builds the image, publishing `X.Y.Z` and `X.Y` on ghcr.io and moves `latest`. Pushes to `main` alone build an immutable `sha-<short>` tag and never move `latest`. Pin production deployments to the exact version:

```yaml
image: ghcr.io/davidassigbi/litellm-model-sync:0.1.1
```

## Files

- `main.py` — the sync service (stdlib + `requests`)
- `Dockerfile` — `python:3.12-alpine`, unprivileged user, outbound-only HTTP
- `requirements.txt` — runtime dependencies
- `docker-compose.dev.yml` / `docker-compose.prod.yml` — dev/prod compose files
