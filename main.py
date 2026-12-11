"""lmstudio-to-litellm: keep LiteLLM model lists in sync with local model servers.

Each cycle, for every enabled source, adds missing models, deletes managed
models that disappeared from the source, and refreshes changed metadata via
PATCH /model/{id}/update.

Enabled sources:
- LM Studio    (set LMS_BASE_URL)       — native API, GET /api/v1/models
- llama-swap  (set LLAMASWAP_BASE_URL)  — OpenAI API, GET /v1/models

Safety rule: if a source cannot be read (or returns an empty list), that
source's whole cycle is skipped and nothing is ever deleted.

Pass --delete-all (with --once) to remove every managed model in one shot;
without --yes it only lists the targets and deletes nothing.
"""

import argparse
import json
import logging
import os
import sys
import time

import requests

LOG = logging.getLogger("lmstudio-to-litellm")

def _require_env(name):
    value = os.environ.get(name)
    if not value:
        sys.stderr.write(f"error: missing required environment variable {name}\n")
        sys.exit(1)
    return value


LITELLM_BASE_URL = _require_env("LITELLM_BASE_URL").rstrip("/")
LITELLM_MASTER_KEY = _require_env("LITELLM_MASTER_KEY")
LITELLM_HEADERS = {"Authorization": f"Bearer {LITELLM_MASTER_KEY}"}
LITELLM_CREDENTIAL_NAME = os.environ.get("LITELLM_CREDENTIAL_NAME", "")
HTTP_TIMEOUT = int(os.environ.get("HTTP_TIMEOUT", "60"))
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "300"))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")

DEFAULT_LMS_TAG = "lmstudio-to-litellm"
DEFAULT_LLAMASWAP_TAG = "llamaswap-to-litellm"
# placeholder api_key for OpenAI-compatible servers that need no auth
# (same convention as the local-proxy entries in the litellm config)
DEFAULT_OPENAI_COMPAT_API_KEY = "no-key-required"


def http_json(method, url, headers=None, body=None):
    """Perform an HTTP request; return (status_code, parsed_json_or_text)."""
    resp = requests.request(
        method,
        url,
        headers=headers,
        json=body,
        timeout=HTTP_TIMEOUT,
    )
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, resp.text


class SyncTarget:
    """One upstream model source plus its identity inside LiteLLM.

    Managed entries are recognised by the entry's model_name starting with
    ``model_prefix`` or by carrying ``model_tag`` in litellm_params.tags.
    Two sources must not share prefix/tag values, otherwise each would treat
    the other's models as stale and delete them (enforced in build_targets).
    """

    name = "source"
    info_key = "source_info"  # model_info field holding the last-seen source payload

    def __init__(self, base_url, api_token="", model_prefix="", model_tag=""):
        self.base_url = base_url.rstrip("/")
        self.api_token = api_token
        self.model_prefix = model_prefix
        self.model_tag = model_tag
        self.headers = {"Authorization": f"Bearer {api_token}"} if api_token else None
        if not model_prefix and not model_tag:
            raise ValueError(
                f"{self.name}: set a model prefix or tag so managed models can be identified"
            )

    # --- source side -------------------------------------------------------

    def fetch(self):
        """Return {source_key: info} for the models currently on the source."""
        raise NotImplementedError

    # --- litellm side ------------------------------------------------------

    def litellm_model_id(self, source_key):
        """Value stored in litellm_params.model for a source model."""
        raise NotImplementedError

    def source_key_of(self, litellm_model):
        """Inverse of litellm_model_id(): managed entry -> source model key."""
        raise NotImplementedError

    def add_body(self, source_key, info):
        """Body for POST /model/new creating one managed entry."""
        raise NotImplementedError

    def managed_models(self):
        """Map source_key -> full LiteLLM /model/info entry, for entries we manage."""
        status, payload = http_json(
            "GET", LITELLM_BASE_URL + "/model/info", headers=LITELLM_HEADERS
        )
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"LiteLLM /model/info returned HTTP {status}")

        managed = {}
        for entry in payload.get("data", []):
            litellm_params = entry.get("litellm_params", {})
            model_name = str(entry.get("model_name", ""))
            is_prefix_match = bool(self.model_prefix) and model_name.startswith(
                self.model_prefix
            )
            is_tag_match = (
                bool(self.model_tag)
                and self.model_tag in (litellm_params.get("tags") or [])
            )
            if not (is_prefix_match or is_tag_match):
                continue
            litellm_model = litellm_params.get("model")
            if not litellm_model:
                LOG.warning(
                    "[%s] managed entry without litellm_params.model; skipping: %s",
                    self.name,
                    entry.get("model_name"),
                )
                continue
            managed[self.source_key_of(litellm_model)] = entry
        return managed


class LMStudioTarget(SyncTarget):
    name = "lmstudio"
    info_key = "lmstudio_info"

    def __init__(self, base_url, api_token="", model_prefix="", model_tag=""):
        super().__init__(base_url, api_token, model_prefix, model_tag)
        if not LITELLM_CREDENTIAL_NAME:
            raise ValueError(
                "lmstudio: LITELLM_CREDENTIAL_NAME is required for the LM Studio source"
            )

    def fetch(self):
        """Return the LLM models currently in LM Studio as {key: info}."""
        status, payload = http_json(
            "GET", self.base_url + "/api/v1/models", headers=self.headers
        )
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"LM Studio /api/v1/models returned HTTP {status}")
        if not isinstance(payload.get("models"), list):
            raise RuntimeError(
                "unexpected LM Studio /api/v1/models response: expected {'models': [...]}"
            )
        models = {v["key"]: v for v in payload["models"] if v["type"] == "llm"}
        loaded_model_instances = {}
        # instances of a loaded model are callable by an id that may differ from the model key;
        # register each instance under its own id so it is callable from the API
        for info in models.values():
            for inst in info.get("loaded_instances", []):
                loaded_model_instances[inst["id"]] = info
        return {**models, **loaded_model_instances}

    def litellm_model_id(self, source_key):
        return source_key

    def source_key_of(self, litellm_model):
        return litellm_model

    def add_body(self, source_key, info):
        return {
            "model_name": f"{self.model_prefix}{source_key}",
            "litellm_params": {
                "model": source_key,
                "custom_llm_provider": "lm_studio",
                "tags": [self.model_tag] if self.model_tag else [],
                "litellm_credential_name": LITELLM_CREDENTIAL_NAME,
            },
            "model_info": {self.info_key: info},
        }


class LlamaSwapTarget(SyncTarget):
    name = "llamaswap"
    info_key = "llamaswap_info"

    def __init__(self, base_url, api_token="", model_prefix="", model_tag=""):
        super().__init__(base_url, api_token, model_prefix, model_tag)
        # accept a base URL with or without the /v1 suffix
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[: -len("/v1")]
        self.api_base = self.base_url + "/v1"

    def fetch(self):
        """Return the callable models on llama-swap as {model_id: info}.

        Filters:
        - ids containing "*" are skipped (litellm treats "*" in model names
          as a wildcard pattern — registering one would create a wildcard);
        - entries of type "peer" are skipped (remote llama-swap instances are
          synced by their own sync job).
        The volatile "status" field (loaded/unloaded) is stripped so cycles do
        not PATCH on every load/unload event.
        """
        status, payload = http_json(
            "GET", self.api_base + "/models", headers=self.headers
        )
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"llama-swap /v1/models returned HTTP {status}")
        if not isinstance(payload.get("data"), list):
            raise RuntimeError(
                "unexpected llama-swap /v1/models response: expected {'data': [...]}"
            )
        models = {}
        for entry in payload["data"]:
            model_id = entry.get("id")
            if not model_id:
                continue
            if "*" in model_id:
                LOG.info("[%s] skipping wildcard model id %r", self.name, model_id)
                continue
            entry_type = ((entry.get("meta") or {}).get("llamaswap") or {}).get("type")
            if entry_type == "peer":
                LOG.info("[%s] skipping peer model %r", self.name, model_id)
                continue
            # strip volatile fields: "status" flips loaded/unloaded constantly and
            # llama-swap stamps "created" with the current time on every /v1/models
            # call — comparing them would PATCH every managed model on every cycle
            volatile = ("status", "created")
            models[model_id] = {k: v for k, v in entry.items() if k not in volatile}
        return models

    def litellm_model_id(self, source_key):
        return f"openai/{source_key}"

    def source_key_of(self, litellm_model):
        prefix = "openai/"
        return (
            litellm_model[len(prefix):]
            if litellm_model.startswith(prefix)
            else litellm_model
        )

    def add_body(self, source_key, info):
        return {
            "model_name": f"{self.model_prefix}{source_key}",
            "litellm_params": {
                "model": f"openai/{source_key}",
                "api_base": self.api_base,
                "api_key": self.api_token or DEFAULT_OPENAI_COMPAT_API_KEY,
                "tags": [self.model_tag] if self.model_tag else [],
            },
            "model_info": {self.info_key: info},
        }


def build_targets():
    """Instantiate every enabled sync source from the environment."""
    targets = []

    lms_base = os.environ.get("LMS_BASE_URL", "").strip()
    if lms_base:
        targets.append(
            LMStudioTarget(
                base_url=lms_base,
                api_token=os.environ.get("LMS_API_TOKEN", ""),
                model_prefix=os.environ.get("MODEL_PREFIX", ""),
                model_tag=os.environ.get("MODEL_TAG", DEFAULT_LMS_TAG),
            )
        )

    ls_base = os.environ.get("LLAMASWAP_BASE_URL", "").strip()
    if ls_base:
        targets.append(
            LlamaSwapTarget(
                base_url=ls_base,
                api_token=os.environ.get("LLAMASWAP_API_TOKEN", ""),
                model_prefix=os.environ.get("LLAMASWAP_MODEL_PREFIX", ""),
                model_tag=os.environ.get("LLAMASWAP_MODEL_TAG", DEFAULT_LLAMASWAP_TAG),
            )
        )

    if not targets:
        sys.stderr.write(
            "error: set LMS_BASE_URL and/or LLAMASWAP_BASE_URL so at least one source is synced\n"
        )
        sys.exit(1)

    # two sources must not share (or prefix-overlap) their identity fields,
    # or each would treat the other's models as stale and delete them
    if len(targets) == 2:
        a, b = targets
        ids_a = [x for x in (a.model_prefix, a.model_tag) if x]
        ids_b = [x for x in (b.model_prefix, b.model_tag) if x]
        conflict = any(x.startswith(y) or y.startswith(x) for x in ids_a for y in ids_b)
        if conflict:
            sys.stderr.write(
                "error: the lmstudio and llamaswap sources share a prefix/tag; "
                "use distinct MODEL_PREFIX/MODEL_TAG and "
                "LLAMASWAP_MODEL_PREFIX/LLAMASWAP_MODEL_TAG values\n"
            )
            sys.exit(1)

    return targets


def add_model(target, source_key, info):
    model_name = f"{target.model_prefix}{source_key}"
    status, payload = http_json(
        "POST",
        LITELLM_BASE_URL + "/model/new",
        headers=LITELLM_HEADERS,
        body=target.add_body(source_key, info),
    )
    if status in (200, 201):
        LOG.info("[%s] added %s (HTTP %d)", target.name, model_name, status)
    elif status == 409:
        LOG.info("[%s] %s already exists; treating as success", target.name, source_key)
    else:
        detail = payload if isinstance(payload, str) else json.dumps(payload)
        raise RuntimeError(f"POST /model/new failed (HTTP {status}): {detail}")


def delete_model(db_model_id):
    status, payload = http_json(
        "POST",
        LITELLM_BASE_URL + "/model/delete",
        headers=LITELLM_HEADERS,
        body={"id": db_model_id},
    )
    if status in (200, 201):
        LOG.info("deleted stale model %s (HTTP %d)", db_model_id, status)
    else:
        detail = payload if isinstance(payload, str) else json.dumps(payload)
        raise RuntimeError(f"POST /model/delete failed (HTTP {status}): {detail}")


def update_model(db_model_id, model_name, model_info):
    body = {"model_name": model_name, "model_info": model_info}
    status, payload = http_json(
        "PATCH",
        f"{LITELLM_BASE_URL}/model/{db_model_id}/update",
        headers=LITELLM_HEADERS,
        body=body,
    )
    if status in (200, 201):
        LOG.info("updated %s (%s)", model_name, db_model_id)
    else:
        detail = payload if isinstance(payload, str) else json.dumps(payload)
        raise RuntimeError(f"PATCH /model/update failed (HTTP {status}): {detail}")


def run_cycle(target):
    try:
        source_models = target.fetch()
    except Exception as exc:
        LOG.warning(
            "[%s] source read failed (%s); skipping cycle, no deletions",
            target.name,
            exc,
        )
        return

    if not source_models:
        LOG.warning(
            "[%s] returned an empty model list; skipping cycle (no deletions)",
            target.name,
        )
        return

    try:
        managed = target.managed_models()
    except Exception as exc:
        LOG.warning("[%s] LiteLLM model list read failed (%s); skipping cycle", target.name, exc)
        return

    to_add = sorted(k for k in source_models if k not in managed)
    to_delete = []
    for key, entry in managed.items():
        if key in source_models:
            continue
        db_model_id = (entry.get("model_info") or {}).get("id")
        if not db_model_id:
            LOG.warning(
                "[%s] managed entry without model_info.id; skipping delete: %s",
                target.name,
                entry.get("model_name"),
            )
            continue
        to_delete.append(db_model_id)

    try:
        for source_key in to_add:
            try:
                add_model(target, source_key, source_models[source_key])
            except Exception as exc:
                LOG.error("[%s] failed to add %r: %s", target.name, source_key, exc)

        for db_model_id in to_delete:
            try:
                delete_model(db_model_id)
            except Exception as exc:
                LOG.error("[%s] failed to delete %r: %s", target.name, db_model_id, exc)

        for source_key, entry in managed.items():
            if source_key not in source_models:
                continue
            model_info = entry.get("model_info") or {}
            stored_info = model_info.get(target.info_key, {})
            expected_name = f"{target.model_prefix}{source_key}"
            name_drifted = entry.get("model_name") != expected_name
            if stored_info == source_models[source_key] and not name_drifted:
                continue
            db_model_id = model_info.get("id")
            if not db_model_id:
                LOG.warning(
                    "[%s] managed entry without model_info.id; skipping update: %s",
                    target.name,
                    entry.get("model_name"),
                )
                continue
            try:
                # refresh model_info[info_key] and normalize the name
                update_model(
                    db_model_id,
                    expected_name,
                    {**model_info, target.info_key: source_models[source_key]},
                )
            except Exception as exc:
                LOG.error("[%s] failed to update %r: %s", target.name, source_key, exc)
    except Exception as exc:
        LOG.error(
            "[%s] cycle aborted unexpectedly (%s); no further changes this cycle",
            target.name,
            exc,
        )


def delete_all_managed(targets, confirm):
    """Remove every managed model from LiteLLM. Returns the number deleted."""
    deleted = 0
    total = 0
    for target in targets:
        try:
            managed = target.managed_models()
        except Exception as exc:
            LOG.error(
                "[%s] could not read LiteLLM model list (%s); nothing deleted",
                target.name,
                exc,
            )
            continue

        targets_list = []
        for key, entry in sorted(managed.items()):
            db_model_id = (entry.get("model_info") or {}).get("id")
            if not db_model_id:
                LOG.warning(
                    "[%s] managed entry without model_info.id; skipping delete: %s",
                    target.name,
                    entry.get("model_name"),
                )
                continue
            targets_list.append((key, db_model_id))

        total += len(targets_list)
        if not confirm:
            for key, _ in targets_list:
                LOG.info("[%s] would delete managed model %r", target.name, key)
            continue

        for key, db_model_id in targets_list:
            try:
                delete_model(db_model_id)
                deleted += 1
            except Exception as exc:
                LOG.error("[%s] failed to delete %r: %s", target.name, key, exc)

    if not confirm:
        LOG.error("no models deleted (%d target(s)); pass --yes to confirm", total)
    else:
        LOG.info("deleted %d of %d managed model(s)", deleted, total)
    return deleted


def main():
    parser = argparse.ArgumentParser(
        description="LM Studio / llama-swap -> LiteLLM model sync"
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="run a single reconciliation cycle and exit (for testing)",
    )
    parser.add_argument(
        "--delete-all",
        action="store_true",
        help="remove every managed model from LiteLLM in one shot; requires --once",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="confirm the destructive action (without it, --delete-all only lists targets)",
    )
    parsed = parser.parse_args()

    if parsed.delete_all and not parsed.once:
        parser.error("--delete-all requires --once")

    logging.basicConfig(
        stream=sys.stdout,
        level=LOG_LEVEL,
        format="%(asctime)s %(levelname)s lmstudio-to-litellm: %(message)s",
    )

    targets = build_targets()

    if parsed.delete_all:
        LOG.info(
            "delete-all requested; sources: %s",
            ", ".join(
                f"{t.name}(tag={t.model_tag!r}, prefix={t.model_prefix!r})" for t in targets
            ),
        )
        delete_all_managed(targets, parsed.yes)
        sys.exit(0 if parsed.yes else 1)

    mode = "single cycle" if parsed.once else f"poll every {POLL_INTERVAL:.0f}s"
    LOG.info(
        "starting sync (%s); sources: %s",
        mode,
        ", ".join(t.name for t in targets),
    )

    while True:
        for target in targets:
            run_cycle(target)
        if parsed.once:
            break
        time.sleep(POLL_INTERVAL)


if __name__ == "__main__":
    main()
