"""litellm-model-sync: keep LiteLLM model lists in sync with local model servers.

Each cycle, for every enabled source, adds missing models, deletes managed
models that disappeared from the source, and refreshes changed metadata via
PATCH /model/{id}/update.

Sources are an arbitrary list, one entry per source:
  SOURCE_N_TYPE=lmstudio|llamaswap
  SOURCE_N_BASE_URL=...   (SOURCE_1_, SOURCE_2_, ...; the list stops at the
                           first entry without a base URL)
  SOURCE_N_PREFIX / SOURCE_N_TAG / SOURCE_N_API_TOKEN / SOURCE_N_CREDENTIAL_NAME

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

LOG = logging.getLogger("litellm-model-sync")

def _require_env(name):
    value = os.environ.get(name)
    if not value:
        sys.stderr.write(f"error: missing required environment variable {name}\n")
        sys.exit(1)
    return value


LITELLM_BASE_URL = _require_env("LITELLM_BASE_URL").rstrip("/")
LITELLM_MASTER_KEY = _require_env("LITELLM_MASTER_KEY")
LITELLM_HEADERS = {"Authorization": f"Bearer {LITELLM_MASTER_KEY}"}
HTTP_TIMEOUT = int(os.environ.get("HTTP_TIMEOUT", "60"))
POLL_INTERVAL = float(os.environ.get("POLL_INTERVAL", "300"))
LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO")

DEFAULT_TAGS = {"lmstudio": "litellm-model-sync", "llamaswap": "llamaswap-to-litellm"}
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

    def __init__(self, base_url, api_token="", model_prefix="", model_tag="",
                 credential_name=""):
        super().__init__(base_url, api_token, model_prefix, model_tag)
        self.credential_name = credential_name
        if not self.credential_name:
            raise ValueError(
                "lmstudio: SOURCE_N_CREDENTIAL_NAME is required for the LM Studio "
                "source (name of the LiteLLM credential holding its API token)"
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
                "litellm_credential_name": self.credential_name,
            },
            "model_info": {self.info_key: info},
        }


class LlamaSwapTarget(SyncTarget):
    name = "llamaswap"
    info_key = "llamaswap_info"

    def __init__(self, base_url, api_token="", model_prefix="", model_tag="",
                 credential_name=""):
        super().__init__(base_url, api_token, model_prefix, model_tag)
        self.credential_name = credential_name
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
        params = {
            "model": f"openai/{source_key}",
            "api_base": self.api_base,
            "tags": [self.model_tag] if self.model_tag else [],
        }
        if self.credential_name:
            # route through the named LiteLLM credential instead of an inline key
            params["litellm_credential_name"] = self.credential_name
        else:
            params["api_key"] = self.api_token or DEFAULT_OPENAI_COMPAT_API_KEY
        return {
            "model_name": f"{self.model_prefix}{source_key}",
            "litellm_params": params,
            "model_info": {self.info_key: info},
        }


SOURCE_TYPES = {"lmstudio": LMStudioTarget, "llamaswap": LlamaSwapTarget}


def _env(name):
    return os.environ.get(name, "").strip()


def _make_target(stype, base_url, api_token, model_prefix, model_tag,
                 credential_name=""):
    """Build one target from per-source values; raises ValueError on bad config."""
    return SOURCE_TYPES[stype](
        base_url=base_url,
        api_token=api_token,
        model_prefix=model_prefix,
        model_tag=model_tag or DEFAULT_TAGS[stype],
        credential_name=credential_name,
    )


def build_targets():
    """Instantiate every configured sync source from the environment.

    New style: an arbitrary list SOURCE_1_TYPE/_BASE_URL/_PREFIX/_TAG/
    _API_TOKEN/_CREDENTIAL_NAME, SOURCE_2_*, ... — the list stops at the
    first entry without a base URL.
    """
    targets = []

    n = 1
    while True:
        base_url = _env(f"SOURCE_{n}_BASE_URL")
        if not base_url:
            break
        stype = _env(f"SOURCE_{n}_TYPE").lower()
        if stype not in SOURCE_TYPES:
            sys.stderr.write(
                f"error: SOURCE_{n}_TYPE must be one of "
                f"{', '.join(sorted(SOURCE_TYPES))} (got {stype!r})\n"
            )
            sys.exit(1)
        target = _make_target(
            stype,
            base_url,
            _env(f"SOURCE_{n}_API_TOKEN"),
            _env(f"SOURCE_{n}_PREFIX"),
            _env(f"SOURCE_{n}_TAG"),
            _env(f"SOURCE_{n}_CREDENTIAL_NAME"),
        )
        target.name = f"{stype}#{n}"
        targets.append(target)
        n += 1

    if not targets:
        sys.stderr.write(
            "error: configure at least one source — SOURCE_1_TYPE + SOURCE_1_BASE_URL "
            "(plus SOURCE_1_PREFIX or SOURCE_1_TAG)\n"
        )
        sys.exit(1)

    # sources must not share (or prefix-overlap) their identity fields,
    # or each would treat the other's models as stale and delete them
    for i, a in enumerate(targets):
        for b in targets[i + 1:]:
            ids_a = [x for x in (a.model_prefix, a.model_tag) if x]
            ids_b = [x for x in (b.model_prefix, b.model_tag) if x]
            overlaps = [
                x for x in ids_a if any(x.startswith(y) or y.startswith(x) for y in ids_b)
            ]
            if overlaps:
                sys.stderr.write(
                    f"error: sources {a.name!r} and {b.name!r} share or overlap on "
                    f"{overlaps}; use distinct prefix/tag values per source\n"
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


def update_model(db_model_id, model_name, model_info, litellm_params=None):
    body = {"model_name": model_name, "model_info": model_info}
    if litellm_params is not None:
        body["litellm_params"] = litellm_params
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


MANAGED_PARAM_KEYS = ("model", "api_base", "tags", "litellm_credential_name")


def params_drifted(target, entry, source_key):
    """True when stored litellm_params differ from what the target would
    register now, on the fields the app manages. api_key is skipped:
    LiteLLM omits it from /model/info responses so it cannot be compared."""
    stored = entry.get("litellm_params") or {}
    expected = target.add_body(source_key, {})["litellm_params"]
    return any(stored.get(key) != expected.get(key) for key in MANAGED_PARAM_KEYS)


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
            drift = params_drifted(target, entry, source_key)
            if (
                stored_info == source_models[source_key]
                and not name_drifted
                and not drift
            ):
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
                # refresh model_info[info_key], normalize the name, and push
                # litellm_params when they drifted (e.g. credential change)
                update_model(
                    db_model_id,
                    expected_name,
                    {**model_info, target.info_key: source_models[source_key]},
                    litellm_params=(
                        target.add_body(source_key, source_models[source_key])[
                            "litellm_params"
                        ]
                        if drift
                        else None
                    ),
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
        description="local model servers (LM Studio, llama-swap, ...) -> LiteLLM model sync"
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
        format="%(asctime)s %(levelname)s litellm-model-sync: %(message)s",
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
