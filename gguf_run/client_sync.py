"""Optional auto-detected and one-click client config sync (OpenCode / T3 Code)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Optional

from gguf_run.config import write_json_atomic

DEFAULT_OPENCODE_SCHEMA = "https://opencode.ai/config.json"
DEFAULT_PROVIDER_KEY = "gguf-run"
DEFAULT_PROVIDER_NAME = "GGUF-Run Local"
DEFAULT_PROVIDER_PACKAGE = "@opencode/ai/providers/openai-compatible"


def default_opencode_config_path() -> Path:
    return Path.home() / ".config" / "opencode" / "opencode.json"


def _strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments and trailing commas outside JSON strings."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escape = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] not in "\r\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    cleaned = "".join(out)
    result: list[str] = []
    in_string = False
    escape = False
    i = 0
    n = len(cleaned)
    while i < n:
        ch = cleaned[i]
        if in_string:
            result.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            result.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and cleaned[j] in " \t\r\n":
                j += 1
            if j < n and cleaned[j] in "}]":
                i += 1
                continue
        result.append(ch)
        i += 1
    return "".join(result)


def _read_json_config(target: Path) -> tuple[Optional[dict[str, Any]], str, Optional[str]]:
    """Load JSON or JSONC object config; returns (cfg, status, error_message)."""
    if not target.is_file():
        return None, "missing_file", None
    try:
        raw = target.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        return None, "read_error", str(exc)
    if not raw.strip():
        return None, "missing_file", None
    try:
        loaded = json.loads(raw)
    except json.JSONDecodeError as strict_exc:
        try:
            loaded = json.loads(_strip_jsonc(raw))
        except json.JSONDecodeError:
            return None, "invalid_json", str(strict_exc)
    if not isinstance(loaded, dict):
        return None, "invalid_config", "root is not a JSON object"
    return loaded, "ok", None


def _provider_containers(cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    containers: list[tuple[str, dict[str, Any]]] = []
    for key in ("providers", "provider"):
        val = cfg.get(key)
        if isinstance(val, dict):
            containers.append((key, val))
    return containers


def _provider_options(prov_val: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    for key in ("settings", "options"):
        val = prov_val.get(key)
        if isinstance(val, dict):
            return val, key
    return None, None


def _find_alias_providers(
    cfg: dict[str, Any], alias: str
) -> list[tuple[str, str, dict[str, Any], dict[str, Any]]]:
    matches: list[tuple[str, str, dict[str, Any], dict[str, Any]]] = []
    for container_key, providers in _provider_containers(cfg):
        for prov_key, prov_val in providers.items():
            if not isinstance(prov_val, dict):
                continue
            models = prov_val.get("models")
            if not isinstance(models, dict):
                continue
            entry = models.get(alias)
            if isinstance(entry, dict):
                matches.append((container_key, prov_key, prov_val, entry))
    return matches


def get_opencode_integration_status(
    alias: str = "local-model",
    config_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Inspect whether OpenCode has a reusable local-model provider configured."""
    target = config_path or default_opencode_config_path()
    result: dict[str, Any] = {
        "installed": False,
        "config_exists": target.is_file(),
        "config_path": str(target),
        "provider_key": None,
        "base_url": None,
        "model_name": None,
        "status": "missing_file",
        "error": None,
        "schema": None,
        "duplicate_matches": False,
    }
    if not result["config_exists"]:
        return result
    cfg, status, err = _read_json_config(target)
    if cfg is None:
        result["status"] = status
        result["error"] = err
        return result
    containers = _provider_containers(cfg)
    if not containers:
        result["status"] = "unsupported_schema"
        result["error"] = "no 'providers' or 'provider' object found"
        return result
    matches = _find_alias_providers(cfg, alias)
    result["schema"] = matches[0][0] if matches else containers[0][0]
    if not matches:
        result["status"] = "alias_not_found"
        return result
    _container_key, prov_key, prov_val, entry = matches[0]
    settings, _settings_key = _provider_options(prov_val)
    settings = settings or {}
    result.update(
        installed=True,
        status="ok",
        provider_key=prov_key,
        base_url=settings.get("baseURL"),
        model_name=entry.get("name"),
        duplicate_matches=len(matches) > 1,
    )
    return result


def _reload_opencode_client_detail() -> tuple[bool, str]:
    opencode_bin = shutil.which("opencode")
    if not opencode_bin:
        return False, "opencode CLI not found on PATH"
    try:
        proc = subprocess.run(
            [opencode_bin, "reload"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
        )
        if proc.returncode == 0:
            return True, "ok"
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        suffix = f": {detail[0][:160]}" if detail else ""
        return False, f"opencode reload exited {proc.returncode}{suffix}"
    except subprocess.TimeoutExpired as exc:
        partial = ""
        for stream in (exc.stdout, exc.stderr):
            if stream:
                text = stream.decode("utf-8", errors="replace") if isinstance(stream, bytes) else str(stream)
                lines = text.strip().splitlines()
                if lines:
                    partial = f" ({lines[0][:160]})"
                    break
        return False, f"opencode reload timed out{partial}"
    except OSError as exc:
        return False, f"opencode reload failed: {exc}"


def _reload_opencode_client() -> bool:
    ok, _detail = _reload_opencode_client_detail()
    return ok


def _reload_suffix(reloaded: bool, detail: str) -> str:
    if reloaded:
        return " + opencode reload"
    if detail == "opencode CLI not found on PATH":
        return " (opencode CLI not found; reload skipped)"
    return f" (opencode reload failed: {detail})"


def _update_alias_entry(
    prov_val: dict[str, Any],
    entry: dict[str, Any],
    *,
    alias: str,
    base_url: Optional[str],
    ctx: int,
    model_name: str,
    set_base_url: bool,
    schema_container: str = "providers",
) -> None:
    if set_base_url and base_url:
        settings, settings_key = _provider_options(prov_val)
        if settings is None:
            settings_key = "options" if schema_container == "provider" else "settings"
            settings = {}
            prov_val[settings_key] = settings
        settings["baseURL"] = base_url
        if not settings.get("apiKey"):
            settings["apiKey"] = "local-no-key"
    entry["modelID"] = alias
    entry["name"] = f"{model_name} (local)"
    limit = entry.get("limit")
    if not isinstance(limit, dict):
        limit = {"context": ctx, "output": 4096}
        entry["limit"] = limit
    else:
        limit["context"] = ctx


def _backup_config(target: Path) -> str:
    try:
        shutil.copy2(target, target.with_suffix(target.suffix + ".bak"))
        return ""
    except OSError as exc:
        return f"; backup failed: {exc}"


def install_opencode_integration(
    *,
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx: int = 16384,
    alias: str = "local-model",
    model_name: str = "GGUF-Run Local Model",
    provider_key: str = DEFAULT_PROVIDER_KEY,
    config_path: Optional[Path] = None,
    reload_client: bool = True,
) -> tuple[bool, str]:
    """Install or update a single reusable OpenCode/T3 local provider entry.

    Adds one OpenAI-compatible provider entry pointing at http://{host}:{port}/v1
    with one reusable model slot (`alias`). Every model loaded in GGUF-Run
    automatically updates this single slot so T3 Code / OpenCode can use it
    without adding per-model entries.
    """
    target = config_path or default_opencode_config_path()
    base_url = f"http://{host}:{port}/v1"
    existed = target.is_file()

    cfg: dict[str, Any]
    if existed:
        loaded, status, err = _read_json_config(target)
        if loaded is None:
            return False, f"could not parse {target}: {err or status}"
        cfg = loaded
    else:
        cfg = {"$schema": DEFAULT_OPENCODE_SCHEMA, "providers": {}}
    original = copy.deepcopy(cfg)

    containers = _provider_containers(cfg)
    matches = _find_alias_providers(cfg, alias)
    if matches:
        active_key = matches[0][1]
        for container_key, _prov_key, prov_val, entry in matches:
            _update_alias_entry(
                prov_val,
                entry,
                alias=alias,
                base_url=base_url,
                ctx=ctx,
                model_name=model_name,
                set_base_url=True,
                schema_container=container_key,
            )
        action_word = "updated"
    else:
        if containers:
            _container_key, providers = containers[0]
        else:
            providers = {}
            cfg["providers"] = providers
        existing_prov = providers.get(provider_key)
        entry_payload = {
            "modelID": alias,
            "name": f"{model_name} (local)",
            "capabilities": {
                "tools": True,
                "input": ["text"],
                "output": ["text"],
            },
            "compatibility": {
                "reasoningField": "reasoning_content",
                "maxTokensField": "max_tokens",
                "streamUsage": False,
            },
            "limit": {
                "context": ctx,
                "output": 4096,
            },
        }
        if isinstance(existing_prov, dict):
            prov_val = existing_prov
            models = prov_val.get("models")
            if not isinstance(models, dict):
                models = {}
                prov_val["models"] = models
            models[alias] = entry_payload
            settings, settings_key = _provider_options(prov_val)
            if settings is None:
                settings_key = "options" if _container_key == "provider" else "settings"
                settings = {}
                prov_val[settings_key] = settings
            settings["baseURL"] = base_url
            if not settings.get("apiKey"):
                settings["apiKey"] = "local-no-key"
        else:
            settings_slot = "options" if _container_key == "provider" else "settings"
            providers[provider_key] = {
                "name": DEFAULT_PROVIDER_NAME,
                "package": DEFAULT_PROVIDER_PACKAGE,
                settings_slot: {
                    "baseURL": base_url,
                    "apiKey": "local-no-key",
                },
                "models": {alias: entry_payload},
            }
        active_key = provider_key
        action_word = "installed"

    if cfg == original:
        return True, f"OpenCode provider '{active_key}' (model '{alias}' -> {base_url}) already up to date"

    backup_warning = _backup_config(target) if existed else ""
    try:
        write_json_atomic(target, cfg)
    except OSError as exc:
        return False, f"failed to write {target}: {exc}"

    if reload_client:
        reloaded, detail = _reload_opencode_client_detail()
        suffix = _reload_suffix(reloaded, detail)
    else:
        suffix = ""
    return (
        True,
        f"{action_word} OpenCode provider '{active_key}' (model '{alias}' -> {base_url}){suffix}{backup_warning}",
    )


def sync_opencode_config(
    model_name: str,
    ctx: int,
    alias: str = "local-model",
    *,
    host: Optional[str] = None,
    port: Optional[int] = None,
    config_path: Optional[Path] = None,
    reload_client: bool = True,
) -> tuple[bool, str]:
    """Update OpenCode's reusable local model entry (UTF-8, no BOM) if present.

    Returns (updated, message).
    """
    target = config_path or default_opencode_config_path()
    if not target.is_file():
        return False, "opencode.json not found (run --setup-opencode to install)"

    loaded, status, err = _read_json_config(target)
    if loaded is None:
        return False, f"could not parse opencode.json: {err or status}"
    cfg = loaded

    containers = _provider_containers(cfg)
    matches = _find_alias_providers(cfg, alias)
    if not matches:
        if not containers:
            return False, "no providers/provider block in opencode.json (skipped)"
        return False, f"no model alias '{alias}' found in opencode.json (run --setup-opencode)"

    original = copy.deepcopy(cfg)
    has_endpoint = bool(host and port)
    base_url = f"http://{host}:{port}/v1" if has_endpoint else None
    for container_key, _prov_key, prov_val, entry in matches:
        _update_alias_entry(
            prov_val,
            entry,
            alias=alias,
            base_url=base_url,
            schema_container=container_key,
            ctx=ctx,
            model_name=model_name,
            set_base_url=has_endpoint,
        )

    if cfg == original:
        return True, f"synced {target.name} (already up to date)"

    backup_warning = _backup_config(target)
    try:
        write_json_atomic(target, cfg)
    except OSError as exc:
        return False, f"failed to write opencode.json: {exc}"

    if reload_client:
        reloaded, detail = _reload_opencode_client_detail()
        suffix = _reload_suffix(reloaded, detail)
    else:
        suffix = ""
    return True, f"synced {target.name}{suffix}{backup_warning}"
