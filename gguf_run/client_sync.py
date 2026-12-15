"""Optional auto-detected and one-click client config sync (OpenCode / T3 Code)."""

from __future__ import annotations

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


def _find_alias_provider(cfg: dict[str, Any], alias: str) -> Optional[tuple[str, dict[str, Any], dict[str, Any]]]:
    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        return None
    for prov_key, prov_val in providers.items():
        if not isinstance(prov_val, dict):
            continue
        models = prov_val.get("models")
        if not isinstance(models, dict):
            continue
        entry = models.get(alias)
        if isinstance(entry, dict):
            return prov_key, prov_val, entry
    return None


def get_opencode_integration_status(
    alias: str = "local-model",
    config_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Inspect whether OpenCode has a reusable local-model provider configured."""
    target = config_path or default_opencode_config_path()
    if not target.is_file():
        return {
            "installed": False,
            "config_exists": False,
            "config_path": str(target),
            "provider_key": None,
            "base_url": None,
            "model_name": None,
        }
    try:
        cfg = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {
            "installed": False,
            "config_exists": True,
            "config_path": str(target),
            "provider_key": None,
            "base_url": None,
            "model_name": None,
        }
    if not isinstance(cfg, dict):
        return {
            "installed": False,
            "config_exists": True,
            "config_path": str(target),
            "provider_key": None,
            "base_url": None,
            "model_name": None,
        }
    hit = _find_alias_provider(cfg, alias)
    if hit is None:
        return {
            "installed": False,
            "config_exists": True,
            "config_path": str(target),
            "provider_key": None,
            "base_url": None,
            "model_name": None,
        }
    prov_key, prov_val, entry = hit
    settings = prov_val.get("settings") if isinstance(prov_val.get("settings"), dict) else {}
    return {
        "installed": True,
        "config_exists": True,
        "config_path": str(target),
        "provider_key": prov_key,
        "base_url": settings.get("baseURL"),
        "model_name": entry.get("name"),
    }


def _reload_opencode_client() -> bool:
    opencode_bin = shutil.which("opencode")
    if not opencode_bin:
        return False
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
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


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

    cfg: dict[str, Any]
    if target.is_file():
        try:
            loaded = json.loads(target.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as exc:
            return False, f"could not parse {target}: {exc}"
        if not isinstance(loaded, dict):
            return False, f"{target} root is not a JSON object"
        cfg = loaded
        try:
            shutil.copy2(target, target.with_suffix(target.suffix + ".bak"))
        except OSError:
            pass
    else:
        cfg = {"$schema": DEFAULT_OPENCODE_SCHEMA, "providers": {}}

    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        providers = {}
        cfg["providers"] = providers

    existing = _find_alias_provider(cfg, alias)
    if existing is not None:
        existing_key, prov_val, entry = existing
        settings = prov_val.get("settings")
        if not isinstance(settings, dict):
            settings = {}
            prov_val["settings"] = settings
        settings["baseURL"] = base_url
        if not settings.get("apiKey"):
            settings["apiKey"] = "local-no-key"
        entry["modelID"] = alias
        if not entry.get("name"):
            entry["name"] = f"{model_name} (local)"
        limit = entry.get("limit")
        if not isinstance(limit, dict):
            limit = {"context": ctx, "output": 4096}
            entry["limit"] = limit
        else:
            limit["context"] = ctx
        active_key = existing_key
        action_word = "updated"
    else:
        providers[provider_key] = {
            "name": DEFAULT_PROVIDER_NAME,
            "package": DEFAULT_PROVIDER_PACKAGE,
            "settings": {
                "baseURL": base_url,
                "apiKey": "local-no-key",
            },
            "models": {
                alias: {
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
            },
        }
        active_key = provider_key
        action_word = "installed"

    try:
        write_json_atomic(target, cfg)
    except OSError as exc:
        return False, f"failed to write {target}: {exc}"

    reloaded = _reload_opencode_client() if reload_client else False
    suffix = " + opencode reload" if reloaded else ""
    return True, f"{action_word} OpenCode provider '{active_key}' (model '{alias}' -> {base_url}){suffix}"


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

    try:
        cfg = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"could not parse opencode.json: {exc}"

    if not isinstance(cfg, dict):
        return False, "opencode.json root is not an object (skipped)"

    providers = cfg.get("providers")
    if not isinstance(providers, dict):
        return False, "no providers block in opencode.json (skipped)"

    updated = False
    for _prov_key, prov_val in providers.items():
        if not isinstance(prov_val, dict):
            continue
        models = prov_val.get("models")
        if not isinstance(models, dict):
            continue
        entry = models.get(alias)
        if isinstance(entry, dict):
            entry["name"] = f"{model_name} (local)"
            limit = entry.get("limit")
            if isinstance(limit, dict):
                limit["context"] = ctx
            if host and port:
                settings = prov_val.get("settings")
                if isinstance(settings, dict):
                    settings["baseURL"] = f"http://{host}:{port}/v1"
            updated = True

    if not updated:
        return False, f"no model alias '{alias}' found in opencode.json (run --setup-opencode)"

    try:
        shutil.copy2(target, target.with_suffix(target.suffix + ".bak"))
    except OSError:
        pass

    try:
        write_json_atomic(target, cfg)
    except OSError as exc:
        return False, f"failed to write opencode.json: {exc}"

    reloaded = _reload_opencode_client() if reload_client else False
    suffix = " + opencode reload" if reloaded else ""
    return True, f"synced {target.name}{suffix}"
