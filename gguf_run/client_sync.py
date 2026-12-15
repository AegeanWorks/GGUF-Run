"""Optional auto-detected client config sync (OpenCode / T3 Code)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from typing import Optional

from gguf_run.config import write_json_atomic


def default_opencode_config_path() -> Path:
    return Path.home() / ".config" / "opencode" / "opencode.json"


def sync_opencode_config(
    model_name: str,
    ctx: int,
    alias: str = "local-model",
    config_path: Optional[Path] = None,
    reload_client: bool = True,
) -> tuple[bool, str]:
    """Update OpenCode's local model entry (UTF-8, no BOM) if present.

    Returns (updated, message).
    """
    target = config_path or default_opencode_config_path()
    if not target.is_file():
        return False, "opencode.json not found (skipped)"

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
            updated = True

    if not updated:
        return False, f"no model alias '{alias}' found in opencode.json (skipped)"

    try:
        bak_path = target.with_suffix(target.suffix + ".bak")
        shutil.copy2(target, bak_path)
    except OSError:
        pass

    try:
        write_json_atomic(target, cfg)
    except OSError as exc:
        return False, f"failed to write opencode.json: {exc}"

    reloaded = False
    if reload_client:
        opencode_bin = shutil.which("opencode")
        if opencode_bin:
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
                reloaded = proc.returncode == 0
            except (OSError, subprocess.TimeoutExpired):
                reloaded = False

    suffix = " + opencode reload" if reloaded else ""
    return True, f"synced {target.name}{suffix}"
