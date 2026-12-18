"""Atomic configuration persistence for gguf-run."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any, Callable, Optional

from gguf_run.validation import (
    MAX_CONTEXT_TOKENS,
    MIN_CONTEXT_TOKENS,
    normalize_bind_host,
    normalize_kv_cache_type,
    validate_alias,
)

CONFIG_FORMAT_VERSION = 1
MAX_CONFIG_BYTES = 8 * 1024 * 1024
_GEOMETRY_RE = re.compile(r"^\d+x\d+(?:[+-]\d+[+-]\d+)?$")
# Maps a stored format_version to a migration producing the next version's
# dict. Empty while version 1 is the only released format; bumping
# CONFIG_FORMAT_VERSION requires adding the step here.
_MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {}


class ConfigVersionError(OSError):
    """Raised when saving would overwrite a config from a newer gguf-run version."""


def _warn(message: str) -> None:
    print(f"Warning: {message}", file=sys.stderr)


def default_config_dir() -> Path:
    """Return the default user config directory for gguf-run."""
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / "gguf-run"
    return Path.home() / ".config" / "gguf-run"


def default_config_path() -> Path:
    """Return the default config.json path."""
    override = os.environ.get("GGUF_RUN_CONFIG")
    if override:
        return Path(override)
    return default_config_dir() / "config.json"


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON as UTF-8 (no BOM) with fsync and bounded replace retries."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp_", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        last_err: Optional[OSError] = None
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                last_err = None
                break
            except OSError as exc:
                last_err = exc
                if attempt < 4:
                    time.sleep(0.05 * (attempt + 1))
        if last_err is not None:
            raise last_err
        if hasattr(os, "O_DIRECTORY"):
            try:
                dir_fd = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
            except OSError:
                dir_fd = -1
            if dir_fd >= 0:
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@dataclass(frozen=True)
class AppConfig:
    """Persisted user preferences for gguf-run."""

    models_dirs: tuple[str, ...] = field(default_factory=tuple)
    llama_server_path: Optional[str] = None
    default_ctx: int = 16384
    default_port: int = 8080
    default_host: str = "127.0.0.1"
    alias: str = "local-model"
    last_model: Optional[str] = None
    sync_opencode: bool = True
    hf_lookup: bool = True
    setup_complete: bool = False
    extra_server_args: tuple[str, ...] = field(default_factory=tuple)
    flash_attn: bool = False
    kv_cache_type: str = "f16"
    window_geometry: Optional[str] = None
    # Unknown keys written by other tools are preserved across load/save.
    _extra: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        data = dict(self._extra)
        base = asdict(self)
        base.pop("_extra", None)
        base["format_version"] = CONFIG_FORMAT_VERSION
        base["models_dirs"] = list(self.models_dirs)
        base["extra_server_args"] = list(self.extra_server_args)
        data.update(base)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AppConfig":
        dirs_raw = raw.get("models_dirs")
        dirs: list[str] = []
        if isinstance(dirs_raw, list):
            for item in dirs_raw:
                if isinstance(item, str) and item.strip():
                    dirs.append(item.strip())

        def _int_or(key: str, default: int, minimum: int, maximum: Optional[int] = None) -> int:
            val = raw.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val >= minimum:
                if maximum is None or val <= maximum:
                    return val
            return default

        llama_path = raw.get("llama_server_path")
        host_raw = raw.get("default_host")
        host = normalize_bind_host(host_raw) if isinstance(host_raw, str) else None
        alias_raw = raw.get("alias")
        alias = validate_alias(alias_raw) if isinstance(alias_raw, str) else None
        last_model = raw.get("last_model")
        sync_oc = raw.get("sync_opencode")
        hf_lookup = raw.get("hf_lookup")
        setup_done = raw.get("setup_complete")
        flash_attn = raw.get("flash_attn")
        kv_cache_type = normalize_kv_cache_type(raw.get("kv_cache_type"))
        extra_raw = raw.get("extra_server_args")
        extra_args: list[str] = []
        if isinstance(extra_raw, list):
            for item in extra_raw:
                if isinstance(item, str) and item.strip():
                    extra_args.append(item.strip())
        geom = raw.get("window_geometry")

        known = {
            "format_version",
            "models_dirs",
            "llama_server_path",
            "default_ctx",
            "default_port",
            "default_host",
            "alias",
            "last_model",
            "sync_opencode",
            "hf_lookup",
            "setup_complete",
            "extra_server_args",
            "flash_attn",
            "kv_cache_type",
            "window_geometry",
        }
        extra = {key: copy.deepcopy(value) for key, value in raw.items() if key not in known}

        return cls(
            models_dirs=tuple(dirs),
            llama_server_path=llama_path if isinstance(llama_path, str) and llama_path.strip() else None,
            default_ctx=_int_or("default_ctx", 16384, MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS),
            default_port=_int_or("default_port", 8080, 1, 65535),
            default_host=host or "127.0.0.1",
            alias=alias or "local-model",
            last_model=last_model if isinstance(last_model, str) and last_model.strip() else None,
            sync_opencode=sync_oc if isinstance(sync_oc, bool) else True,
            hf_lookup=hf_lookup if isinstance(hf_lookup, bool) else True,
            setup_complete=setup_done if isinstance(setup_done, bool) else bool(dirs),
            extra_server_args=tuple(extra_args),
            flash_attn=flash_attn if isinstance(flash_attn, bool) else False,
            kv_cache_type=kv_cache_type,
            window_geometry=geom if isinstance(geom, str) and _GEOMETRY_RE.match(geom) else None,
            _extra=extra,
        )


def _quarantine_corrupt(target: Path) -> Optional[Path]:
    """Keep a copy of an unparseable config so the next save cannot erase it."""
    quarantine = target.with_name(target.name + ".corrupt")
    try:
        shutil.copy2(target, quarantine)
        return quarantine
    except OSError:
        return None


def load_config(path: Optional[Path] = None) -> AppConfig:
    """Load config from disk, returning defaults if missing or unreadable.

    A corrupt/unreadable file is reported and copied to `config.json.corrupt`
    before defaults are returned. A file with an unsupported `format_version`
    is refused with a warning and left untouched (never quarantined).
    """
    target = path or default_config_path()
    if not target.is_file():
        return AppConfig()
    try:
        if target.stat().st_size > MAX_CONFIG_BYTES:
            _warn(
                f"config {target} is unexpectedly large (over {MAX_CONFIG_BYTES} bytes). "
                "Why: a real config is a few kilobytes; a huge file is corrupt or not ours. "
                "Fix: inspect/remove the file; it was left untouched and defaults are used."
            )
            return AppConfig()
    except OSError:
        pass
    try:
        text = target.read_text(encoding="utf-8-sig")
    except OSError as exc:
        _warn(
            f"could not read config {target}: {exc}. "
            "Why: the file is locked or lacks permission. "
            "Fix: close other gguf-run instances or check file permissions; using defaults for now."
        )
        return AppConfig()
    except UnicodeError as exc:
        quarantine = _quarantine_corrupt(target)
        copy_hint = f" (copy kept at {quarantine})" if quarantine else ""
        _warn(
            f"config {target} is not valid UTF-8: {exc}. "
            f"Why: the file was corrupted or written by another program{copy_hint}. "
            "Fix: restore settings in the Settings menu; the corrupted file was not deleted."
        )
        return AppConfig()
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        quarantine = _quarantine_corrupt(target)
        copy_hint = f" (copy kept at {quarantine})" if quarantine else ""
        _warn(
            f"config {target} is corrupt JSON: {exc}. "
            f"Why: the file was truncated or edited by hand{copy_hint}. "
            "Fix: rerun setup/settings; the corrupt file is kept for recovery."
        )
        return AppConfig()
    if not isinstance(raw, dict):
        quarantine = _quarantine_corrupt(target)
        copy_hint = f" (copy kept at {quarantine})" if quarantine else ""
        _warn(
            f"config {target} is not a JSON object{copy_hint}. "
            "Fix: rerun setup/settings; the old file is kept for recovery."
        )
        return AppConfig()
    version = raw.get("format_version", 1)
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version < 1
        or version > CONFIG_FORMAT_VERSION
    ):
        _warn(
            f"config {target} has unsupported format_version {raw.get('format_version')!r} (this build supports "
            f"{CONFIG_FORMAT_VERSION}). Why: the file was written by a newer gguf-run or is malformed. "
            "Fix: upgrade gguf-run or fix/remove the file; it was left untouched."
        )
        return AppConfig()
    migrated = _migrate_config(raw, version)
    if migrated is None:
        _warn(
            f"config {target} has format_version {version} but no migration path to "
            f"{CONFIG_FORMAT_VERSION} is available. Why: this build is missing an upgrade step. "
            "Fix: re-save settings with the current gguf-run; the file was left untouched."
        )
        return AppConfig()
    return AppConfig.from_dict(migrated)


def _migrate_config(
    raw: dict[str, Any], from_version: int
) -> Optional[dict[str, Any]]:
    """Apply registered migration steps from `from_version` to the current format."""
    current = raw
    version = from_version
    while version < CONFIG_FORMAT_VERSION:
        step = _MIGRATIONS.get(version)
        if step is None:
            return None
        current = step(copy.deepcopy(current))
        version += 1
    return current


def _existing_format_version(target: Path) -> Optional[int]:
    try:
        if target.stat().st_size > MAX_CONFIG_BYTES:
            return None
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    version = raw.get("format_version")
    if isinstance(version, int) and not isinstance(version, bool):
        return version
    if "format_version" in raw:
        return -1
    return None


def save_config(cfg: AppConfig, path: Optional[Path] = None) -> Path:
    """Save config atomically (with a `.bak` copy) and return the written path."""
    target = path or default_config_path()
    existing_version = _existing_format_version(target) if target.is_file() else None
    if existing_version is not None and (
        existing_version < 1 or existing_version > CONFIG_FORMAT_VERSION
    ):
        raise ConfigVersionError(
            f"refusing to overwrite {target}: unsupported format_version {existing_version}. "
            "Why: the file was written by a newer gguf-run or has a bad version. "
            "Fix: upgrade gguf-run or repair the file manually."
        )
    if target.is_file():
        try:
            shutil.copy2(target, target.with_name(target.name + ".bak"))
        except OSError:
            pass
    write_json_atomic(target, cfg.to_dict())
    return target
