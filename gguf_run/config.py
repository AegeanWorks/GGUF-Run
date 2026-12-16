"""Atomic configuration persistence for gguf-run."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Optional

_GEOMETRY_RE = re.compile(r"^\d+x\d+(?:[+-]\d+[+-]\d+)?$")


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
    window_geometry: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["models_dirs"] = list(self.models_dirs)
        data["extra_server_args"] = list(self.extra_server_args)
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
        host = raw.get("default_host")
        alias = raw.get("alias")
        last_model = raw.get("last_model")
        sync_oc = raw.get("sync_opencode")
        hf_lookup = raw.get("hf_lookup")
        setup_done = raw.get("setup_complete")
        flash_attn = raw.get("flash_attn")
        extra_raw = raw.get("extra_server_args")
        extra_args: list[str] = []
        if isinstance(extra_raw, list):
            for item in extra_raw:
                if isinstance(item, str) and item.strip():
                    extra_args.append(item.strip())
        geom = raw.get("window_geometry")

        return cls(
            models_dirs=tuple(dirs),
            llama_server_path=llama_path if isinstance(llama_path, str) and llama_path.strip() else None,
            default_ctx=_int_or("default_ctx", 16384, 512),
            default_port=_int_or("default_port", 8080, 1, 65535),
            default_host=host if isinstance(host, str) and host.strip() else "127.0.0.1",
            alias=alias if isinstance(alias, str) and alias.strip() else "local-model",
            last_model=last_model if isinstance(last_model, str) and last_model.strip() else None,
            sync_opencode=sync_oc if isinstance(sync_oc, bool) else True,
            hf_lookup=hf_lookup if isinstance(hf_lookup, bool) else True,
            setup_complete=setup_done if isinstance(setup_done, bool) else bool(dirs),
            extra_server_args=tuple(extra_args),
            flash_attn=flash_attn if isinstance(flash_attn, bool) else False,
            window_geometry=geom if isinstance(geom, str) and _GEOMETRY_RE.match(geom) else None,
        )


def load_config(path: Optional[Path] = None) -> AppConfig:
    """Load config from disk, returning defaults if missing or unreadable."""
    target = path or default_config_path()
    if not target.is_file():
        return AppConfig()
    try:
        raw = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return AppConfig()
    if not isinstance(raw, dict):
        return AppConfig()
    return AppConfig.from_dict(raw)


def save_config(cfg: AppConfig, path: Optional[Path] = None) -> Path:
    """Save config atomically and return the written path."""
    target = path or default_config_path()
    write_json_atomic(target, cfg.to_dict())
    return target
