"""Auto-discovery for llama-server binaries and local GGUF model files."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import platform
import re
import shutil
import threading
from typing import Iterable, Optional

from gguf_run.gguf_meta import GgufMetadata, _infer_quant_from_filename, read_gguf_metadata

_MULTIPART_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_MMPROJ_RE = re.compile(r"(^|[-_.])mmproj([-_.]|$)", re.IGNORECASE)
_METADATA_CACHE: dict[tuple[str, int, int], GgufMetadata] = {}
_METADATA_CACHE_LOCK = threading.Lock()
_METADATA_CACHE_LIMIT = 4096
_HEADER_WORKERS = 8
_SUGGEST_SCAN_BUDGET = 2000
_SUGGEST_ENTRY_BUDGET = 50_000


def _binary_name() -> str:
    return "llama-server.exe" if platform.system().lower() == "windows" else "llama-server"


_SEMVER_RE = re.compile(r"(\d+)\.(\d+)(?:\.(\d+))?")


def _backend_priority(path: Path) -> tuple[int, tuple[int, int, int], float]:
    """Rank GPU-accelerated llama-server builds above CPU-only builds, then newest version."""
    low = str(path).lower()
    if any(tok in low for tok in ("cuda", "metal", "vulkan", "rocm", "hip", "sycl")):
        accel_rank = 2
    elif "cpu" in low:
        accel_rank = 0
    else:
        accel_rank = 1
    ver_tuple = (0, 0, 0)
    matches = list(_SEMVER_RE.finditer(str(path)))
    if matches:
        m = matches[-1]
        ver_tuple = (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    return (accel_rank, ver_tuple, mtime)


def find_llama_server(configured_path: Optional[str] = None) -> Optional[Path]:
    """Locate the best available llama-server executable on this machine."""
    if configured_path:
        candidate = Path(configured_path).expanduser()
        if candidate.is_file():
            return candidate

    on_path = shutil.which("llama-server")
    if on_path:
        return Path(on_path)

    bin_name = _binary_name()
    candidates: list[Path] = []
    home = Path.home()

    # LM Studio bundled llama.cpp backends (cross-platform)
    lmstudio_backends = home / ".lmstudio" / "extensions" / "backends"
    if lmstudio_backends.is_dir():
        for entry in lmstudio_backends.glob("llama.cpp-*"):
            exe = entry / bin_name
            if exe.is_file():
                candidates.append(exe)

    # Common local install locations. The current working directory is
    # deliberately NOT searched: running the launcher inside an extracted
    # archive or model folder must never auto-execute a planted bin/llama-server.
    common_dirs = [
        home / ".local" / "bin",
        home / "bin",
        home / ".cache" / "llama.cpp",
        # hygiene: allow standard POSIX homebrew/local llama.cpp install paths
        Path("/opt/homebrew/bin"),
        # hygiene: allow standard POSIX homebrew/local llama.cpp install paths
        Path("/usr/local/bin"),
    ]
    for directory in common_dirs:
        exe = directory / bin_name
        if exe.is_file():
            candidates.append(exe)

    if not candidates:
        return None
    candidates.sort(key=_backend_priority, reverse=True)
    return candidates[0]


def is_runnable_gguf(path: Path) -> bool:
    """Return True if path is a primary runnable GGUF model (not mmproj or incomplete/secondary shard)."""
    name = path.name
    if not name.lower().endswith(".gguf"):
        return False
    if _MMPROJ_RE.search(name):
        return False
    if not path.is_file():
        return False
    shard = _MULTIPART_SHARD_RE.search(name)
    if shard:
        part_num = int(shard.group(1))
        total_parts = int(shard.group(2))
        if part_num != 1 or total_parts < 1:
            return False
        prefix = name[: shard.start()]
        for idx in range(2, total_parts + 1):
            sibling = path.parent / f"{prefix}-{idx:05d}-of-{total_parts:05d}.gguf"
            if not sibling.is_file():
                return False
    return True


def _iter_gguf_files(
    directory: Path,
    max_files: Optional[int] = None,
    max_entries: Optional[int] = None,
) -> Iterable[Path]:
    """Walk directory and all subfolders (following symlinks safely) for .gguf files."""
    visited_dirs: set[Path] = set()
    seen_files = 0
    seen_entries = 0
    for root, dirnames, filenames in os.walk(directory, followlinks=True):
        root_path = Path(root)
        try:
            resolved_dir = root_path.resolve()
        except OSError:
            resolved_dir = root_path
        if resolved_dir in visited_dirs:
            dirnames[:] = []
            continue
        visited_dirs.add(resolved_dir)
        seen_entries += len(dirnames) + 1
        if max_entries is not None and seen_entries > max_entries:
            return
        dirnames.sort()
        for fname in sorted(filenames):
            seen_entries += 1
            if max_entries is not None and seen_entries > max_entries:
                return
            if fname.lower().endswith(".gguf"):
                yield root_path / fname
                seen_files += 1
                if max_files is not None and seen_files >= max_files:
                    return


def clear_metadata_cache() -> None:
    with _METADATA_CACHE_LOCK:
        _METADATA_CACHE.clear()


def _fallback_metadata(path: Path) -> GgufMetadata:
    """Best-effort metadata for a file that could not be read (permission, TOCTOU)."""
    try:
        file_size = path.stat().st_size
    except OSError:
        file_size = 0
    return GgufMetadata(
        path=path,
        file_size_bytes=file_size,
        display_name=path.stem,
        quantization=_infer_quant_from_filename(path),
        header_parsed=False,
    )


def _read_metadata_cached(path: Path) -> GgufMetadata:
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
    except OSError:
        try:
            return read_gguf_metadata(path)
        except Exception:
            return _fallback_metadata(path)
    with _METADATA_CACHE_LOCK:
        cached = _METADATA_CACHE.get(key)
        if cached is not None:
            # Refresh recency so hot entries survive partial eviction.
            del _METADATA_CACHE[key]
            _METADATA_CACHE[key] = cached
            return cached
    try:
        meta = read_gguf_metadata(path)
    except Exception:
        # A file deleted, locked, or unreadable between enumeration and parse
        # must not abort the whole scan.
        return _fallback_metadata(path)
    with _METADATA_CACHE_LOCK:
        if key not in _METADATA_CACHE and len(_METADATA_CACHE) >= _METADATA_CACHE_LIMIT:
            # Drop the oldest quarter instead of clearing every entry: with a
            # large library one new/changed model must not force reparsing all.
            drop = max(1, _METADATA_CACHE_LIMIT // 4)
            for old_key in list(_METADATA_CACHE.keys())[:drop]:
                _METADATA_CACHE.pop(old_key, None)
        _METADATA_CACHE.pop(key, None)
        _METADATA_CACHE[key] = meta
    return meta


def discover_gguf_models(directories: Iterable[Path]) -> list[GgufMetadata]:
    """Recursively discover runnable GGUF models across directories and subfolders."""
    seen: set[Path] = set()
    ordered: list[Path] = []
    for raw_dir in directories:
        directory = raw_dir.expanduser()
        if not directory.is_dir():
            continue
        try:
            for candidate in _iter_gguf_files(directory):
                if not is_runnable_gguf(candidate):
                    continue
                try:
                    resolved = candidate.resolve()
                except OSError:
                    resolved = candidate
                if resolved in seen:
                    continue
                seen.add(resolved)
                ordered.append(resolved)
        except OSError:
            continue
    if len(ordered) >= 4:
        with ThreadPoolExecutor(max_workers=min(_HEADER_WORKERS, len(ordered))) as pool:
            models = list(pool.map(_read_metadata_cached, ordered))
    else:
        models = [_read_metadata_cached(p) for p in ordered]
    models.sort(key=lambda m: (m.display_name.lower(), m.path.name.lower()))
    return models


def suggest_model_dirs() -> list[Path]:
    """Return existing common directories on this machine that contain GGUF files."""
    home = Path.home()
    candidates = [
        (home / ".lmstudio" / "models", True),
        (home / ".cache" / "lm-studio" / "models", True),
        (home / "models", True),
        (home / "AI-Models", True),
        (home / "Downloads", False),
    ]
    found: list[Path] = []
    seen: set[Path] = set()
    for folder, recursive in candidates:
        if not folder.is_dir():
            continue
        try:
            resolved = folder.resolve()
        except OSError:
            resolved = folder
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            if recursive:
                has_any = any(
                    is_runnable_gguf(p)
                    for p in _iter_gguf_files(
                        folder,
                        max_files=_SUGGEST_SCAN_BUDGET,
                        max_entries=_SUGGEST_ENTRY_BUDGET,
                    )
                )
            else:
                has_any = any(
                    fname.lower().endswith(".gguf") and is_runnable_gguf(folder / fname)
                    for fname in (entry.name for entry in folder.iterdir())
                )
        except OSError:
            has_any = False
        if has_any:
            found.append(resolved)
    return found
