"""Hugging Face Hub GGUF search and streaming download support."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time
from typing import Any, Callable, Optional
import urllib.error
import urllib.parse
import urllib.request

HF_BASE = "https://huggingface.co"
HF_API_MODELS = f"{HF_BASE}/api/models"
MAX_METADATA_BYTES = 4 * 1024 * 1024  # 4 MiB cap for API JSON
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_HF_HOSTS = frozenset({"huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CONTENT_RANGE_RE = re.compile(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", re.IGNORECASE)
_SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)
_WINDOWS_ILLEGAL_CHARS = set('<>:"|?*')
_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON", "PRN", "AUX", "NUL",
        "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    }
)


class DownloadCancelled(RuntimeError):
    """Raised when a download is cancelled; the .part file is kept for resume."""


class _RestartTransfer(Exception):
    """Internal signal to discard a stale .part and retry once from byte zero."""


@dataclass(frozen=True)
class HfFile:
    """One GGUF file inside a Hugging Face repository."""

    name: str
    size_bytes: Optional[int] = None
    sha256: Optional[str] = None

    @property
    def size_gb(self) -> Optional[float]:
        if self.size_bytes is None:
            return None
        return self.size_bytes / (1024 ** 3)


class _HfHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow https redirects only to huggingface.co and its CDN subdomains."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        parsed = urllib.parse.urlparse(newurl)
        host = (parsed.hostname or "").lower()
        allowed = (
            host in ("huggingface.co", "hf.co")
            or host.endswith(".huggingface.co")
            or host.endswith(".hf.co")
        )
        if parsed.scheme != "https" or not allowed:
            raise urllib.error.URLError(f"Blocked redirect outside Hugging Face: {host or newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def parse_repo_id(value: str) -> str:
    """Accept 'owner/repo', 'hf.co/owner/repo' or a huggingface.co model URL."""
    text = value.strip()
    if not text:
        raise ValueError(
            f"Invalid Hugging Face repo id '{value}'. "
            "Fix: pass owner/repo (e.g. Qwen/Qwen2.5-7B-Instruct-GGUF)."
        )
    if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", text):
        parsed = urllib.parse.urlparse(text)
        if parsed.scheme.lower() not in ("http", "https") or (parsed.hostname or "").lower() not in _HF_HOSTS:
            raise ValueError(f"Not a Hugging Face URL: {value}. Fix: paste https://huggingface.co/owner/repo or owner/repo.")
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Missing owner/repo in URL: {value}")
        text = f"{parts[0]}/{parts[1]}"
    else:
        lowered = text.lower()
        for host_prefix in ("www.huggingface.co/", "huggingface.co/", "www.hf.co/", "hf.co/"):
            if lowered.startswith(host_prefix):
                parts = [p for p in text[len(host_prefix):].split("/") if p]
                if len(parts) < 2:
                    raise ValueError(f"Missing owner/repo in URL: {value}")
                text = f"{parts[0]}/{parts[1]}"
                break
    if not _REPO_RE.match(text):
        raise ValueError(
            f"Invalid Hugging Face repo id '{value}'. Fix: pass owner/repo (e.g. Qwen/Qwen2.5-7B-Instruct-GGUF)."
        )
    return text


def _validate_filename(filename: str) -> str:
    cleaned = filename.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or re.match(r"^[A-Za-z]:", cleaned):
        raise ValueError(
            f"Unsafe GGUF filename: {filename}. "
            "Why: the remote file name is empty, absolute, or has a drive letter that cannot map inside the destination folder. "
            "Fix: pass a relative file name from the repo listing."
        )
    for part in cleaned.split("/"):
        if part in ("", ".", ".."):
            raise ValueError(
                f"Unsafe GGUF filename: {filename}. "
                "Why: path traversal or empty path segments are not allowed. Fix: pass a relative file name from the repo listing."
            )
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in part):
            raise ValueError(
                f"Unsafe GGUF filename: {filename}. "
                "Why: control characters are not valid in local file names. Fix: choose another file."
            )
        if any(ch in _WINDOWS_ILLEGAL_CHARS for ch in part):
            raise ValueError(
                f"Unsafe GGUF filename: {filename}. "
                "Why: characters < > : \" | ? * are invalid on Windows. Fix: choose another file."
            )
        if part != part.rstrip(" ."):
            raise ValueError(
                f"Unsafe GGUF filename: {filename}. "
                "Why: file name components cannot end with a space or dot on Windows. Fix: choose another file."
            )
        base = part.split(".", 1)[0].strip().upper()
        # Windows also treats COM¹/COM²/COM³ and LPT¹/²/³ as device names.
        base = base.translate(str.maketrans("¹²³", "123"))
        if base in _WINDOWS_RESERVED_NAMES:
            raise ValueError(
                f"Unsafe GGUF filename: {filename}. "
                f"Why: '{base}' is a reserved Windows device name. Fix: choose another file."
            )
    return cleaned


def _parse_content_range(value: Optional[str]) -> Optional[tuple[int, int, Optional[int]]]:
    if not value:
        return None
    match = _CONTENT_RANGE_RE.match(value.strip())
    if not match:
        return None
    start = int(match.group(1))
    end = int(match.group(2))
    total = None if match.group(3) == "*" else int(match.group(3))
    if end < start or (total is not None and end >= total):
        return None
    return start, end, total


def _sidecar_path(part_path: Path) -> Path:
    return part_path.with_name(part_path.name + ".json")


MAX_SIDECAR_BYTES = 64 * 1024


def _read_sidecar(path: Path) -> Optional[dict[str, Any]]:
    try:
        if path.stat().st_size > MAX_SIDECAR_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    return data if isinstance(data, dict) else None


def _discard_part(part_path: Path, sidecar: Path) -> None:
    for target in (part_path, sidecar):
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass


def _verify_hash(part_path: Path, expected_sha256: Optional[str]) -> Optional[str]:
    """Return an error message when the part file is invalid, else None."""
    try:
        with part_path.open("rb") as handle:
            magic = handle.read(4)
            if expected_sha256 is None:
                if magic != b"GGUF":
                    return "missing GGUF header"
                return None
            hasher = hashlib.sha256()
            hasher.update(magic)
            while True:
                block = handle.read(DOWNLOAD_CHUNK_BYTES)
                if not block:
                    break
                hasher.update(block)
    except OSError as exc:
        return f"could not read partial file: {exc}"
    if magic != b"GGUF":
        return "missing GGUF header"
    if hasher.hexdigest() != expected_sha256:
        return "SHA-256 mismatch"
    return None


@contextlib.contextmanager
def _http_open(url: str, timeout: float, headers: Optional[dict[str, str]] = None):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "gguf-run/0.1 (local-gguf-launcher)", **(headers or {})},
        method="GET",
    )
    opener = urllib.request.build_opener(_HfHttpsRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:
        yield resp


def search_hf_gguf_models(query: str, *, limit: int = 10, timeout: float = 15.0) -> list[str]:
    """Search Hugging Face for GGUF model repositories matching query."""
    params = urllib.parse.urlencode({"search": query, "filter": "gguf", "limit": str(limit)})
    with _http_open(f"{HF_API_MODELS}?{params}", timeout) as resp:
        raw = resp.read(MAX_METADATA_BYTES + 1)
    if len(raw) > MAX_METADATA_BYTES:
        raise RuntimeError("Hugging Face search response too large")
    data = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(data, list):
        return []
    out: list[str] = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            out.append(item["id"])
    return out


def list_repo_gguf_files(repo_id: str, *, timeout: float = 15.0) -> list[HfFile]:
    """Return all .gguf files in a Hugging Face repo with optional sizes and LFS hashes."""
    repo = parse_repo_id(repo_id)
    url = f"{HF_API_MODELS}/{urllib.parse.quote(repo, safe='/')}?blobs=true"
    with _http_open(url, timeout) as resp:
        raw = resp.read(MAX_METADATA_BYTES + 1)
    if len(raw) > MAX_METADATA_BYTES:
        raise RuntimeError("Hugging Face model metadata response too large")
    data = json.loads(raw.decode("utf-8", errors="replace"))
    if not isinstance(data, dict):
        raise RuntimeError(f"Unexpected Hugging Face response for {repo}")
    siblings = data.get("siblings")
    files: list[HfFile] = []
    if isinstance(siblings, list):
        for item in siblings:
            if not isinstance(item, dict):
                continue
            name = item.get("rfilename")
            if not isinstance(name, str) or not name.lower().endswith(".gguf"):
                continue
            lfs = item.get("lfs")
            size = item.get("size")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                size = None
            if isinstance(lfs, dict):
                if size is None:
                    lfs_size = lfs.get("size")
                    if isinstance(lfs_size, int) and not isinstance(lfs_size, bool) and lfs_size > 0:
                        size = lfs_size
            sha = None
            if isinstance(lfs, dict):
                raw_sha = lfs.get("sha256")
                if isinstance(raw_sha, str) and _SHA256_RE.match(raw_sha.strip().lower()):
                    sha = raw_sha.strip().lower()
            files.append(HfFile(name=name, size_bytes=size, sha256=sha))
    files.sort(key=lambda f: (f.name.lower(),))
    return files


def _ensure_part_safe(part_path: Path) -> None:
    """Reject symlinks, hard links and non-regular files at the `.part` path."""
    try:
        st = os.lstat(part_path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise RuntimeError(
            f"Could not inspect partial file {part_path}: {exc}. Fix: remove it and retry."
        ) from exc
    if stat.S_ISLNK(st.st_mode):
        raise RuntimeError(
            f"Refusing to use partial file {part_path}: it is a symlink. "
            "Why: a symlink there could redirect the download into another file. Fix: delete the link and retry."
        )
    if not stat.S_ISREG(st.st_mode):
        raise RuntimeError(
            f"Refusing to use partial file {part_path}: it is not a regular file. Fix: remove that path and retry."
        )
    if st.st_nlink > 1:
        raise RuntimeError(
            f"Refusing to use partial file {part_path}: it has {st.st_nlink} hard links. "
            "Why: another file may share the inode and would be overwritten. Fix: remove the links and retry."
        )


@contextlib.contextmanager
def _open_part_for_write(part_path: Path, *, append: bool):
    _ensure_part_safe(part_path)
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_BINARY", 0)
    flags |= os.O_APPEND if append else os.O_TRUNC
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(part_path), flags, 0o600)
    except OSError as exc:
        raise RuntimeError(f"Could not open partial file {part_path}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise RuntimeError(
                f"Refusing to write partial file {part_path}: it is not a private regular file. "
                "Fix: delete it and retry."
            )
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            yield handle
    finally:
        if fd >= 0:
            os.close(fd)


_LOCK_HEARTBEAT_SECONDS = 30.0
_LOCK_STALE_SECONDS = 24 * 3600


def _lock_owner_pid(lock_path: Path) -> Optional[int]:
    try:
        raw = lock_path.read_text(encoding="utf-8", errors="replace").strip()
        data = json.loads(raw)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    pid = data.get("pid")
    if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
        return pid
    return None


def _pid_is_running(pid: int) -> bool:
    from gguf_run.server import _is_pid_running

    return _is_pid_running(pid, require_llama_server=False)


@contextlib.contextmanager
def _download_lock(final_path: Path):
    """Serialize downloads of the same target across processes with an exclusive lock file.

    The lock records its owner PID and is heartbeated during transfer. A lock
    is stolen when its owner is known dead; an old lock with an unreadable or
    payload-less owner falls back to the 24 h stale window.
    """
    lock_path = final_path.with_name(f".{final_path.name}.lock")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    acquired = False
    for _attempt in range(3):
        try:
            fd = os.open(str(lock_path), flags, 0o600)
            try:
                os.write(fd, json.dumps({"pid": os.getpid()}).encode("utf-8"))
            finally:
                os.close(fd)
            acquired = True
            break
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
            except OSError:
                age = 0.0
            owner_pid = _lock_owner_pid(lock_path)
            stale = False
            if owner_pid is not None:
                stale = not _pid_is_running(owner_pid)
            elif age > _LOCK_STALE_SECONDS:
                stale = True
            if stale:
                try:
                    lock_path.unlink()
                except OSError:
                    pass
                continue
            raise RuntimeError(
                f"Another download appears to be writing {final_path.name}. "
                f"Why: lock file {lock_path} exists. "
                "Fix: wait for the other download to finish, or delete the lock file if none is running."
            )
        except OSError as exc:
            raise RuntimeError(f"Could not create download lock {lock_path}: {exc}") from exc
    if not acquired:
        raise RuntimeError(f"Could not acquire download lock {lock_path}. Fix: delete it and retry.")

    def heartbeat() -> None:
        try:
            os.utime(lock_path, None)
        except OSError:
            pass

    try:
        yield heartbeat
    finally:
        try:
            lock_path.unlink()
        except OSError:
            pass


def download_hf_gguf_file(
    repo_id: str,
    filename: str,
    dest_dir: Path,
    *,
    progress: Optional[Callable[[int, Optional[int]], None]] = None,
    timeout: float = 30.0,
    resume: bool = True,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    cancel: Optional[Callable[[], bool]] = None,
) -> Path:
    """Download one GGUF file from Hugging Face to dest_dir atomically.

    Integrity: a resumable `.part` file carries a JSON sidecar with its repo,
    remote file name, size and optional SHA-256. A sidecar that is missing or
    does not match the requested file causes the stale `.part` to be discarded;
    a `Range` resume must be confirmed by a matching `Content-Range` or it is
    restarted once from byte zero. The finished file must start with the GGUF
    magic and match the expected size/SHA-256 (when the repo listing exposes
    them) before the atomic replace. An exclusive lock file prevents two
    processes from writing the same target, and symlink/hard-link `.part`
    paths are rejected.
    """
    repo = parse_repo_id(repo_id)
    rel_name = _validate_filename(filename)
    local_name = rel_name.replace("/", "__")
    target_dir = dest_dir.expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    with _download_lock(target_dir / local_name) as heartbeat:
        return _download_hf_gguf_file_locked(
            repo_id,
            filename,
            dest_dir,
            progress=progress,
            timeout=timeout,
            resume=resume,
            expected_size=expected_size,
            expected_sha256=expected_sha256,
            cancel=cancel,
            heartbeat=heartbeat,
        )


def _download_hf_gguf_file_locked(
    repo_id: str,
    filename: str,
    dest_dir: Path,
    *,
    progress: Optional[Callable[[int, Optional[int]], None]] = None,
    timeout: float = 30.0,
    resume: bool = True,
    expected_size: Optional[int] = None,
    expected_sha256: Optional[str] = None,
    cancel: Optional[Callable[[], bool]] = None,
    heartbeat: Optional[Callable[[], None]] = None,
) -> Path:
    repo = parse_repo_id(repo_id)
    rel_name = _validate_filename(filename)
    local_name = rel_name.replace("/", "__")
    if not local_name.lower().endswith(".gguf"):
        raise ValueError(
            f"Not a GGUF file: {filename}. Why: only .gguf files can be downloaded. Fix: pick a .gguf file from the repo listing."
        )
    if expected_size is not None and (isinstance(expected_size, bool) or expected_size <= 0):
        expected_size = None
    expected_sha: Optional[str] = None
    if isinstance(expected_sha256, str):
        candidate = expected_sha256.strip().lower()
        if _SHA256_RE.match(candidate):
            expected_sha = candidate

    target_dir = dest_dir.expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / local_name
    part_path = target_dir / f".{local_name}.part"
    sidecar = _sidecar_path(part_path)
    _ensure_part_safe(part_path)

    existing = 0
    known_size = expected_size
    if resume and part_path.is_file():
        try:
            existing = part_path.stat().st_size
        except OSError:
            existing = 0
        info = _read_sidecar(sidecar)
        stale = False
        if existing > 0:
            if not isinstance(info, dict) or info.get("repo") != repo or info.get("file") != rel_name:
                stale = True
            elif expected_size is not None and info.get("size") is not None and info.get("size") != expected_size:
                stale = True
            elif expected_sha is not None and info.get("sha256") and info.get("sha256") != expected_sha:
                stale = True
            elif expected_size is not None and existing > expected_size:
                stale = True
            elif known_size is None and isinstance(info.get("size"), int) and not isinstance(info.get("size"), bool):
                known_size = info["size"]
        if stale:
            _discard_part(part_path, sidecar)
            existing = 0
        elif known_size is not None and existing == known_size and existing > 0:
            if _verify_hash(part_path, expected_sha) is None:
                os.replace(part_path, final_path)
                try:
                    sidecar.unlink(missing_ok=True)
                except OSError:
                    pass
                return final_path
            _discard_part(part_path, sidecar)
            existing = 0

    quoted_repo = urllib.parse.quote(repo, safe="/")
    quoted_file = urllib.parse.quote(rel_name, safe="/")
    url = f"{HF_BASE}/{quoted_repo}/resolve/main/{quoted_file}"

    hasher = hashlib.sha256() if expected_sha is not None else None

    attempt = 0
    while True:
        attempt += 1
        try:
            sidecar.write_text(
                json.dumps(
                    {"repo": repo, "file": rel_name, "size": expected_size, "sha256": expected_sha}
                ),
                encoding="utf-8",
            )
        except OSError:
            pass
        headers: dict[str, str] = {}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        try:
            with _http_open(url, timeout, headers) as resp:
                status = getattr(resp, "status", 200)
                range_total: Optional[int] = None
                if status == 200:
                    if existing > 0:
                        existing = 0
                        if hasher is not None:
                            hasher = hashlib.sha256()
                    mode = "wb"
                elif status == 206:
                    parsed_range = _parse_content_range(resp.headers.get("Content-Range"))
                    if parsed_range is None:
                        raise RuntimeError(
                            f"Hugging Face returned HTTP 206 without a valid Content-Range for {rel_name}. "
                            "Why: the response did not confirm the resume offset. Fix: retry; if it persists check your network/proxy."
                        )
                    start, _end, range_total = parsed_range
                    if start != existing:
                        raise _RestartTransfer(f"Content-Range starts at {start}, expected {existing}")
                    if range_total is not None and expected_size is not None and range_total != expected_size:
                        raise _RestartTransfer(
                            f"remote size {range_total} differs from repository listing {expected_size}"
                        )
                    mode = "ab" if existing > 0 else "wb"
                    if mode == "ab" and hasher is not None:
                        try:
                            _ensure_part_safe(part_path)
                            prefix_bytes = 0
                            with part_path.open("rb") as prefix:
                                while True:
                                    if cancel is not None and cancel():
                                        raise DownloadCancelled(
                                            f"Download cancelled: {rel_name}. Partial file kept at {part_path}; rerun to resume."
                                        )
                                    block = prefix.read(DOWNLOAD_CHUNK_BYTES)
                                    if not block:
                                        break
                                    hasher.update(block)
                                    prefix_bytes += len(block)
                            if prefix_bytes != existing:
                                raise _RestartTransfer(
                                    f"partial file size changed from {existing} to {prefix_bytes}"
                                )
                        except OSError as exc:
                            raise _RestartTransfer(
                                f"could not read partial file prefix: {exc}"
                            ) from exc
                else:
                    raise RuntimeError(f"Hugging Face returned HTTP {status} for {rel_name}. Fix: retry.")
                length_header = resp.headers.get("Content-Length")
                total: Optional[int] = None
                if length_header and length_header.isdigit():
                    total = int(length_header) + (existing if mode == "ab" else 0)
                if range_total is not None:
                    total = range_total
                if total is not None and expected_size is not None and total != expected_size:
                    raise _RestartTransfer(f"remote size {total} differs from repository listing {expected_size}")
                if total is None and expected_size is not None:
                    total = expected_size
                downloaded = existing if mode == "ab" else 0
                last_heartbeat = time.monotonic()
                if heartbeat is not None:
                    heartbeat()
                with _open_part_for_write(part_path, append=(mode == "ab")) as out:
                    while True:
                        if cancel is not None and cancel():
                            raise DownloadCancelled(
                                f"Download cancelled: {rel_name}. Partial file kept at {part_path}; rerun to resume."
                            )
                        chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        out.write(chunk)
                        if hasher is not None:
                            hasher.update(chunk)
                        downloaded += len(chunk)
                        if heartbeat is not None:
                            now = time.monotonic()
                            if now - last_heartbeat >= _LOCK_HEARTBEAT_SECONDS:
                                heartbeat()
                                last_heartbeat = now
                        if progress is not None:
                            progress(downloaded, total)
                    out.flush()
                    os.fsync(out.fileno())
                if downloaded == 0:
                    _discard_part(part_path, sidecar)
                    raise RuntimeError(
                        f"Downloaded 0 bytes for {rel_name}. "
                        "Why: the server returned an empty body. Fix: retry or choose another file."
                    )
                if total is not None and downloaded != total:
                    raise RuntimeError(
                        f"Incomplete download for {rel_name}: got {downloaded} of {total} bytes. "
                        f"Partial file kept at {part_path}; rerun to resume."
                    )
                if expected_size is not None and downloaded != expected_size:
                    raise RuntimeError(
                        f"Incomplete download for {rel_name}: got {downloaded} of {expected_size} bytes. "
                        f"Partial file kept at {part_path}; rerun to resume."
                    )
                break
        except _RestartTransfer as exc:
            if attempt >= 2:
                raise RuntimeError(
                    f"Download restart failed for {rel_name}: {exc}. Fix: delete {part_path} and rerun."
                ) from exc
            _discard_part(part_path, sidecar)
            existing = 0
            if hasher is not None:
                hasher = hashlib.sha256()
            continue
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and existing > 0 and attempt == 1:
                exc.close()
                _discard_part(part_path, sidecar)
                existing = 0
                if hasher is not None:
                    hasher = hashlib.sha256()
                continue
            code = exc.code
            exc.close()
            if code in (401, 403):
                raise RuntimeError(
                    f"Access denied (HTTP {code}) for {rel_name} in {repo}. "
                    "Why: the repository may be gated, private, or require a signed-in token. "
                    "Fix: accept the license on huggingface.co, verify the repo id, or download the file manually."
                ) from exc
            if code == 404:
                raise RuntimeError(
                    f"Hugging Face returned HTTP 404 for {rel_name} in {repo}. "
                    "Why: the file or revision does not exist. Fix: list the repo files again and check --hf-file."
                ) from exc
            raise RuntimeError(
                f"Hugging Face returned HTTP {code} for {rel_name}. "
                f"Fix: retry later; partial file kept at {part_path} if present."
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError(
                f"Download request failed for {rel_name}: {exc}. "
                f"Partial file kept at {part_path}; rerun to resume."
            ) from exc

    try:
        _ensure_part_safe(part_path)
        with part_path.open("rb") as handle:
            magic = handle.read(4)
    except OSError as exc:
        raise RuntimeError(f"Could not verify downloaded file {part_path}: {exc}") from exc
    if magic != b"GGUF":
        _discard_part(part_path, sidecar)
        raise RuntimeError(
            f"Downloaded {rel_name} is not a GGUF model (missing GGUF header). "
            "Why: the server or a captive proxy returned an HTML/error page instead of the model. "
            "Fix: check the repo/file name and network/proxy, then retry."
        )
    if hasher is not None and expected_sha is not None and hasher.hexdigest() != expected_sha:
        _discard_part(part_path, sidecar)
        raise RuntimeError(
            f"SHA-256 mismatch for {rel_name}. "
            f"Why: downloaded bytes do not match the repository LFS metadata (expected {expected_sha[:12]}...). "
            "Fix: retry the download; if it repeats, the repo or a proxy changed the file."
        )
    os.replace(part_path, final_path)
    try:
        sidecar.unlink(missing_ok=True)
    except OSError:
        pass
    return final_path


def select_repo_gguf_files(files: list[HfFile]) -> list[HfFile]:
    """Return the unambiguous default set: the single GGUF or a complete shard set.

    A lone shard, a shard set with missing/duplicate indices, or mixed
    prefixes/totals returns an empty list so the caller asks for --hf-file
    instead of downloading something llama-server cannot load.
    """
    if not files:
        return []
    if len(files) == 1:
        return [] if _SHARD_RE.match(files[0].name) else list(files)
    parsed: list[tuple[HfFile, re.Match[str]]] = []
    for f in files:
        match = _SHARD_RE.match(f.name)
        if match is None:
            return []
        parsed.append((f, match))
    groups: dict[tuple[str, int], list[tuple[int, HfFile]]] = {}
    for f, match in parsed:
        key = (match.group("prefix"), int(match.group("total")))
        groups.setdefault(key, []).append((int(match.group("idx")), f))
    if len(groups) != 1:
        return []
    ((_prefix, total), entries) = next(iter(groups.items()))
    if total <= 1 or len(entries) != total:
        return []
    indices = sorted(index for index, _f in entries)
    if indices != list(range(1, total + 1)):
        return []
    return [f for _index, f in sorted(entries, key=lambda item: item[0])]
