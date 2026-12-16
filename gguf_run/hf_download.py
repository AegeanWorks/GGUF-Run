"""Hugging Face Hub GGUF search and streaming download support."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Optional
import urllib.error
import urllib.parse
import urllib.request

HF_BASE = "https://huggingface.co"
HF_API_MODELS = f"{HF_BASE}/api/models"
MAX_METADATA_BYTES = 4 * 1024 * 1024  # 4 MiB cap for API JSON
DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass(frozen=True)
class HfFile:
    """One GGUF file inside a Hugging Face repository."""

    name: str
    size_bytes: Optional[int] = None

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
        allowed = host == "huggingface.co" or host.endswith(".huggingface.co") or host.endswith(".hf.co")
        if parsed.scheme != "https" or not allowed:
            raise urllib.error.URLError(f"Blocked redirect outside Hugging Face: {host or newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def parse_repo_id(value: str) -> str:
    """Accept 'owner/repo' or a huggingface.co model URL and return the repo id."""
    text = value.strip()
    if text.startswith("http://") or text.startswith("https://"):
        parsed = urllib.parse.urlparse(text)
        if (parsed.hostname or "").lower() not in ("huggingface.co", "www.huggingface.co"):
            raise ValueError(f"Not a Hugging Face URL: {value}")
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Missing owner/repo in URL: {value}")
        text = f"{parts[0]}/{parts[1]}"
    if text.startswith("hf.co/"):
        text = text[len("hf.co/"):]
    if not _REPO_RE.match(text):
        raise ValueError(
            f"Invalid Hugging Face repo id '{value}'. Fix: pass owner/repo (e.g. Qwen/Qwen2.5-7B-Instruct-GGUF)."
        )
    return text


def _validate_filename(filename: str) -> str:
    cleaned = filename.strip().replace("\\", "/")
    if not cleaned or cleaned.startswith("/") or ".." in cleaned.split("/"):
        raise ValueError(f"Unsafe GGUF filename: {filename}")
    return cleaned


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
    """Return all .gguf files in a Hugging Face repo with optional sizes."""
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
            size = item.get("size")
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                size = None
            files.append(HfFile(name=name, size_bytes=size))
    files.sort(key=lambda f: (f.name.lower(),))
    return files


def download_hf_gguf_file(
    repo_id: str,
    filename: str,
    dest_dir: Path,
    *,
    progress: Optional[Callable[[int, Optional[int]], None]] = None,
    timeout: float = 30.0,
    resume: bool = True,
) -> Path:
    """Download one GGUF file from Hugging Face to dest_dir atomically."""
    repo = parse_repo_id(repo_id)
    rel_name = _validate_filename(filename)
    local_name = rel_name.replace("/", "__")
    if not local_name.lower().endswith(".gguf"):
        raise ValueError(f"Not a GGUF file: {filename}")
    target_dir = dest_dir.expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / local_name
    part_path = target_dir / f".{local_name}.part"

    quoted_repo = urllib.parse.quote(repo, safe="/")
    quoted_file = urllib.parse.quote(rel_name, safe="/")
    url = f"{HF_BASE}/{quoted_repo}/resolve/main/{quoted_file}"
    headers: dict[str, str] = {}
    existing = 0
    if resume and part_path.is_file():
        existing = part_path.stat().st_size
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"

    with _http_open(url, timeout, headers) as resp:
        status = getattr(resp, "status", 200)
        if status == 200 and existing > 0:
            existing = 0
            mode = "wb"
        elif status == 206 and existing > 0:
            mode = "ab"
        elif status in (200, 206):
            mode = "wb"
        else:
            raise RuntimeError(f"Hugging Face returned HTTP {status} for {rel_name}")
        length_header = resp.headers.get("Content-Length")
        total: Optional[int] = None
        if length_header and length_header.isdigit():
            total = int(length_header) + (existing if mode == "ab" else 0)
        downloaded = existing if mode == "ab" else 0
        with part_path.open(mode) as out:
            while True:
                chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if progress is not None:
                    progress(downloaded, total)
            out.flush()
            os.fsync(out.fileno())
    if total is not None and downloaded != total:
        raise RuntimeError(f"Incomplete download for {rel_name}: got {downloaded} of {total} bytes")
    os.replace(part_path, final_path)
    return final_path


def select_repo_gguf_files(files: list[HfFile]) -> list[HfFile]:
    """Return the unambiguous default set: the single GGUF or a complete shard set."""
    if not files:
        return []
    if len(files) == 1:
        return files
    shard_re = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
    sharded = [f for f in files if shard_re.search(f.name)]
    if sharded and len(sharded) == len(files):
        return files
    return []
