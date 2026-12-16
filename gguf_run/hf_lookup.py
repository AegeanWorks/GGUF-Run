"""Cached, offline-safe Hugging Face Hub metadata lookup for GGUF models."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
import threading
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request

from gguf_run.config import default_config_dir, write_json_atomic
from gguf_run.gguf_meta import GgufMetadata, classify_model_type

HF_API_BASE = "https://huggingface.co/api/models"
HF_ALLOWED_HOST = "huggingface.co"
MAX_HTTP_RESPONSE_BYTES = 512 * 1024  # 512 KiB safety cap
DEFAULT_TIMEOUT_SECONDS = 1.5
MAX_UNCACHED_LOOKUPS_PER_RUN = 6
_CACHE_WRITE_LOCK = threading.Lock()
_HEX_HASH_RE = re.compile(r"^[0-9a-f]{16,}$", re.IGNORECASE)
_QUANT_STRIP_RE = re.compile(
    r"[-_. ](?:I?Q[1-8]_[0-9A-Z_]+|BF16|F16|F32|GGUF|TQ[12]_0|MXFP4)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HfModelInfo:
    """Cached metadata fetched from the Hugging Face Hub API."""

    repo_id: str
    pipeline_tag: Optional[str] = None
    model_type: str = "chat"
    tags: tuple[str, ...] = ()


def default_hf_cache_path() -> Path:
    return default_config_dir() / "hf_cache.json"


def _load_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _clean_search_query(meta: GgufMetadata) -> Optional[str]:
    """Build a concise HF search query from a model name, skipping random hashes."""
    raw = meta.display_name.strip()
    if len(raw) < 4 or _HEX_HASH_RE.match(raw):
        raw = meta.path.stem.strip()
    if len(raw) < 4 or _HEX_HASH_RE.match(raw):
        return None
    cleaned = _QUANT_STRIP_RE.sub("", raw)
    cleaned = re.sub(r"[_]+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -.")
    return cleaned if len(cleaned) >= 4 else None


class _SameHostHttpsRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow redirects only within https://huggingface.co/."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme != "https" or (parsed.hostname or "").lower() != HF_ALLOWED_HOST:
            raise urllib.error.URLError(f"Blocked redirect outside {HF_ALLOWED_HOST}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _http_get_json(url: str, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> Any:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https" or (parsed.hostname or "").lower() != HF_ALLOWED_HOST:
        raise ValueError(f"Refused non-HuggingFace URL: {url}")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "gguf-run/0.1 (local-gguf-launcher)"},
        method="GET",
    )
    opener = urllib.request.build_opener(_SameHostHttpsRedirectHandler())
    with opener.open(req, timeout=timeout) as resp:
        if resp.status != 200:
            return None
        raw_bytes = resp.read(MAX_HTTP_RESPONSE_BYTES + 1)
        if len(raw_bytes) > MAX_HTTP_RESPONSE_BYTES:
            return None
        return json.loads(raw_bytes.decode("utf-8", errors="replace"))


def _is_relevant_search_hit(query: str, record: dict[str, Any]) -> bool:
    """Require meaningful token overlap between query and repo_id to prevent cache poisoning."""
    repo_id = str(record.get("id") or record.get("modelId") or "").lower()
    if not repo_id:
        return False
    query_tokens = [t for t in re.split(r"[^a-z0-9]+", query.lower()) if len(t) >= 3]
    if not query_tokens:
        return False
    repo_tokens = set(re.split(r"[^a-z0-9]+", repo_id))
    overlap = sum(1 for tok in query_tokens if tok in repo_tokens or tok in repo_id)
    return overlap >= min(2, len(query_tokens))


def _info_from_hf_record(record: dict[str, Any], meta: GgufMetadata) -> Optional[HfModelInfo]:
    repo_id = record.get("id") or record.get("modelId")
    if not isinstance(repo_id, str) or not repo_id.strip():
        return None
    pipeline_tag = record.get("pipeline_tag")
    pipe_str = pipeline_tag if isinstance(pipeline_tag, str) and pipeline_tag.strip() else None
    raw_tags = record.get("tags")
    tags = tuple(t for t in raw_tags if isinstance(t, str)) if isinstance(raw_tags, list) else ()
    inferred_type = classify_model_type(
        meta.display_name,
        architecture=meta.architecture,
        filename=meta.path.name,
        pipeline_tag=pipe_str,
        tags=tags,
    )
    return HfModelInfo(
        repo_id=repo_id.strip(),
        pipeline_tag=pipe_str,
        model_type=inferred_type,
        tags=tags[:16],
    )


def fetch_hf_model_info(
    meta: GgufMetadata,
    *,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> Optional[HfModelInfo]:
    """Query Hugging Face Hub API for a GGUF model (direct repo_id with search fallback)."""
    if meta.hf_repo:
        try:
            url = f"{HF_API_BASE}/{urllib.parse.quote(meta.hf_repo, safe='/')}"
            record = _http_get_json(url, timeout=timeout)
            if isinstance(record, dict):
                info = _info_from_hf_record(record, meta)
                if info is not None:
                    return info
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
            pass

    query = _clean_search_query(meta)
    if not query:
        return None
    try:
        params = urllib.parse.urlencode({"search": query, "limit": "5"})
        results = _http_get_json(f"{HF_API_BASE}?{params}", timeout=timeout)
        if not isinstance(results, list) or not results:
            return None
        for item in results:
            if isinstance(item, dict) and _is_relevant_search_hit(query, item):
                info = _info_from_hf_record(item, meta)
                if info is not None:
                    return info
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError):
        return None
    return None


def _cache_key(meta: GgufMetadata) -> str:
    if meta.hf_repo:
        return f"repo:{meta.hf_repo.lower()}"
    query = _clean_search_query(meta)
    return f"q:{query.lower()}" if query else f"stem:{meta.path.stem.lower()}"


def enrich_models_with_hf(
    models: list[GgufMetadata],
    *,
    enabled: bool = True,
    cache_path: Optional[Path] = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_lookups: int = MAX_UNCACHED_LOOKUPS_PER_RUN,
    on_progress: Optional[Any] = None,
) -> list[GgufMetadata]:
    """Enrich discovered GGUF models with cached Hugging Face Hub metadata.

    Always applies cached entries instantly. Queries Hugging Face only for
    uncached unique keys up to max_lookups when enabled=True, caching both
    hits and misses so subsequent runs are instant.
    """
    if not models:
        return models

    target_cache = cache_path or default_hf_cache_path()
    cache = _load_cache(target_cache)
    fetched_entries: dict[str, dict[str, Any]] = {}

    if enabled:
        to_fetch: dict[str, GgufMetadata] = {}
        for meta in models:
            key = _cache_key(meta)
            if key not in cache and key not in to_fetch:
                if _clean_search_query(meta) is not None or meta.hf_repo:
                    to_fetch[key] = meta
            if len(to_fetch) >= max_lookups:
                break

        if to_fetch:
            if callable(on_progress):
                on_progress(f"Checking Hugging Face metadata for {len(to_fetch)} new model(s)...")
            workers = min(6, len(to_fetch))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {
                    key: pool.submit(fetch_hf_model_info, meta, timeout=timeout)
                    for key, meta in to_fetch.items()
                }
                for key, fut in future_map.items():
                    try:
                        info = fut.result(timeout=timeout + 1.0)
                    except Exception:
                        info = None
                    if info is not None:
                        entry = {
                            "repo_id": info.repo_id,
                            "pipeline_tag": info.pipeline_tag,
                            "model_type": info.model_type,
                            "tags": list(info.tags),
                        }
                    else:
                        entry = {"not_found": True}
                    cache[key] = entry
                    fetched_entries[key] = entry

            if fetched_entries:
                try:
                    with _CACHE_WRITE_LOCK:
                        merged = _load_cache(target_cache)
                        merged.update(fetched_entries)
                        write_json_atomic(target_cache, merged)
                except OSError:
                    pass

    enriched: list[GgufMetadata] = []
    for meta in models:
        entry = cache.get(_cache_key(meta))
        if isinstance(entry, dict) and isinstance(entry.get("repo_id"), str):
            pipe = entry.get("pipeline_tag")
            tags_raw = entry.get("tags")
            tags = tuple(t for t in tags_raw if isinstance(t, str)) if isinstance(tags_raw, list) else ()
            refined_type = classify_model_type(
                meta.display_name,
                architecture=meta.architecture,
                filename=meta.path.name,
                pipeline_tag=pipe if isinstance(pipe, str) else None,
                tags=tags,
            )
            enriched.append(
                replace(
                    meta,
                    model_type=refined_type,
                    hf_repo=entry["repo_id"],
                )
            )
        else:
            enriched.append(meta)
    return enriched
