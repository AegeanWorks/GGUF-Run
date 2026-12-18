"""Pure-Python GGUF v2/v3 header reader for fast, offline model metadata extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO, Optional

from gguf_run.validation import sanitize_text

GGUF_MAGIC = b"GGUF"
MAX_KV_SCAN = 2048
MAX_STRING_BYTES = 1024 * 1024  # 1 MiB safety cap for single string values
MAX_ARRAY_SKIP_STRING_COUNT = 2_000_000
# Aggregate header budgets: per-item caps alone let a crafted file hold the
# scanner for minutes (~1 s per MB of skipped arrays) or retain gigabytes of
# wanted strings across 2048 KV entries.
MAX_KEY_BYTES = 512
MAX_TOTAL_SKIP_BYTES = 64 * 1024 * 1024
MAX_TOTAL_KEPT_BYTES = 4 * 1024 * 1024
MAX_TOTAL_SKIP_ELEMENTS = 2_000_000
# Header metadata is parsed from an in-memory buffer: skipping a 150k-token
# vocabulary with per-string file reads/seeks took ~0.5 s per model; parsing
# memory is ~100x faster. Start small and grow only when the metadata region
# does not fit.
_HEADER_BUFFER_STEPS = (1 << 20, 4 << 20, 16 << 20, 64 << 20)


class _MemoryCursor:
    """Minimal read-only file-like cursor over an in-memory header buffer."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            tail = self._data[self._pos :]
            self._pos = len(self._data)
            return tail
        chunk = self._data[self._pos : self._pos + size]
        self._pos += len(chunk)
        return chunk

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 2:
            self._pos = len(self._data) + offset
        elif whence == 1:
            self._pos += offset
        else:
            self._pos = offset
        if self._pos < 0:
            self._pos = 0
        return self._pos

    def replace_data(self, data: bytes) -> None:
        """Swap in a (possibly larger) buffer, keeping the cursor position."""
        self._data = data
        if self._pos > len(data):
            self._pos = len(data)

    def skip_string_array(self, count: int, budget: Optional["_HeaderBudget"]) -> None:
        """Advance past `count` length-prefixed strings in one tight loop.

        Skipping a 150k-token vocabulary through the generic per-string helpers
        cost ~0.4 s per model; this in-memory loop is ~10x faster.
        """
        data = self._data
        end = len(data)
        pos = self._pos
        total = 0
        unpack_from = struct.unpack_from
        if budget is not None:
            budget.elements += count
            if budget.elements > MAX_TOTAL_SKIP_ELEMENTS:
                raise ValueError("GGUF header array budget exceeded")
        for _ in range(count):
            if pos + 8 > end:
                raise EOFError("GGUF value extends past end of file")
            length = unpack_from("<Q", data, pos)[0]
            pos += 8
            if length > end - pos:
                raise EOFError("GGUF value extends past end of file")
            pos += length
            total += length
        self._pos = pos
        if budget is not None:
            budget.skip(total)

# GGUF value type tags (ggml / llama.cpp spec)
_TYPE_UINT8 = 0
_TYPE_INT8 = 1
_TYPE_UINT16 = 2
_TYPE_INT16 = 3
_TYPE_UINT32 = 4
_TYPE_INT32 = 5
_TYPE_FLOAT32 = 6
_TYPE_BOOL = 7
_TYPE_STRING = 8
_TYPE_ARRAY = 9
_TYPE_UINT64 = 10
_TYPE_INT64 = 11
_TYPE_FLOAT64 = 12

_SCALAR_STRUCTS: dict[int, tuple[str, int]] = {
    _TYPE_UINT8: ("<B", 1),
    _TYPE_INT8: ("<b", 1),
    _TYPE_UINT16: ("<H", 2),
    _TYPE_INT16: ("<h", 2),
    _TYPE_UINT32: ("<I", 4),
    _TYPE_INT32: ("<i", 4),
    _TYPE_FLOAT32: ("<f", 4),
    _TYPE_BOOL: ("<?", 1),
    _TYPE_UINT64: ("<Q", 8),
    _TYPE_INT64: ("<q", 8),
    _TYPE_FLOAT64: ("<d", 8),
}

# Standard llama.cpp file_type enum names (subset of common GGUF quantizations)
_FILE_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    33: "Q4_0_4_4",
    34: "Q4_0_4_8",
    35: "Q4_0_8_8",
    36: "TQ1_0",
    37: "TQ2_0",
}

_QUANT_RE = re.compile(
    r"(?:^|[-_.])((?:I?Q[1-8]_[0-9A-Z_]+|BF16|F16|F32|TQ[12]_0|MXFP4|Q[2-8]_K(?:_[SML])?))(?=$|[-_.])",
    re.IGNORECASE,
)

_WANTED_SUFFIXES = (
    ".block_count",
    ".context_length",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.sliding_window",
    ".expert_count",
    ".expert_used_count",
)
_WANTED_EXACT = frozenset({
    "general.architecture",
    "general.name",
    "general.file_type",
    "general.quantization_version",
    "general.repo_url",
    "general.base_model.0.repo_url",
    "general.url",
    "general.type",
    "general.basename",
})

_HF_REPO_RE = re.compile(
    r"huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)


def extract_hf_repo_id(url: Optional[str]) -> Optional[str]:
    """Extract 'owner/repo' from a Hugging Face URL if present."""
    if not url:
        return None
    match = _HF_REPO_RE.search(url)
    if not match:
        return None
    repo = match.group(1).rstrip("/")
    owner, _, name = repo.partition("/")
    # Reject dot segments and malformed ids so a crafted general.repo_url cannot
    # steer the HF API request to another same-host path.
    if (
        not owner
        or not name
        or "/" in name
        or owner in (".", "..")
        or name in (".", "..")
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", owner)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
    ):
        return None
    return repo


def classify_model_type(
    name: str,
    architecture: Optional[str] = None,
    filename: str = "",
    pipeline_tag: Optional[str] = None,
    tags: tuple[str, ...] = (),
) -> str:
    """Classify a GGUF model into a concise role: chat, code, vision, reason, embed, image, audio."""
    pipe = (pipeline_tag or "").strip().lower()
    if pipe in ("image-text-to-text", "visual-question-answering", "image-to-text"):
        return "vision"
    if pipe in ("text-to-image", "image-to-image"):
        return "image"
    if pipe in ("feature-extraction", "sentence-similarity"):
        return "embed"
    if pipe in ("text-to-speech", "text-to-audio", "automatic-speech-recognition"):
        return "audio"

    arch = (architecture or "").strip().lower()
    if any(tok in arch for tok in ("flux", "sd3", "sdxl", "diffusion", "qwen_image")):
        return "image"
    if re.search(r"(^|[-_\s.])(vl|vlm|vision|llava|clip|siglip|pixtral|multimodal)($|[-_\s.0-9])", arch):
        return "vision"
    if any(tok in arch for tok in ("bert", "nomic", "bge", "embed")) or re.fullmatch(r"e5", arch):
        return "embed"
    if any(tok in arch for tok in ("whisper", "kokoro", "musicgen", "bark", "tts", "audio")):
        return "audio"

    blob = " ".join([name, filename, arch, " ".join(tags)]).lower()
    if any(tok in blob for tok in ("flux", "qwen-image", "qwen_image", "sdxl", "stable-diffusion", "text-to-image")):
        return "image"
    if any(tok in blob for tok in ("kokoro", "musicgen", "whisper", "tts", "text-to-speech", "audio")):
        return "audio"
    if any(tok in blob for tok in ("embed", "bge-", "e5-", "rerank", "nomic-embed")):
        return "embed"
    if re.search(r"(^|[-_\s.])(vl|vlm|vision|llava|pixtral|multimodal)($|[-_\s.0-9])", blob):
        return "vision"
    if re.search(
        r"(^|[-_\s.])(code|coding|coder|codellama|starcoder|deepseek-coder)($|[-_\s.0-9])",
        blob,
    ):
        return "code"
    if re.search(r"(^|[-_\s.])(r1|qwq|reason|reasoning|think|thinking)($|[-_\s.])", blob):
        return "reason"
    return "chat"


@dataclass(frozen=True)
class GgufMetadata:
    """Extracted GGUF model metadata used for display and KV-cache VRAM sizing."""

    path: Path
    file_size_bytes: int
    display_name: str
    architecture: Optional[str] = None
    quantization: Optional[str] = None
    model_type: str = "chat"
    hf_repo: Optional[str] = None
    block_count: Optional[int] = None
    context_length: Optional[int] = None
    embedding_length: Optional[int] = None
    head_count: Optional[int] = None
    head_count_kv: Optional[int] = None
    key_length: Optional[int] = None
    value_length: Optional[int] = None
    sliding_window: Optional[int] = None
    expert_count: Optional[int] = None
    expert_used_count: Optional[int] = None
    header_parsed: bool = False

    @property
    def file_size_gb(self) -> float:
        return self.file_size_bytes / (1024 ** 3)

    @property
    def effective_head_dim_k(self) -> Optional[int]:
        if self.key_length and self.key_length > 0:
            return self.key_length
        if self.embedding_length and self.head_count and self.head_count > 0:
            return self.embedding_length // self.head_count
        return None

    @property
    def effective_head_dim_v(self) -> Optional[int]:
        if self.value_length and self.value_length > 0:
            return self.value_length
        return self.effective_head_dim_k


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError("Unexpected EOF while reading GGUF header")
    return data


def _read_u64(stream: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(stream, 8))[0]


def _read_u32(stream: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(stream, 4))[0]


def _bounded_seek(stream: BinaryIO, offset: int, end: Optional[int] = None) -> None:
    """Seek forward `offset` bytes, refusing to pass `end` (the file size).

    `end` is passed in by the header scanner so skipping thousands of tokenizer
    strings does not seek to EOF and back on every string (which made scanning
    large-vocabulary models take tens of seconds).
    """
    if offset < 0:
        raise ValueError("Negative GGUF seek offset")
    pos = stream.tell()
    if end is None:
        stream.seek(0, 2)
        end = stream.tell()
        stream.seek(pos)
    if pos + offset > end:
        raise EOFError("GGUF value extends past end of file")
    stream.seek(offset, 1)


class _HeaderBudget:
    """Aggregate limits for one GGUF header scan."""

    def __init__(self) -> None:
        self.skip_bytes = 0
        self.kept_bytes = 0
        self.elements = 0

    def skip(self, count: int) -> None:
        self.skip_bytes += count
        if self.skip_bytes > MAX_TOTAL_SKIP_BYTES:
            raise ValueError("GGUF header skip budget exceeded")

    def keep(self, count: int) -> None:
        self.kept_bytes += count
        if self.kept_bytes > MAX_TOTAL_KEPT_BYTES:
            raise ValueError("GGUF header metadata budget exceeded")

    def element(self) -> None:
        self.elements += 1
        if self.elements > MAX_TOTAL_SKIP_ELEMENTS:
            raise ValueError("GGUF header array budget exceeded")


def _read_string(
    stream: BinaryIO,
    *,
    keep: bool,
    budget: Optional[_HeaderBudget] = None,
    max_length: int = MAX_STRING_BYTES,
    end: Optional[int] = None,
) -> Optional[str]:
    length = _read_u64(stream)
    if length > max_length:
        # Oversized strings are never kept, but the stream must still advance
        # past their bytes or every later field would be read at the wrong
        # offset.
        if budget is not None:
            budget.skip(length)
        _bounded_seek(stream, length, end)
        return None
    if not keep:
        if budget is not None:
            budget.skip(length)
        _bounded_seek(stream, length, end)
        return None
    if budget is not None:
        budget.keep(length)
    raw = _read_exact(stream, length)
    return raw.decode("utf-8", errors="replace")


def _skip_value(
    stream: BinaryIO,
    value_type: int,
    _depth: int = 0,
    budget: Optional[_HeaderBudget] = None,
    end: Optional[int] = None,
) -> None:
    if _depth > 8:
        raise ValueError("GGUF nested array depth exceeded")
    if value_type in _SCALAR_STRUCTS:
        _, size = _SCALAR_STRUCTS[value_type]
        if budget is not None:
            budget.skip(size)
        _bounded_seek(stream, size, end)
        return
    if value_type == _TYPE_STRING:
        _read_string(stream, keep=False, budget=budget, end=end)
        return
    if value_type == _TYPE_ARRAY:
        elem_type = _read_u32(stream)
        count = _read_u64(stream)
        if elem_type in _SCALAR_STRUCTS:
            if count > MAX_ARRAY_SKIP_STRING_COUNT * 8:
                raise ValueError(f"GGUF scalar array too large: {count}")
            _, size = _SCALAR_STRUCTS[elem_type]
            if budget is not None:
                budget.skip(size * count)
            _bounded_seek(stream, size * count, end)
            return
        if elem_type == _TYPE_STRING:
            if count > MAX_ARRAY_SKIP_STRING_COUNT:
                raise ValueError(f"GGUF string array too large: {count}")
            if isinstance(stream, _MemoryCursor):
                stream.skip_string_array(count, budget)
                return
            for _ in range(count):
                if budget is not None:
                    budget.element()
                _read_string(stream, keep=False, budget=budget, end=end)
            return
        if elem_type == _TYPE_ARRAY:
            if count > 1024:
                raise ValueError(f"GGUF nested array too large: {count}")
            for _ in range(count):
                if budget is not None:
                    budget.element()
                _skip_value(
                    stream, _TYPE_ARRAY, _depth=_depth + 1, budget=budget, end=end
                )
            return
        raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
    raise ValueError(f"Unsupported GGUF value type: {value_type}")


def _read_value(
    stream: BinaryIO,
    value_type: int,
    budget: Optional[_HeaderBudget] = None,
    end: Optional[int] = None,
) -> Any:
    if value_type in _SCALAR_STRUCTS:
        fmt, size = _SCALAR_STRUCTS[value_type]
        return struct.unpack(fmt, _read_exact(stream, size))[0]
    if value_type == _TYPE_STRING:
        return _read_string(stream, keep=True, budget=budget, end=end)
    if value_type == _TYPE_ARRAY:
        _skip_value(stream, _TYPE_ARRAY, budget=budget, end=end)
        return None
    raise ValueError(f"Unsupported GGUF value type: {value_type}")


def _is_wanted_key(key: str) -> bool:
    if key in _WANTED_EXACT:
        return True
    return key.endswith(_WANTED_SUFFIXES)


def _infer_quant_from_filename(path: Path) -> Optional[str]:
    match = _QUANT_RE.search(path.stem)
    if match:
        return match.group(1).upper()
    return None


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


class _HeaderParser:
    """Resumable in-memory GGUF KV header parser.

    `feed(buffer)` parses as many KV entries as the buffer holds. When it runs
    out of buffer it rewinds the cursor to the start of the unfinished entry
    and keeps the parsed kv dict, cursor and budget, so feeding a larger buffer
    continues from that entry instead of reparsing from byte 0 (the previous
    implementation re-read and re-parsed up to 64 MiB on every growth step).
    Format/budget errors are permanent: `malformed` is set and growth stops.
    """

    def __init__(self) -> None:
        self._cursor = _MemoryCursor(b"")
        self._header_parsed = False
        self._position = 0
        self._limit = 0
        self.kv: dict[str, Any] = {}
        self.budget = _HeaderBudget()
        self.header_ok = True
        self.malformed = False
        self.completed = False

    def feed(self, buffer: bytes) -> None:
        self._cursor.replace_data(buffer)
        if self.malformed or self.completed:
            return
        stream = self._cursor
        end = len(buffer)
        if not self._header_parsed:
            if end < 24:
                return
            try:
                magic = _read_exact(stream, 4)
                version = _read_u32(stream)
                _tensor_count = _read_u64(stream)
                kv_count = _read_u64(stream)
            except (EOFError, ValueError, struct.error):
                # The 24-byte preamble is fixed-size: once the buffer holds 24
                # bytes a parse failure means the file is malformed, not short.
                self.header_ok = False
                self.malformed = True
                return
            if magic != GGUF_MAGIC or version not in (2, 3):
                self.header_ok = False
                self.malformed = True
                return
            self._limit = min(kv_count, MAX_KV_SCAN)
            self._header_parsed = True
        while self._position < self._limit:
            start_pos = stream.tell()
            saved = (self.budget.skip_bytes, self.budget.kept_bytes, self.budget.elements)
            try:
                key = _read_string(
                    stream,
                    keep=True,
                    budget=self.budget,
                    max_length=MAX_KEY_BYTES,
                    end=end,
                )
                value_type = _read_u32(stream)
                if key is not None and _is_wanted_key(key):
                    self.kv[key] = _read_value(
                        stream, value_type, budget=self.budget, end=end
                    )
                else:
                    _skip_value(stream, value_type, budget=self.budget, end=end)
            except EOFError:
                # Buffer (or file) ends mid-entry: rewind and wait for a larger
                # buffer; a truly truncated file stays incomplete and is salvaged.
                stream.seek(start_pos)
                (
                    self.budget.skip_bytes,
                    self.budget.kept_bytes,
                    self.budget.elements,
                ) = saved
                return
            except (ValueError, struct.error):
                self.malformed = True
                return
            self._position += 1
        self.completed = True


def _scan_kv_header(buffer: bytes) -> tuple[dict[str, Any], bool, bool]:
    """One-shot parse of a header buffer (kept for callers/tests)."""
    parser = _HeaderParser()
    parser.feed(buffer)
    return parser.kv, parser.header_ok, parser.completed


def read_gguf_metadata(path: Path) -> GgufMetadata:
    """Read GGUF header metadata with safe fallback to filename/size heuristics."""
    try:
        file_size = path.stat().st_size if path.exists() else 0
    except OSError:
        file_size = 0
    fallback_quant = _infer_quant_from_filename(path)
    fallback_name = sanitize_text(path.stem)
    fallback = GgufMetadata(
        path=path,
        file_size_bytes=file_size,
        display_name=fallback_name,
        quantization=fallback_quant,
        model_type=classify_model_type(fallback_name, filename=path.name),
        header_parsed=False,
    )
    if not path.is_file() or file_size < 24:
        return fallback

    parser = _HeaderParser()
    try:
        with path.open("rb") as stream:
            buffer = b""
            for step in _HEADER_BUFFER_STEPS:
                want = min(file_size, step)
                if want > len(buffer):
                    # Append only the new bytes; never re-read the prefix.
                    stream.seek(len(buffer))
                    chunk = stream.read(want - len(buffer))
                    if not chunk:
                        return fallback
                    buffer += chunk
                if len(buffer) < 24:
                    continue
                parser.feed(buffer)
                if not parser.header_ok:
                    return fallback
                if (
                    parser.completed
                    or parser.malformed
                    or len(buffer) >= file_size
                ):
                    break
    except (OSError, ValueError, struct.error):
        if not parser.kv:
            return fallback
    kv = parser.kv

    arch = kv.get("general.architecture")
    arch_str = arch if isinstance(arch, str) and arch else None
    prefix = f"{arch_str}." if arch_str else ""

    def _arch_int(suffix: str) -> Optional[int]:
        if prefix:
            val = _as_int(kv.get(f"{prefix}{suffix}"))
            if val is not None:
                return val
            for key, val in kv.items():
                if key.startswith(prefix) and key.endswith(f".{suffix}"):
                    parsed = _as_int(val)
                    if parsed is not None:
                        return parsed
            return None
        for key, val in kv.items():
            if key.endswith(f".{suffix}"):
                parsed = _as_int(val)
                if parsed is not None:
                    return parsed
        return None

    name_val = kv.get("general.name")
    display_name = (
        sanitize_text(name_val.strip())
        if isinstance(name_val, str) and name_val.strip()
        else fallback_name
    )

    file_type = kv.get("general.file_type")
    quant = _FILE_TYPE_NAMES.get(file_type) if isinstance(file_type, int) else None
    if not quant:
        quant = fallback_quant

    hf_repo = None
    for url_key in ("general.repo_url", "general.base_model.0.repo_url", "general.url"):
        raw_url = kv.get(url_key)
        if isinstance(raw_url, str):
            hf_repo = extract_hf_repo_id(raw_url)
            if hf_repo:
                break

    model_type = classify_model_type(
        display_name,
        architecture=arch_str,
        filename=path.name,
    )

    return GgufMetadata(
        path=path,
        file_size_bytes=file_size,
        display_name=display_name,
        architecture=arch_str,
        quantization=quant,
        model_type=model_type,
        hf_repo=hf_repo,
        block_count=_arch_int("block_count"),
        context_length=_arch_int("context_length"),
        embedding_length=_arch_int("embedding_length"),
        head_count=_arch_int("attention.head_count"),
        head_count_kv=_arch_int("attention.head_count_kv"),
        key_length=_arch_int("attention.key_length"),
        value_length=_arch_int("attention.value_length"),
        sliding_window=_arch_int("attention.sliding_window"),
        expert_count=_arch_int("expert_count"),
        expert_used_count=_arch_int("expert_used_count"),
        header_parsed=True,
    )
