"""Pure-Python GGUF v2/v3 header reader for fast, offline model metadata extraction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import struct
from typing import Any, BinaryIO, Optional

GGUF_MAGIC = b"GGUF"
MAX_KV_SCAN = 2048
MAX_STRING_BYTES = 1024 * 1024  # 1 MiB safety cap for single string values
MAX_ARRAY_SKIP_STRING_COUNT = 2_000_000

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
    return match.group(1).rstrip("/")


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


def _bounded_seek(stream: BinaryIO, offset: int) -> None:
    if offset < 0:
        raise ValueError("Negative GGUF seek offset")
    pos = stream.tell()
    stream.seek(0, 2)
    end = stream.tell()
    stream.seek(pos)
    if pos + offset > end:
        raise EOFError("GGUF value extends past end of file")
    stream.seek(offset, 1)


def _read_string(stream: BinaryIO, *, keep: bool) -> Optional[str]:
    length = _read_u64(stream)
    if length > MAX_STRING_BYTES:
        # Oversized strings are never kept, but the stream must still advance
        # past their bytes or every later field would be read at the wrong
        # offset.
        _bounded_seek(stream, length)
        return None
    if not keep:
        _bounded_seek(stream, length)
        return None
    raw = _read_exact(stream, length)
    return raw.decode("utf-8", errors="replace")


def _skip_value(stream: BinaryIO, value_type: int, _depth: int = 0) -> None:
    if _depth > 8:
        raise ValueError("GGUF nested array depth exceeded")
    if value_type in _SCALAR_STRUCTS:
        _, size = _SCALAR_STRUCTS[value_type]
        _bounded_seek(stream, size)
        return
    if value_type == _TYPE_STRING:
        _read_string(stream, keep=False)
        return
    if value_type == _TYPE_ARRAY:
        elem_type = _read_u32(stream)
        count = _read_u64(stream)
        if elem_type in _SCALAR_STRUCTS:
            if count > MAX_ARRAY_SKIP_STRING_COUNT * 8:
                raise ValueError(f"GGUF scalar array too large: {count}")
            _, size = _SCALAR_STRUCTS[elem_type]
            _bounded_seek(stream, size * count)
            return
        if elem_type == _TYPE_STRING:
            if count > MAX_ARRAY_SKIP_STRING_COUNT:
                raise ValueError(f"GGUF string array too large: {count}")
            for _ in range(count):
                _read_string(stream, keep=False)
            return
        if elem_type == _TYPE_ARRAY:
            if count > 1024:
                raise ValueError(f"GGUF nested array too large: {count}")
            for _ in range(count):
                _skip_value(stream, _TYPE_ARRAY, _depth=_depth + 1)
            return
        raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
    raise ValueError(f"Unsupported GGUF value type: {value_type}")


def _read_value(stream: BinaryIO, value_type: int) -> Any:
    if value_type in _SCALAR_STRUCTS:
        fmt, size = _SCALAR_STRUCTS[value_type]
        return struct.unpack(fmt, _read_exact(stream, size))[0]
    if value_type == _TYPE_STRING:
        return _read_string(stream, keep=True)
    if value_type == _TYPE_ARRAY:
        _skip_value(stream, _TYPE_ARRAY)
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


def read_gguf_metadata(path: Path) -> GgufMetadata:
    """Read GGUF header metadata with safe fallback to filename/size heuristics."""
    try:
        file_size = path.stat().st_size if path.exists() else 0
    except OSError:
        file_size = 0
    fallback_quant = _infer_quant_from_filename(path)
    fallback = GgufMetadata(
        path=path,
        file_size_bytes=file_size,
        display_name=path.stem,
        quantization=fallback_quant,
        model_type=classify_model_type(path.stem, filename=path.name),
        header_parsed=False,
    )
    if not path.is_file() or file_size < 24:
        return fallback

    kv: dict[str, Any] = {}
    try:
        with path.open("rb") as stream:
            magic = _read_exact(stream, 4)
            if magic != GGUF_MAGIC:
                return fallback
            version = _read_u32(stream)
            if version not in (2, 3):
                return fallback
            _tensor_count = _read_u64(stream)
            kv_count = _read_u64(stream)
            limit = min(kv_count, MAX_KV_SCAN)
            for _ in range(limit):
                try:
                    key = _read_string(stream, keep=True)
                    value_type = _read_u32(stream)
                    if key is not None and _is_wanted_key(key):
                        kv[key] = _read_value(stream, value_type)
                    else:
                        _skip_value(stream, value_type)
                except (EOFError, ValueError, struct.error):
                    break
    except (OSError, EOFError, ValueError, struct.error):
        if not kv:
            return fallback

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
    display_name = name_val.strip() if isinstance(name_val, str) and name_val.strip() else path.stem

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
