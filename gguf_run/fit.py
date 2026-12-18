"""VRAM and RAM fit estimation for GGUF models using exact KV-cache math."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from gguf_run.gguf_meta import GgufMetadata
from gguf_run.hardware import HardwareInfo

# Runtime compute-graph & CUDA/Vulkan context overhead in GB
BASE_RUNTIME_OVERHEAD_GB = 0.5
# Default KV cache element size: FP16 = 2 bytes per element.
DEFAULT_KV_BYTES_PER_ELEM = 2.0
# Element sizes after the chosen KV cache type (llama.cpp block sizes):
# f16 = 2 B, q8_0 = 34 B / 32 elements, q4_0 = 18 B / 32 elements. Weight
# quantization (e.g. Q4_K_M in the filename) does NOT change the KV cache type;
# llama-server keeps KV in f16 unless --cache-type-k/-v is passed.
KV_BYTES_PER_ELEM_BY_TYPE = {
    "f16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}


def kv_bytes_per_elem_for(kv_cache_type: str) -> float:
    """Bytes per KV cache element for f16, q8_0 or q4_0 (unknown -> f16)."""
    return KV_BYTES_PER_ELEM_BY_TYPE.get(kv_cache_type, DEFAULT_KV_BYTES_PER_ELEM)


@dataclass(frozen=True)
class FitEstimate:
    """Memory footprint and hardware fit verdict for a GGUF model at a target context."""

    weights_gb: float
    kv_cache_gb: float
    overhead_gb: float
    total_gb: float
    status: str  # fits_vram | needs_vram_freed | partial_offload | cpu_only | may_not_fit
    status_label: str
    recommended_gpu_layers: int
    max_fit_context: Optional[int]
    exact_kv: bool


def estimate_kv_cache_gb(
    meta: GgufMetadata,
    context_length: int,
    kv_bytes_per_elem: Optional[float] = None,
    kv_cache_type: str = "f16",
) -> tuple[float, bool]:
    """Estimate KV cache footprint in GB.

    Formula (matching llama.cpp / ggufit / llmfit):
      bytes = n_layers * n_kv_heads * (head_dim_k + head_dim_v) * effective_ctx * kv_bytes_per_elem
    `kv_bytes_per_elem` overrides the per-element size; otherwise it comes from
    `kv_cache_type` (f16, q8_0, q4_0). Falls back to a conservative heuristic
    when header metadata is absent.
    """
    if kv_bytes_per_elem is None:
        kv_bytes_per_elem = kv_bytes_per_elem_for(kv_cache_type)
    ctx = max(512, context_length)
    n_layers = meta.block_count
    n_kv_heads = meta.head_count_kv or meta.head_count
    dim_k = meta.effective_head_dim_k
    dim_v = meta.effective_head_dim_v

    if n_layers and n_kv_heads and dim_k and dim_v:
        effective_ctx = min(ctx, meta.sliding_window) if meta.sliding_window else ctx
        kv_bytes = n_layers * n_kv_heads * (dim_k + dim_v) * effective_ctx * kv_bytes_per_elem
        return kv_bytes / (1024 ** 3), True

    # Conservative fallback heuristic when GGUF header metadata is missing
    heuristic_gb = (ctx / 16384.0) * max(0.35, min(1.5, meta.file_size_gb * 0.08))
    return heuristic_gb, False


def _max_context_for_budget(
    meta: GgufMetadata,
    budget_gb: float,
    kv_bytes_per_elem: Optional[float] = None,
    kv_cache_type: str = "f16",
) -> Optional[int]:
    """Compute the largest power-of-two/standard context that fits in budget_gb."""
    if kv_bytes_per_elem is None:
        kv_bytes_per_elem = kv_bytes_per_elem_for(kv_cache_type)
    available_for_kv = budget_gb - meta.file_size_gb - BASE_RUNTIME_OVERHEAD_GB
    if available_for_kv <= 0.0:
        return None
    probe_ctx = 1024
    if meta.sliding_window and meta.sliding_window > 0:
        probe_ctx = min(probe_ctx, meta.sliding_window)
    kv_probe, _ = estimate_kv_cache_gb(
        meta, probe_ctx, kv_bytes_per_elem=kv_bytes_per_elem, kv_cache_type=kv_cache_type
    )
    if kv_probe <= 0.0:
        return meta.context_length
    raw_tokens = int((available_for_kv / kv_probe) * probe_ctx)
    if meta.context_length:
        raw_tokens = min(raw_tokens, meta.context_length)
    # Snap down to a clean multiple of 512 (or 1024 for >=2048)
    step = 1024 if raw_tokens >= 2048 else 512
    snapped = (raw_tokens // step) * step
    return snapped if snapped >= 512 else None


def estimate_fit(
    meta: GgufMetadata,
    hw: HardwareInfo,
    context_length: int = 16384,
    kv_bytes_per_elem: Optional[float] = None,
    kv_cache_type: str = "f16",
) -> FitEstimate:
    """Evaluate whether a GGUF model fits on the detected hardware at context_length."""
    if kv_bytes_per_elem is None:
        kv_bytes_per_elem = kv_bytes_per_elem_for(kv_cache_type)
    weights_gb = round(meta.file_size_gb, 2)
    kv_raw, exact_kv = estimate_kv_cache_gb(
        meta, context_length, kv_bytes_per_elem=kv_bytes_per_elem, kv_cache_type=kv_cache_type
    )
    kv_gb = round(kv_raw, 2)
    overhead_gb = BASE_RUNTIME_OVERHEAD_GB
    total_gb = round(weights_gb + kv_gb + overhead_gb, 2)

    full_offload = 99 if meta.block_count is None else meta.block_count + 1

    if hw.free_vram_gb >= total_gb and hw.total_vram_gb > 0:
        max_ctx = _max_context_for_budget(meta, hw.free_vram_gb, kv_bytes_per_elem=kv_bytes_per_elem, kv_cache_type=kv_cache_type)
        return FitEstimate(
            weights_gb=weights_gb,
            kv_cache_gb=kv_gb,
            overhead_gb=overhead_gb,
            total_gb=total_gb,
            status="fits_vram",
            status_label="fits in VRAM",
            recommended_gpu_layers=full_offload,
            max_fit_context=max_ctx,
            exact_kv=exact_kv,
        )

    if hw.total_vram_gb >= total_gb and hw.total_vram_gb > 0:
        max_ctx = _max_context_for_budget(meta, hw.total_vram_gb, kv_bytes_per_elem=kv_bytes_per_elem, kv_cache_type=kv_cache_type)
        return FitEstimate(
            weights_gb=weights_gb,
            kv_cache_gb=kv_gb,
            overhead_gb=overhead_gb,
            total_gb=total_gb,
            status="needs_vram_freed",
            status_label="needs VRAM freed",
            recommended_gpu_layers=full_offload,
            max_fit_context=max_ctx,
            exact_kv=exact_kv,
        )

    # Partial GPU offload + RAM spill (non-unified GPU with meaningful free VRAM)
    combined_free = hw.free_vram_gb + hw.free_ram_gb
    if not hw.unified_memory and hw.free_vram_gb >= 1.5 and combined_free >= total_gb and weights_gb > 0:
        max_ctx = _max_context_for_budget(meta, combined_free, kv_bytes_per_elem=kv_bytes_per_elem, kv_cache_type=kv_cache_type)
        if meta.block_count is None:
            # Without header layer counts there is no safe partial-offload
            # number to emit; report the CPU/RAM verdict instead of a
            # "partial GPU" label paired with ngl=0.
            return FitEstimate(
                weights_gb=weights_gb,
                kv_cache_gb=kv_gb,
                overhead_gb=overhead_gb,
                total_gb=total_gb,
                status="cpu_only",
                status_label="CPU/RAM only (unknown layers)",
                recommended_gpu_layers=0,
                max_fit_context=max_ctx,
                exact_kv=exact_kv,
            )
        vram_for_weights = max(0.0, hw.free_vram_gb - kv_gb - overhead_gb)
        fraction = min(0.95, max(0.05, vram_for_weights / weights_gb))
        rec_layers = max(1, int(meta.block_count * fraction))
        return FitEstimate(
            weights_gb=weights_gb,
            kv_cache_gb=kv_gb,
            overhead_gb=overhead_gb,
            total_gb=total_gb,
            status="partial_offload",
            status_label=f"partial GPU ({rec_layers}L)",
            recommended_gpu_layers=rec_layers,
            max_fit_context=max_ctx,
            exact_kv=exact_kv,
        )

    if hw.free_ram_gb >= total_gb:
        max_ctx = _max_context_for_budget(meta, hw.free_ram_gb, kv_bytes_per_elem=kv_bytes_per_elem, kv_cache_type=kv_cache_type)
        return FitEstimate(
            weights_gb=weights_gb,
            kv_cache_gb=kv_gb,
            overhead_gb=overhead_gb,
            total_gb=total_gb,
            status="cpu_only",
            status_label="CPU/RAM only",
            recommended_gpu_layers=0,
            max_fit_context=max_ctx,
            exact_kv=exact_kv,
        )

    return FitEstimate(
        weights_gb=weights_gb,
        kv_cache_gb=kv_gb,
        overhead_gb=overhead_gb,
        total_gb=total_gb,
        status="may_not_fit",
        status_label="may not fit",
        recommended_gpu_layers=0,
        max_fit_context=None,
        exact_kv=exact_kv,
    )
