"""Unit tests for VRAM/RAM fit estimation and hardware parsing."""

from __future__ import annotations

from pathlib import Path
import unittest

from gguf_run.fit import estimate_fit, estimate_kv_cache_gb
from gguf_run.gguf_meta import GgufMetadata
from gguf_run.hardware import HardwareInfo, parse_llama_list_devices


class TestFitAndHardware(unittest.TestCase):
    def _sample_meta(self, size_gb: float = 4.5, sliding_window: int | None = None) -> GgufMetadata:
        return GgufMetadata(
            path=Path("sample.gguf"),
            file_size_bytes=int(size_gb * (1024 ** 3)),
            display_name="Sample 7B",
            architecture="qwen2",
            quantization="Q4_K_M",
            block_count=28,
            context_length=32768,
            embedding_length=3584,
            head_count=28,
            head_count_kv=4,
            key_length=128,
            value_length=128,
            sliding_window=sliding_window,
            header_parsed=True,
        )

    def test_exact_kv_cache_math_and_sliding_window(self) -> None:
        meta = self._sample_meta()
        kv_gb, exact = estimate_kv_cache_gb(meta, 16384)
        self.assertTrue(exact)
        # 28 * 4 * (128 + 128) * 16384 * 2 bytes = 939,524,096 bytes ~= 0.875 GiB
        self.assertAlmostEqual(kv_gb, 0.875, places=3)

        sw_meta = self._sample_meta(sliding_window=4096)
        sw_kv_gb, sw_exact = estimate_kv_cache_gb(sw_meta, 16384)
        self.assertTrue(sw_exact)
        self.assertAlmostEqual(sw_kv_gb, 0.875 / 4.0, places=3)

    def test_fit_verdicts(self) -> None:
        meta = self._sample_meta(size_gb=6.0)

        # Fits cleanly in VRAM
        hw_big = HardwareInfo(total_ram_gb=32.0, free_ram_gb=24.0, total_vram_gb=12.0, free_vram_gb=10.5)
        fit_ok = estimate_fit(meta, hw_big, context_length=16384)
        self.assertEqual(fit_ok.status, "fits_vram")
        self.assertEqual(fit_ok.recommended_gpu_layers, 29)
        self.assertIsNotNone(fit_ok.max_fit_context)

        # Needs VRAM freed (max_fit_context must use total_vram_gb, not constrained free_vram_gb)
        hw_busy = HardwareInfo(total_ram_gb=32.0, free_ram_gb=24.0, total_vram_gb=12.0, free_vram_gb=4.0)
        fit_busy = estimate_fit(meta, hw_busy, context_length=16384)
        self.assertEqual(fit_busy.status, "needs_vram_freed")
        self.assertIsNotNone(fit_busy.max_fit_context)
        assert fit_busy.max_fit_context is not None
        self.assertGreaterEqual(fit_busy.max_fit_context, 16384)

        # Partial GPU offload
        hw_small_gpu = HardwareInfo(total_ram_gb=32.0, free_ram_gb=24.0, total_vram_gb=4.0, free_vram_gb=3.5)
        fit_partial = estimate_fit(meta, hw_small_gpu, context_length=16384)
        self.assertEqual(fit_partial.status, "partial_offload")
        self.assertGreater(fit_partial.recommended_gpu_layers, 0)
        self.assertLess(fit_partial.recommended_gpu_layers, 28)

        # CPU/RAM only
        hw_cpu = HardwareInfo(total_ram_gb=32.0, free_ram_gb=20.0, total_vram_gb=0.0, free_vram_gb=0.0)
        fit_cpu = estimate_fit(meta, hw_cpu, context_length=16384)
        self.assertEqual(fit_cpu.status, "cpu_only")
        self.assertEqual(fit_cpu.recommended_gpu_layers, 0)

        # May not fit
        hw_tiny = HardwareInfo(total_ram_gb=8.0, free_ram_gb=3.0, total_vram_gb=0.0, free_vram_gb=0.0)
        fit_no = estimate_fit(meta, hw_tiny, context_length=16384)
        self.assertEqual(fit_no.status, "may_not_fit")

    def test_unknown_layers_do_not_claim_partial_offload_with_ngl_zero(self) -> None:
        meta = GgufMetadata(
            path=Path("mystery.gguf"),
            file_size_bytes=int(6.0 * (1024 ** 3)),
            display_name="Mystery",
            quantization="Q4_K_M",
            header_parsed=False,
        )
        hw = HardwareInfo(total_ram_gb=32.0, free_ram_gb=24.0, total_vram_gb=4.0, free_vram_gb=3.5)
        fit = estimate_fit(meta, hw, context_length=16384)
        self.assertEqual(fit.status, "cpu_only")
        self.assertEqual(fit.recommended_gpu_layers, 0)
        self.assertIn("unknown layers", fit.status_label)

    def test_parse_llama_list_devices(self) -> None:
        sample = (
            "Available devices:\n"
            "  Vulkan0: AMD Radeon RX 7800 XT (16368 MiB, 14200 MiB free)\n"
            "  Vulkan1: AMD Radeon Graphics (512 MiB, 400 MiB free)\n"
        )
        parsed = parse_llama_list_devices(sample)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        name, total_gb, free_gb = parsed
        self.assertEqual(name, "AMD Radeon RX 7800 XT")
        self.assertAlmostEqual(total_gb, 15.98, places=2)
        self.assertAlmostEqual(free_gb, 13.87, places=2)


if __name__ == "__main__":
    unittest.main()
