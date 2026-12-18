"""Unit tests for VRAM/RAM fit estimation and hardware parsing."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gguf_run import hardware
from gguf_run.fit import (
    _max_context_for_budget,
    estimate_fit,
    estimate_kv_cache_gb,
    kv_bytes_per_elem_for,
)
from gguf_run.gguf_meta import GgufMetadata
from gguf_run.hardware import (
    HardwareInfo,
    _detect_vram_nvidia_smi,
    _detect_vram_rocm_smi,
    detect_hardware,
    parse_llama_list_devices,
)


class TestFitAndHardware(unittest.TestCase):
    def setUp(self) -> None:
        hardware._clear_hardware_cache()
        self.addCleanup(hardware._clear_hardware_cache)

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

    def test_parse_llama_list_devices_fallback_units(self) -> None:
        self.assertIsNone(parse_llama_list_devices(""))
        self.assertIsNone(parse_llama_list_devices("no devices here"))
        gib = "Vulkan0: Test GPU 8 GiB, 6 GiB free\n"
        parsed = parse_llama_list_devices(gib)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed[0], "Test GPU")
        self.assertAlmostEqual(parsed[1], 8.0, places=2)
        self.assertAlmostEqual(parsed[2], 6.0, places=2)
        gb = "Vulkan0: Big Card total 16 GB, free 12 GB\n"
        parsed_gb = parse_llama_list_devices(gb)
        self.assertIsNotNone(parsed_gb)
        assert parsed_gb is not None
        self.assertAlmostEqual(parsed_gb[1], 16.0, places=2)
        self.assertAlmostEqual(parsed_gb[2], 12.0, places=2)
        mixed = "dev: Small GPU 8 GiB, 4 GiB free\ndev: Large GPU 16 GiB, 10 GiB free\n"
        best = parse_llama_list_devices(mixed)
        assert best is not None
        self.assertEqual(best[0], "Large GPU")

    def test_detect_vram_nvidia_and_rocm_parsers(self) -> None:
        csv = "NVIDIA A, 8192, 7000\nGarbage, x, y\nNVIDIA B, 16384, 12000\n\n"
        with patch("gguf_run.hardware._run_capture", return_value=csv):
            nv = _detect_vram_nvidia_smi()
        self.assertIsNotNone(nv)
        assert nv is not None
        self.assertEqual(nv[0], "NVIDIA B")
        self.assertAlmostEqual(nv[1], 16.0, places=2)
        self.assertAlmostEqual(nv[2], 11.72, places=2)

        with patch("gguf_run.hardware._run_capture", return_value=None):
            self.assertIsNone(_detect_vram_nvidia_smi())
        with patch("gguf_run.hardware._run_capture", return_value="not,a,row\n"):
            self.assertIsNone(_detect_vram_nvidia_smi())

        rocm_csv = "card0,1073741824,1073741824\ncard1,2147483648,1073741824\n"
        with patch("gguf_run.hardware._run_capture", return_value=rocm_csv):
            rocm = _detect_vram_rocm_smi()
        self.assertIsNotNone(rocm)
        assert rocm is not None
        self.assertEqual(rocm[0], "AMD ROCm GPU")
        self.assertAlmostEqual(rocm[1], 2.0, places=2)
        self.assertAlmostEqual(rocm[2], 1.0, places=2)
        with patch("gguf_run.hardware._run_capture", return_value=None):
            self.assertIsNone(_detect_vram_rocm_smi())

    def test_detect_hardware_fallback_chain(self) -> None:
        hardware._clear_hardware_cache()
        with (
            patch("gguf_run.hardware.platform.system", return_value="Linux"),
            patch("gguf_run.hardware._detect_ram_linux", return_value=(32.0, 24.0)),
            patch("gguf_run.hardware._detect_vram_nvidia_smi", return_value=("NV", 8.0, 6.0)),
            patch("gguf_run.hardware._detect_vram_rocm_smi") as rocm,
        ):
            hw = detect_hardware(None)
        self.assertEqual(hw.total_ram_gb, 32.0)
        self.assertEqual(hw.free_ram_gb, 24.0)
        self.assertEqual(hw.vram_source, "nvidia-smi")
        self.assertEqual(hw.gpu_name, "NV")
        rocm.assert_not_called()

        hardware._clear_hardware_cache()
        with (
            patch("gguf_run.hardware.platform.system", return_value="Linux"),
            patch("gguf_run.hardware._detect_ram_linux", return_value=(32.0, 24.0)),
            patch("gguf_run.hardware._detect_vram_nvidia_smi", return_value=None),
            patch("gguf_run.hardware._detect_vram_rocm_smi", return_value=("AMD", 4.0, 3.0)),
        ):
            hw_rocm = detect_hardware(None)
        self.assertEqual(hw_rocm.vram_source, "rocm-smi")
        self.assertEqual(hw_rocm.gpu_name, "AMD")

        hardware._clear_hardware_cache()
        with (
            patch("gguf_run.hardware.platform.system", return_value="Linux"),
            patch("gguf_run.hardware._detect_ram_linux", return_value=(32.0, 24.0)),
            patch("gguf_run.hardware._detect_vram_nvidia_smi", return_value=None),
            patch("gguf_run.hardware._detect_vram_rocm_smi", return_value=None),
        ):
            hw_none = detect_hardware(None)
        self.assertEqual(hw_none.vram_source, "none")
        self.assertEqual(hw_none.total_vram_gb, 0.0)
        self.assertIsNone(hw_none.gpu_name)

        hardware._clear_hardware_cache()
        with tempfile.TemporaryDirectory() as tmp:
            llama = Path(tmp) / "llama-server"
            llama.write_bytes(b"exe")
            device_out = "Vulkan0: From Llama (8192 MiB, 4096 MiB free)\n"
            with (
                patch("gguf_run.hardware.platform.system", return_value="Linux"),
                patch("gguf_run.hardware._detect_ram_linux", return_value=(16.0, 12.0)),
                patch("gguf_run.hardware._run_capture", return_value=device_out) as capture,
                patch("gguf_run.hardware._detect_vram_nvidia_smi", return_value=("NV", 8.0, 6.0)),
            ):
                hw_llama = detect_hardware(llama)
        self.assertEqual(hw_llama.vram_source, "llama-server")
        self.assertEqual(hw_llama.gpu_name, "From Llama")
        self.assertIn("--list-devices", capture.call_args[0][0])

    def test_detect_hardware_apple_unified_memory(self) -> None:
        hardware._clear_hardware_cache()
        with (
            patch("gguf_run.hardware.platform.system", return_value="Darwin"),
            patch("gguf_run.hardware.platform.machine", return_value="arm64"),
            patch("gguf_run.hardware._detect_ram_macos", return_value=(32.0, 12.0)),
            patch("gguf_run.hardware._detect_vram_nvidia_smi") as nv,
        ):
            hw = detect_hardware(None)
        self.assertTrue(hw.unified_memory)
        self.assertEqual(hw.vram_source, "apple-unified")
        self.assertEqual(hw.gpu_name, "Apple Silicon (Unified)")
        self.assertAlmostEqual(hw.total_vram_gb, 24.0, places=2)
        self.assertAlmostEqual(hw.free_vram_gb, 12.0, places=2)
        nv.assert_not_called()

    def test_detect_ram_macos_vm_stat_math(self) -> None:
        outputs = {
            ("sysctl", "-n", "hw.memsize"): "34359738368\n",  # 32 GiB
        }

        def fake_capture(argv, timeout=5.0):
            if argv[0] == "sysctl":
                return outputs[("sysctl", "-n", "hw.memsize")]
            return "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 100.\nPages inactive: 200.\n"

        with patch("gguf_run.hardware._run_capture", side_effect=fake_capture):
            total, free = hardware._detect_ram_macos()
        self.assertAlmostEqual(total, 32.0, places=2)
        expected_free = round((300 * 16384) / (1024 ** 3), 2)
        self.assertAlmostEqual(free, expected_free, places=2)

    def test_fit_exact_values_and_clamps(self) -> None:
        meta = self._sample_meta(size_gb=6.0)
        hw_big = HardwareInfo(total_ram_gb=32.0, free_ram_gb=24.0, total_vram_gb=12.0, free_vram_gb=10.5)
        fit_ok = estimate_fit(meta, hw_big, context_length=16384)
        self.assertEqual(fit_ok.max_fit_context, 32768)

        hw_partial = HardwareInfo(total_ram_gb=32.0, free_ram_gb=24.0, total_vram_gb=4.0, free_vram_gb=3.5)
        fit_partial = estimate_fit(meta, hw_partial, context_length=16384)
        self.assertEqual(fit_partial.recommended_gpu_layers, 9)
        self.assertEqual(fit_partial.status_label, "partial GPU (9L)")

        hw_unified = HardwareInfo(
            total_ram_gb=32.0,
            free_ram_gb=24.0,
            total_vram_gb=2.0,
            free_vram_gb=2.0,
            unified_memory=True,
        )
        fit_unified = estimate_fit(meta, hw_unified, context_length=16384)
        self.assertEqual(fit_unified.status, "cpu_only")
        self.assertEqual(fit_unified.max_fit_context, 32768)

        # Context below 512 clamps to the 512-token floor.
        self.assertAlmostEqual(
            estimate_kv_cache_gb(meta, 128)[0],
            estimate_kv_cache_gb(meta, 512)[0],
            places=6,
        )
        # Budget too small for weights + overhead yields no context.
        self.assertIsNone(_max_context_for_budget(meta, 6.2))
        # Small budget snaps to a 512-multiple; raw tokens around ~1500 -> 1024.
        # available = 6.0 + 0.5 + kv(1024=0.0547) ~= 0.055 -> raw ~1024.
        self.assertEqual(_max_context_for_budget(meta, 6.56), 1024)

    def test_kv_cache_type_scales_estimate_and_fit(self) -> None:
        self.assertEqual(kv_bytes_per_elem_for("f16"), 2.0)
        self.assertAlmostEqual(kv_bytes_per_elem_for("q8_0"), 34.0 / 32.0)
        self.assertAlmostEqual(kv_bytes_per_elem_for("q4_0"), 18.0 / 32.0)
        self.assertEqual(kv_bytes_per_elem_for("bogus"), 2.0)
        meta = self._sample_meta(size_gb=6.0)
        f16, exact16 = estimate_kv_cache_gb(meta, 16384, kv_cache_type="f16")
        q8, exact8 = estimate_kv_cache_gb(meta, 16384, kv_cache_type="q8_0")
        q4, exact4 = estimate_kv_cache_gb(meta, 16384, kv_cache_type="q4_0")
        self.assertTrue(exact16 and exact8 and exact4)
        self.assertAlmostEqual(q8 / f16, (34.0 / 32.0) / 2.0, places=6)
        self.assertAlmostEqual(q4 / f16, (18.0 / 32.0) / 2.0, places=6)

        # A budget that only fits fully in VRAM with a quantized KV cache:
        # f16 total = 6.0 + 0.5 + 0.88 = 7.38 > 7.2, q8 total ~= 6.97 <= 7.2.
        hw = HardwareInfo(total_ram_gb=32.0, free_ram_gb=24.0, total_vram_gb=7.2, free_vram_gb=7.2)
        fit_f16 = estimate_fit(meta, hw, context_length=16384, kv_cache_type="f16")
        fit_q8 = estimate_fit(meta, hw, context_length=16384, kv_cache_type="q8_0")
        self.assertNotEqual(fit_f16.status, "fits_vram")
        self.assertEqual(fit_q8.status, "fits_vram")
        self.assertLess(fit_q8.kv_cache_gb, fit_f16.kv_cache_gb)
        # Explicit kv_bytes_per_elem still overrides.
        override, _ = estimate_kv_cache_gb(meta, 16384, kv_bytes_per_elem=1.0)
        self.assertAlmostEqual(override, f16 / 2.0, places=6)

    def test_parse_system_profiler_vram_and_macos_fallback(self) -> None:
        sample = """Graphics/Displays:

    AMD Radeon Pro 5500M:

      Chipset Model: AMD Radeon Pro 5500M
      Type: GPU
      VRAM (Total): 4096 MB

    Intel Iris Plus Graphics:

      Chipset Model: Intel Iris Plus Graphics
      Type: GPU
      VRAM (Dynamic, Max): 1536 MB
"""
        parsed = hardware._parse_system_profiler_vram(sample)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed[0], "AMD Radeon Pro 5500M")
        self.assertAlmostEqual(parsed[1], 4.0, places=2)
        self.assertAlmostEqual(parsed[2], 3.2, places=2)
        gb_sample = "  Chipset Model: Test GPU\n  VRAM (Total): 8 GB\n"
        gb_parsed = hardware._parse_system_profiler_vram(gb_sample)
        assert gb_parsed is not None
        self.assertAlmostEqual(gb_parsed[1], 8.0, places=2)
        self.assertIsNone(hardware._parse_system_profiler_vram("no vram lines"))
        self.assertIsNone(hardware._parse_system_profiler_vram("  VRAM (Total): 0 MB\n"))

        hardware._clear_hardware_cache()
        with (
            patch("gguf_run.hardware.platform.system", return_value="darwin"),
            patch("gguf_run.hardware.platform.machine", return_value="x86_64"),
            patch("gguf_run.hardware._detect_ram_macos", return_value=(16.0, 10.0)),
            patch("gguf_run.hardware._detect_vram_nvidia_smi", return_value=None),
            patch("gguf_run.hardware._detect_vram_rocm_smi", return_value=None),
            patch("gguf_run.hardware._run_capture", return_value=sample),
        ):
            hw = detect_hardware(None)
        self.assertEqual(hw.vram_source, "system_profiler")
        self.assertEqual(hw.gpu_name, "AMD Radeon Pro 5500M")
        self.assertAlmostEqual(hw.total_vram_gb, 4.0, places=2)
        self.assertFalse(hw.unified_memory)

    def test_detect_hardware_caches_snapshot_within_ttl(self) -> None:
        with (
            patch("gguf_run.hardware.platform.system", return_value="Linux"),
            patch("gguf_run.hardware._detect_ram_linux", return_value=(16.0, 8.0)) as ram,
            patch("gguf_run.hardware._detect_vram_nvidia_smi", return_value=None),
            patch("gguf_run.hardware._detect_vram_rocm_smi", return_value=None),
        ):
            first = detect_hardware(None)
            second = detect_hardware(None)
            self.assertIs(first, second)
            self.assertEqual(ram.call_count, 1)
            forced = detect_hardware(None, force_refresh=True)
            self.assertEqual(ram.call_count, 2)
            self.assertEqual(forced.total_ram_gb, first.total_ram_gb)


if __name__ == "__main__":
    unittest.main()
