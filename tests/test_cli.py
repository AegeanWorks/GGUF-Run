"""Unit and CLI integration tests for gguf_run.cli."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from gguf_run.cli import format_ctx, main, parse_context_value, resolve_model_choice
from gguf_run.gguf_meta import read_gguf_metadata
from gguf_run.hardware import HardwareInfo
from tests.test_gguf_meta import _pack_gguf_str, build_synthetic_gguf


class TestCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)

    def test_parse_and_format_context(self) -> None:
        self.assertEqual(parse_context_value("16384"), 16384)
        self.assertEqual(parse_context_value("32k"), 32768)
        self.assertEqual(parse_context_value("64K"), 65536)
        self.assertIsNone(parse_context_value("128"))
        self.assertIsNone(parse_context_value("abc"))
        self.assertEqual(format_ctx(16384), "16k")
        self.assertEqual(format_ctx(None), "-")

    def test_list_json_output(self) -> None:
        payload = build_synthetic_gguf([
            ("general.architecture", 8, _pack_gguf_str("llama")),
            ("general.name", 8, _pack_gguf_str("Tiny Llama 1B")),
            ("general.file_type", 4, struct.pack("<I", 15)),
            ("llama.block_count", 4, struct.pack("<I", 16)),
            ("llama.context_length", 4, struct.pack("<I", 8192)),
            ("llama.embedding_length", 4, struct.pack("<I", 2048)),
            ("llama.attention.head_count", 4, struct.pack("<I", 16)),
            ("llama.attention.head_count_kv", 4, struct.pack("<I", 4)),
        ])
        model_file = self.tmp_dir / "tiny-llama-Q4_K_M.gguf"
        model_file.write_bytes(payload)
        cfg_file = self.tmp_dir / "config.json"

        fake_hw = HardwareInfo(
            total_ram_gb=32.0,
            free_ram_gb=24.0,
            total_vram_gb=12.0,
            free_vram_gb=10.0,
            gpu_name="Test GPU",
            vram_source="mock",
        )
        stdout = io.StringIO()
        with (
            patch("gguf_run.cli.detect_hardware", return_value=fake_hw),
            patch("gguf_run.cli.find_llama_server", return_value=None),
            contextlib.redirect_stdout(stdout),
        ):
            code = main([
                "--config", str(cfg_file),
                "--models-dir", str(self.tmp_dir),
                "--ctx", "8k",
                "--list",
                "--json",
            ])
        self.assertEqual(code, 0)
        data = json.loads(stdout.getvalue())
        self.assertEqual(data["ctx"], 8192)
        self.assertEqual(len(data["models"]), 1)
        self.assertEqual(data["models"][0]["name"], "Tiny Llama 1B")
        self.assertEqual(data["models"][0]["quantization"], "Q4_K_M")
        self.assertTrue(data["models"][0]["exact_kv"])

    def test_resolve_model_choice(self) -> None:
        m1 = self.tmp_dir / "alpha-Q4_K_M.gguf"
        m2 = self.tmp_dir / "beta-Q6_K.gguf"
        m1.write_bytes(b"GGUF")
        m2.write_bytes(b"GGUF")
        models = [read_gguf_metadata(m1), read_gguf_metadata(m2)]
        self.assertEqual(resolve_model_choice("1", models), models[0])
        self.assertEqual(resolve_model_choice("beta", models), models[1])
        self.assertIsNone(resolve_model_choice("nonexistent", models))


if __name__ == "__main__":
    unittest.main()
