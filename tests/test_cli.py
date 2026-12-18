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

from gguf_run.cli import (
    _prompt_models_dirs,
    format_ctx,
    format_models_table,
    main,
    parse_context_value,
    resolve_model_choice,
)
from gguf_run.config import AppConfig
from gguf_run.fit import FitEstimate
from gguf_run.gguf_meta import GgufMetadata, read_gguf_metadata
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
                "--no-hf",
                "--list",
                "--json",
            ])
        self.assertEqual(code, 0)
        data = json.loads(stdout.getvalue())
        self.assertEqual(data["ctx"], 8192)
        self.assertEqual(len(data["models"]), 1)
        self.assertEqual(data["models"][0]["name"], "Tiny Llama 1B")
        self.assertEqual(data["models"][0]["model_type"], "chat")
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

    def test_table_columns_align_across_exact_and_estimated_vram(self) -> None:
        m_exact = GgufMetadata(
            path=self.tmp_dir / "subA" / "qwen.gguf",
            file_size_bytes=int(8.1 * (1024 ** 3)),
            display_name="DeepSeek V4 Pro Qwen3.5 4B UNCENSORED Heretic",
            quantization="F16",
            header_parsed=True,
        )
        m_est = GgufMetadata(
            path=self.tmp_dir / "subB" / "gemma.gguf",
            file_size_bytes=int(10.1 * (1024 ** 3)),
            display_name="gemma4-12b-uncensored",
            quantization="Q6_K",
            header_parsed=True,
        )
        f_exact = FitEstimate(8.1, 2.0, 0.5, 10.6, "fits_vram", "fits in VRAM", 99, 37888, True)
        f_est = FitEstimate(10.1, 0.8, 0.5, 11.4, "fits_vram", "fits in VRAM", 99, 57344, False)

        lines = format_models_table([(m_exact, f_exact), (m_est, f_est)], ctx=16384)
        header = lines[2]
        row1 = lines[4]
        row2 = lines[5]
        # Fit column must start at the exact same character index on header and every row
        fit_col = header.index("Fit")
        self.assertEqual(row1.index("fits in VRAM"), fit_col)
        self.assertEqual(row2.index("fits in VRAM"), fit_col)
        self.assertEqual(len(row1), len(row2))

    def test_browse_option_auto_continues_immediately(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        picked_dir = self.tmp_dir / "my-models"
        picked_dir.mkdir()
        with (
            patch("gguf_run.cli.suggest_model_dirs", return_value=[]),
            patch("builtins.input", side_effect=["b"]),
            patch("gguf_run.cli._pick_folder_dialog", return_value=str(picked_dir)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            updated = _prompt_models_dirs(AppConfig(), cfg_path)
        self.assertEqual(updated.models_dirs, (str(picked_dir.resolve()),))

    def test_gui_helper_ctx_parsing(self) -> None:
        from gguf_run.gui import format_ctx_short, parse_ctx_text

        self.assertEqual(parse_ctx_text("32k"), 32768)
        self.assertEqual(parse_ctx_text("16384"), 16384)
        self.assertIsNone(parse_ctx_text("100"))
        self.assertEqual(format_ctx_short(32768), "32k")

    def test_setup_opencode_uses_explicit_ctx_flag(self) -> None:
        cfg_file = self.tmp_dir / "config.json"
        stdout = io.StringIO()
        with (
            patch("gguf_run.cli.install_opencode_integration", return_value=(True, "installed")) as mock_install,
            contextlib.redirect_stdout(stdout),
        ):
            code = main(["--config", str(cfg_file), "--setup-opencode", "--ctx", "32k", "--port", "9090"])
        self.assertEqual(code, 0)
        self.assertIn("installed", stdout.getvalue())
        kwargs = mock_install.call_args.kwargs
        self.assertEqual(kwargs["ctx"], 32768)
        self.assertEqual(kwargs["port"], 9090)

    def test_gui_conflict_and_tclerror_fallback(self) -> None:
        cfg_file = self.tmp_dir / "config.json"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["--config", str(cfg_file), "--gui", "--list"])
        self.assertEqual(code, 2)
        self.assertIn("--gui cannot be combined", stderr.getvalue())

        with (
            patch("gguf_run.gui.launch_gui", side_effect=RuntimeError("no display")),
            patch("sys.stdin.isatty", return_value=False),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = main(["--config", str(cfg_file), "--gui", "--no-hf"])
        self.assertEqual(code, 2)

    def test_prompt_models_dirs_eof_keeps_config(self) -> None:
        cfg = AppConfig()
        with (
            patch("gguf_run.cli.suggest_model_dirs", return_value=[]),
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = _prompt_models_dirs(cfg, self.tmp_dir / "c.json")
        self.assertEqual(result, cfg)

    def test_cli_mode_and_gui_flag_conflicts(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        cases = [
            (["--list", "--model", "x"], "cannot be combined"),
            (["--status", "--stop"], "cannot be combined"),
            (["--download", "org/repo", "--status"], "cannot be combined"),
            (["--settings", "--list"], "cannot be combined"),
            (["--gui", "--cli"], "--gui cannot be combined with --cli"),
            (["--gui", "--ctx", "16k"], "--gui cannot be combined"),
            (["--gui", "--port", "9000"], "--gui cannot be combined"),
            (["--gui", "--flash-attn"], "--gui cannot be combined"),
            (["--model", "x", "--ctx", ""], "Invalid --ctx"),
            (["--model", ""], "Could not match model"),
        ]
        for argv, message in cases:
            stderr = io.StringIO()
            with (
                patch("gguf_run.cli.find_llama_server", return_value=None),
                patch("gguf_run.cli.detect_hardware", return_value=HardwareInfo(32.0, 24.0, 12.0, 10.0)),
                patch("gguf_run.cli.discover_gguf_models", return_value=[]),
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr),
            ):
                code = main(["--config", str(cfg_path), *argv])
            self.assertEqual(code, 2, argv)
            self.assertIn(message, stderr.getvalue(), argv)

    def test_parse_gpu_layers_rejects_negative(self) -> None:
        from gguf_run.cli import _parse_gpu_layers_arg

        self.assertEqual(_parse_gpu_layers_arg("auto", 42), 42)
        self.assertEqual(_parse_gpu_layers_arg("0", 42), 0)
        self.assertEqual(_parse_gpu_layers_arg("15", 42), 15)
        for bad in ("-1", "-99", "abc"):
            with self.assertRaises(ValueError):
                _parse_gpu_layers_arg(bad, 42)

    def test_cli_flag_forces_interactive_mode_without_tty(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        fake_cfg = AppConfig(models_dirs=(str(self.tmp_dir),), setup_complete=True)
        fake_hw = HardwareInfo(32.0, 24.0, 12.0, 10.0)
        with (
            patch("gguf_run.cli.load_config", return_value=fake_cfg),
            patch("gguf_run.cli.find_llama_server", return_value=None),
            patch("gguf_run.cli.detect_hardware", return_value=fake_hw),
            patch("gguf_run.cli._hardware_summary_lines", return_value=["hw"]),
            patch("gguf_run.cli.prompt_main_menu_action", return_value="quit") as mock_menu,
            patch("gguf_run.cli.get_server_status", return_value={"running": False}),
            patch("gguf_run.cli.get_opencode_integration_status", return_value={"installed": False}),
            patch("gguf_run.cli.sys.stdin.isatty", return_value=False),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = main(["--config", str(cfg_path), "--cli"])
        self.assertEqual(code, 0)
        mock_menu.assert_called_once()

    def test_cli_launch_catches_value_error_from_server(self) -> None:
        model_file = self.tmp_dir / "tiny-Q4_K_M.gguf"
        model_file.write_bytes(build_synthetic_gguf([("general.name", 8, _pack_gguf_str("Tiny"))]))
        cfg_path = self.tmp_dir / "config.json"
        fake_hw = HardwareInfo(32.0, 24.0, 12.0, 10.0)
        fake_fit = FitEstimate(1.0, 0.1, 0.5, 1.6, "fits_vram", "fits in VRAM", 99, 16384, False)
        stderr = io.StringIO()
        with (
            patch("gguf_run.cli.find_llama_server", return_value=Path("llama-server")),
            patch("gguf_run.cli.detect_hardware", return_value=fake_hw),
            patch("gguf_run.cli.discover_gguf_models", return_value=[]),
            patch("gguf_run.cli.estimate_fit", return_value=fake_fit),
            patch("gguf_run.cli.stop_server"),
            patch("gguf_run.cli.start_server", side_effect=ValueError("reserved flag")),
            patch("gguf_run.cli.resolve_model_choice", return_value=read_gguf_metadata(model_file)),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            code = main([
                "--config", str(cfg_path),
                "--models-dir", str(self.tmp_dir),
                "--model", "tiny",
                "--no-hf",
            ])
        self.assertEqual(code, 1)
        self.assertIn("reserved flag", stderr.getvalue())

    def test_cli_host_and_alias_validation_and_normalization(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        for argv, snippet in [
            (["--list", "--host", "bad host"], "Invalid --host"),
            (["--list", "--host", "http://127.0.0.1"], "Invalid --host"),
            (["--list", "--host", "host:8080"], "Invalid --host"),
            (["--list", "--host", ""], "Invalid --host"),
            (["--list", "--host", "\u00b2"], "Invalid --host"),
            (["--list", "--alias", "bad alias"], "Invalid --alias"),
            (["--list", "--alias", ""], "Invalid --alias"),
        ]:
            stderr = io.StringIO()
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr),
            ):
                code = main(["--config", str(cfg_path), *argv])
            self.assertEqual(code, 2, argv)
            self.assertIn(snippet, stderr.getvalue(), argv)

        fake_status = {"running": False, "ready": False, "health": "unreachable", "host": "::1", "port": 8080}
        with (
            patch("gguf_run.cli.get_server_status", return_value=fake_status) as mock_status,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = main(["--config", str(cfg_path), "--status", "--host", "[::1]"])
        self.assertEqual(code, 0)
        self.assertEqual(mock_status.call_args.kwargs["host"], "::1")

    def test_cli_save_dir_skips_missing_models_dirs(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        existing = self.tmp_dir / "existing"
        existing.mkdir()
        missing = self.tmp_dir / "missing"
        fake_hw = HardwareInfo(32.0, 24.0, 12.0, 10.0)
        with (
            patch("gguf_run.cli.find_llama_server", return_value=None),
            patch("gguf_run.cli.detect_hardware", return_value=fake_hw),
            patch("gguf_run.cli.discover_gguf_models", return_value=[]),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code = main([
                "--config", str(cfg_path),
                "--models-dir", str(existing),
                "--models-dir", str(missing),
                "--save-dir",
                "--no-hf",
                "--list",
            ])
        self.assertEqual(code, 0)
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["models_dirs"], [str(existing.resolve())])

    def test_cli_context_parse_rejects_unicode_digits(self) -> None:
        self.assertIsNone(parse_context_value("\u00b2"))
        self.assertIsNone(parse_context_value("\u0661\u0666k"))
        self.assertEqual(parse_context_value("16k"), 16384)


if __name__ == "__main__":
    unittest.main()
