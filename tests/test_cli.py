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
from gguf_run.config import AppConfig, load_config, save_config
from gguf_run.fit import FitEstimate
from gguf_run.gguf_meta import GgufMetadata, read_gguf_metadata
from gguf_run.hardware import HardwareInfo
from gguf_run.server import ServerHandle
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

    def _launch_fixture(self):
        model_file = self.tmp_dir / "tiny-Q4_K_M.gguf"
        model_file.write_bytes(build_synthetic_gguf([("general.name", 8, _pack_gguf_str("Tiny"))]))
        cfg_path = self.tmp_dir / "config.json"
        save_config(
            AppConfig(models_dirs=(str(self.tmp_dir),), setup_complete=True, sync_opencode=True),
            path=cfg_path,
        )
        fake_hw = HardwareInfo(32.0, 24.0, 12.0, 10.0)
        fake_fit = FitEstimate(1.0, 0.1, 0.5, 1.6, "fits_vram", "fits in VRAM", 99, 16384, False)
        return model_file, cfg_path, fake_hw, fake_fit

    def _run_launch(self, *, ready: bool, extra: list[str]) -> tuple[int, str, str, dict]:
        model_file, cfg_path, fake_hw, fake_fit = self._launch_fixture()
        events: list[str] = []
        handle = ServerHandle(
            pid=1234,
            model_path=str(model_file),
            model_name="Tiny",
            host="0.0.0.0",
            port=8090,
            ctx=4096,
            gpu_layers=99,
            alias="mymodel",
            log_path=str(self.tmp_dir / "server.log"),
            ready=ready,
        )
        stdout = io.StringIO()
        stderr = io.StringIO()
        start_kwargs: dict = {}
        with (
            patch("gguf_run.cli.find_llama_server", return_value=Path("llama-server")),
            patch("gguf_run.cli.detect_hardware", return_value=fake_hw),
            patch("gguf_run.cli.discover_gguf_models", return_value=[]),
            patch("gguf_run.cli.estimate_fit", return_value=fake_fit),
            patch("gguf_run.cli.resolve_model_choice", return_value=read_gguf_metadata(model_file)),
            patch("gguf_run.cli.stop_server", side_effect=lambda **_kw: events.append("stop")),
            patch("gguf_run.cli.start_server", side_effect=lambda *a, **kw: (events.append("start"), start_kwargs.update(kw), handle)[2]),
            patch("gguf_run.cli.sync_opencode_config", return_value=(True, "synced")) as mock_sync,
            patch("gguf_run.cli.webbrowser.open_new_tab") as mock_open,
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = main([
                "--config", str(cfg_path),
                "--models-dir", str(self.tmp_dir),
                "--model", "tiny",
                "--host", "0.0.0.0",
                "--port", "8090",
                "--alias", "mymodel",
                "--ctx", "4096",
                "--gpu-layers", "99",
                "--flash-attn",
                "--server-arg=--parallel",
                "--server-arg", "2",
                "--open-ui",
                "--no-hf",
                *extra,
            ])
        return code, stdout.getvalue(), stderr.getvalue(), {
            "events": events,
            "start_kwargs": start_kwargs,
            "sync": mock_sync,
            "open": mock_open,
            "cfg_path": cfg_path,
            "model_file": model_file,
        }

    def test_cli_launch_success_persists_syncs_and_warns_nonloopback(self) -> None:
        code, out, err, info = self._run_launch(ready=True, extra=[])
        self.assertEqual(code, 0)
        self.assertIn("Ready!", out)
        self.assertIn("non-loopback host '0.0.0.0'", err)
        self.assertEqual(info["events"], ["stop", "start"])
        kwargs = info["start_kwargs"]
        self.assertEqual(kwargs["ctx"], 4096)
        self.assertEqual(kwargs["gpu_layers"], 99)
        self.assertEqual(kwargs["host"], "0.0.0.0")
        self.assertEqual(kwargs["port"], 8090)
        self.assertEqual(kwargs["alias"], "mymodel")
        self.assertTrue(kwargs["flash_attn"])
        self.assertEqual(kwargs["extra_args"], ("--parallel", "2"))
        self.assertEqual(kwargs["wait_ready_seconds"], 45.0)
        info["sync"].assert_called_once_with(
            "Tiny",
            ctx=4096,
            alias="mymodel",
            host="0.0.0.0",
            port=8090,
            config_path=None,
            reload_client=True,
        )
        info["open"].assert_called_once_with("http://0.0.0.0:8090")
        saved = load_config(path=info["cfg_path"])
        self.assertEqual(saved.alias, "mymodel")
        self.assertEqual(saved.default_host, "0.0.0.0")
        self.assertEqual(saved.default_port, 8090)
        self.assertEqual(saved.default_ctx, 4096)
        self.assertEqual(Path(saved.last_model).resolve(), info["model_file"].resolve())

    def test_cli_launch_not_ready_no_wait_skips_open_ui(self) -> None:
        code, out, _err, info = self._run_launch(ready=False, extra=["--no-wait"])
        self.assertEqual(code, 0)
        self.assertIn("still loading", out)
        self.assertEqual(info["start_kwargs"]["wait_ready_seconds"], 0.0)
        info["open"].assert_not_called()

    def test_cli_status_stop_settings_and_setup_dispatch(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        running = {
            "running": True,
            "ready": True,
            "health": "ok",
            "host": "127.0.0.1",
            "port": 8080,
            "pid": 4321,
            "model_name": "Tiny",
            "untracked": True,
        }
        out = io.StringIO()
        with (
            patch("gguf_run.cli.get_server_status", return_value=running),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(main(["--config", str(cfg_path), "--status", "--json"]), 0)
        parsed = json.loads(out.getvalue())
        self.assertTrue(parsed["untracked"])

        out = io.StringIO()
        with (
            patch("gguf_run.cli.get_server_status", return_value=running),
            patch("gguf_run.cli.stop_server", return_value=[4321]),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(main(["--config", str(cfg_path), "--stop"]), 0)
        self.assertIn("PID 4321", out.getvalue())

        out = io.StringIO()
        with (
            patch("gguf_run.cli.stop_server", return_value=[]),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(main(["--config", str(cfg_path), "--stop", "--stop-all"]), 0)
        self.assertIn("Stopped any running llama-server processes.", out.getvalue())

        with (
            patch("gguf_run.cli.run_settings_menu", return_value=AppConfig()) as mock_settings,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["--config", str(cfg_path), "--settings"]), 0)
            mock_settings.assert_called_once()
            self.assertEqual(mock_settings.call_args.kwargs["config_path"], Path(cfg_path))

        with (
            patch("gguf_run.cli.suggest_model_dirs", return_value=[]),
            patch("gguf_run.cli.run_first_run_setup", return_value=AppConfig()) as mock_setup,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(main(["--config", str(cfg_path), "--setup"]), 0)
            mock_setup.assert_called_once()

    def test_cli_interactive_menu_status_stop_opencode_quit(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        save_config(AppConfig(models_dirs=(str(self.tmp_dir),), setup_complete=True), path=cfg_path)
        fake_hw = HardwareInfo(32.0, 24.0, 12.0, 10.0)
        running = {
            "running": True,
            "ready": True,
            "health": "ok",
            "host": "127.0.0.1",
            "port": 8080,
            "pid": 99,
            "model_name": "Tiny",
            "log_path": "x.log",
        }
        calls: list[dict] = []

        def fake_menu(_cfg, _status, **kwargs):
            calls.append(kwargs)
            return ["status", "stop", "opencode", "quit"][len(calls) - 1]

        with (
            patch("gguf_run.cli.find_llama_server", return_value=Path("llama-server")),
            patch("gguf_run.cli.detect_hardware", return_value=fake_hw),
            patch("gguf_run.cli.prompt_main_menu_action", side_effect=fake_menu),
            patch("gguf_run.cli.get_server_status", return_value=running),
            patch("gguf_run.cli.get_opencode_integration_status", return_value={"installed": False}),
            patch("gguf_run.cli.stop_server", return_value=[99]) as mock_stop,
            patch("gguf_run.cli.install_opencode_integration", return_value=(True, "linked ok")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = main([
                "--config", str(cfg_path),
                "--interactive",
                "--models-dir", str(self.tmp_dir),
                "--no-hf",
            ])
        self.assertEqual(code, 0)
        mock_stop.assert_called_once()
        self.assertIn("Running (ready)", calls[1]["notice"])
        self.assertIn("Stopped llama-server (PID 99)", calls[2]["notice"])
        self.assertIn("linked ok", calls[3]["notice"])

    def test_cli_interactive_picker_eof_and_quit(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        save_config(AppConfig(models_dirs=(str(self.tmp_dir),), setup_complete=True), path=cfg_path)
        model_file = self.tmp_dir / "tiny-Q4_K_M.gguf"
        model_file.write_bytes(build_synthetic_gguf([("general.name", 8, _pack_gguf_str("Tiny"))]))
        meta = read_gguf_metadata(model_file)
        fake_hw = HardwareInfo(32.0, 24.0, 12.0, 10.0)
        fake_fit = FitEstimate(1.0, 0.1, 0.5, 1.6, "fits_vram", "fits in VRAM", 99, 16384, False)
        for side_effect, expected in (
            (EOFError(), 0),
            ("q", 0),
        ):
            with (
                patch("gguf_run.cli.find_llama_server", return_value=Path("llama-server")),
                patch("gguf_run.cli.detect_hardware", return_value=fake_hw),
                patch("gguf_run.cli.prompt_main_menu_action", return_value="launch"),
                patch("gguf_run.cli.get_server_status", return_value={"running": False}),
                patch("gguf_run.cli.get_opencode_integration_status", return_value={"installed": False}),
                patch("gguf_run.cli.discover_gguf_models", return_value=[meta]),
                patch("gguf_run.cli.estimate_fit", return_value=fake_fit),
                patch("builtins.input", side_effect=side_effect),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                code = main([
                    "--config", str(cfg_path),
                    "--interactive",
                    "--models-dir", str(self.tmp_dir),
                    "--no-hf",
                ])
            self.assertEqual(code, expected)

    def test_cli_version_and_flag_errors(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            with self.assertRaises(SystemExit) as cm:
                main(["--version"])
        self.assertEqual(cm.exception.code, 0)
        self.assertIn("gguf-run", out.getvalue())

        cfg_path = self.tmp_dir / "config.json"
        for argv, snippet in [
            (["--port", "0", "--list"], "Invalid --port"),
            (["--port", "70000", "--list"], "Invalid --port"),
            (["--models-dir", "", "--list"], "Invalid --models-dir"),
            (["--json", "--status"], None),
        ]:
            if snippet is None:
                continue
            stderr = io.StringIO()
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(stderr),
            ):
                code = main(["--config", str(cfg_path), *argv])
            self.assertEqual(code, 2, argv)
            self.assertIn(snippet, stderr.getvalue(), argv)

        stderr = io.StringIO()
        with (
            patch("gguf_run.cli.find_llama_server", return_value=None),
            patch("gguf_run.cli.detect_hardware", return_value=HardwareInfo(16.0, 8.0, 0.0, 0.0)),
            patch("gguf_run.cli.discover_gguf_models", return_value=[]),
            patch("gguf_run.cli.sys.stdin.isatty", return_value=False),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            code = main(["--config", str(cfg_path), "--models-dir", str(self.tmp_dir), "--no-hf"])
        self.assertEqual(code, 2)
        self.assertIn("No model specified", stderr.getvalue())

    def test_cli_stop_all_alone_stops_servers(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        out = io.StringIO()
        with (
            patch("gguf_run.cli.stop_server", return_value=[42]) as mock_stop,
            contextlib.redirect_stdout(out),
        ):
            code = main(["--config", str(cfg_path), "--stop-all"])
        self.assertEqual(code, 0)
        mock_stop.assert_called_once()
        self.assertTrue(mock_stop.call_args.kwargs["stop_all_llama_servers"])
        self.assertIn("PID 42", out.getvalue())

    def test_cli_setup_opencode_wires_config_and_no_reload(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        oc_path = self.tmp_dir / "opencode.json"
        out = io.StringIO()
        with (
            patch("gguf_run.cli.install_opencode_integration", return_value=(True, "linked")) as mock_install,
            contextlib.redirect_stdout(out),
        ):
            code = main([
                "--config", str(cfg_path),
                "--setup-opencode",
                "--opencode-config", str(oc_path),
                "--no-reload",
                "--alias", "mymodel",
                "--host", "::1",
                "--port", "8099",
                "--ctx", "8192",
            ])
        self.assertEqual(code, 0)
        mock_install.assert_called_once_with(
            host="::1",
            port=8099,
            ctx=8192,
            alias="mymodel",
            config_path=oc_path,
            reload_client=False,
        )
        self.assertIn("linked", out.getvalue())

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            code_empty = main(["--config", str(cfg_path), "--setup-opencode", "--opencode-config", "  "])
        self.assertEqual(code_empty, 2)
        self.assertIn("Invalid --opencode-config", stderr.getvalue())

    def test_cli_launch_passes_opencode_config_and_reload_flag(self) -> None:
        model_file, cfg_path, fake_hw, fake_fit = self._launch_fixture()
        oc_path = self.tmp_dir / "custom_opencode.json"
        handle = ServerHandle(
            pid=11, model_path=str(model_file), model_name="Tiny", host="127.0.0.1",
            port=8080, ctx=4096, gpu_layers=10, alias="mymodel",
            log_path=str(self.tmp_dir / "s.log"), ready=True,
        )
        with (
            patch("gguf_run.cli.find_llama_server", return_value=Path("llama-server")),
            patch("gguf_run.cli.detect_hardware", return_value=fake_hw),
            patch("gguf_run.cli.discover_gguf_models", return_value=[]),
            patch("gguf_run.cli.estimate_fit", return_value=fake_fit),
            patch("gguf_run.cli.resolve_model_choice", return_value=read_gguf_metadata(model_file)),
            patch("gguf_run.cli.stop_server"),
            patch("gguf_run.cli.start_server", return_value=handle),
            patch("gguf_run.cli.sync_opencode_config", return_value=(True, "ok")) as mock_sync,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = main([
                "--config", str(cfg_path),
                "--models-dir", str(self.tmp_dir),
                "--model", "tiny",
                "--opencode-config", str(oc_path),
                "--no-reload",
                "--no-hf",
            ])
        self.assertEqual(code, 0)
        self.assertEqual(mock_sync.call_args.kwargs["config_path"], oc_path)
        self.assertFalse(mock_sync.call_args.kwargs["reload_client"])

    def test_cli_secret_server_arg_warns(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        stderr = io.StringIO()
        with (
            patch("gguf_run.cli.get_server_status", return_value={"running": False, "ready": False, "health": "unreachable", "host": "127.0.0.1", "port": 8080}),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            code = main(["--config", str(cfg_path), "--status", "--server-arg=--api-key", "--server-arg", "secret"])
        self.assertEqual(code, 0)
        self.assertIn("API key is passed via --server-arg", stderr.getvalue())

    def test_cli_kv_cache_type_validation_list_json_and_launch(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = main(["--config", str(cfg_path), "--status", "--kv-cache-type", "fp32"])
        self.assertEqual(code, 2)
        self.assertIn("Invalid --kv-cache-type", stderr.getvalue())

        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            code_gui = main(["--config", str(cfg_path), "--gui", "--kv-cache-type", "q8_0"])
        self.assertEqual(code_gui, 2)
        self.assertIn("--kv-cache-type", stderr.getvalue())

        out = io.StringIO()
        with (
            patch("gguf_run.cli.find_llama_server", return_value=None),
            patch("gguf_run.cli.detect_hardware", return_value=HardwareInfo(32.0, 24.0, 12.0, 10.0)),
            patch("gguf_run.cli.discover_gguf_models", return_value=[]),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            code_list = main([
                "--config", str(cfg_path), "--models-dir", str(self.tmp_dir),
                "--list", "--json", "--no-hf", "--kv-cache-type", "q8",
            ])
        self.assertEqual(code_list, 0)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["kv_cache_type"], "q8_0")

        code_launch, _stdout, _stderr, info = self._run_launch(
            ready=True, extra=["--kv-cache-type", "q4_0"]
        )
        self.assertEqual(code_launch, 0)
        self.assertEqual(info["start_kwargs"]["kv_cache_type"], "q4_0")
        saved = load_config(path=info["cfg_path"])
        self.assertEqual(saved.kv_cache_type, "q4_0")

    def test_cli_launch_warns_when_models_probe_misses_alias(self) -> None:
        model_file, cfg_path, fake_hw, fake_fit = self._launch_fixture()
        handle = ServerHandle(
            pid=12, model_path=str(model_file), model_name="Tiny", host="127.0.0.1",
            port=8080, ctx=4096, gpu_layers=10, alias="mymodel",
            log_path=str(self.tmp_dir / "s.log"), ready=True,
            models=("other-model",),
        )
        stderr = io.StringIO()
        with (
            patch("gguf_run.cli.find_llama_server", return_value=Path("llama-server")),
            patch("gguf_run.cli.detect_hardware", return_value=fake_hw),
            patch("gguf_run.cli.discover_gguf_models", return_value=[]),
            patch("gguf_run.cli.estimate_fit", return_value=fake_fit),
            patch("gguf_run.cli.resolve_model_choice", return_value=read_gguf_metadata(model_file)),
            patch("gguf_run.cli.stop_server"),
            patch("gguf_run.cli.start_server", return_value=handle),
            patch("gguf_run.cli.sync_opencode_config", return_value=(True, "ok")),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            code = main([
                "--config", str(cfg_path), "--models-dir", str(self.tmp_dir),
                "--model", "tiny", "--alias", "mymodel", "--no-hf",
            ])
        self.assertEqual(code, 0)
        self.assertIn("/v1/models lists other-model", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
