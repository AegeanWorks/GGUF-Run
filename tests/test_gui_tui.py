"""Headless unit tests for GUI pure logic and TUI rendering/color helpers."""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from gguf_run import gui, tui
from gguf_run.config import AppConfig
from gguf_run.cli import parse_context_value
from gguf_run.fit import FitEstimate
from gguf_run.gguf_meta import GgufMetadata


def _meta(
    path: Path,
    name: str,
    *,
    model_type: str = "chat",
    quant: str = "Q4_K_M",
    size_gb: float = 2.0,
) -> GgufMetadata:
    return GgufMetadata(
        path=path,
        file_size_bytes=int(size_gb * (1024 ** 3)),
        display_name=name,
        quantization=quant,
        model_type=model_type,
        header_parsed=True,
    )


def _fit(gb: float, *, status: str = "fits_vram", max_ctx: int | None = 32768, exact: bool = True) -> FitEstimate:
    return FitEstimate(
        weights_gb=gb - 0.5,
        kv_cache_gb=0.5 if exact else 0.4,
        overhead_gb=0.0,
        total_gb=gb,
        status=status,
        status_label=status.replace("_", " "),
        recommended_gpu_layers=33,
        max_fit_context=max_ctx,
        exact_kv=exact,
    )


class TestGuiPureLogic(unittest.TestCase):
    def test_ui_queue_preserves_order_and_continues_after_error(self) -> None:
        q = gui.UiQueue()
        seen: list[int] = []
        errors: list[str] = []

        def call(fn) -> None:
            try:
                fn()
            except ValueError as exc:
                errors.append(str(exc))

        q.post(lambda: seen.append(1))
        q.post(lambda: (_ for _ in ()).throw(ValueError("bad callback")))
        q.post(lambda: seen.append(2))
        drained = q.drain(call)
        self.assertEqual(drained, 3)
        self.assertEqual(seen, [1, 2])
        self.assertEqual(errors, ["bad callback"])
        self.assertEqual(q.drain(call), 0)

    def test_ctx_parsing_resolve_and_format(self) -> None:
        inputs = ["", "   ", "16k", "32K", " 64k ", "512", "511", "0", "-1", "abc", "1.5k", "8193"]
        for raw in inputs:
            self.assertEqual(gui.parse_ctx_text(raw), parse_context_value(raw))
        self.assertEqual(gui.parse_ctx_text("512"), 512)
        self.assertIsNone(gui.parse_ctx_text("511"))
        self.assertEqual(gui.parse_ctx_text("4096k"), 4 * 1024 * 1024)
        self.assertIsNone(gui.parse_ctx_text("4097k"))
        self.assertIsNone(gui.parse_ctx_text("999999999999999999k"))
        self.assertEqual(gui.resolve_ctx_text("", 16384), 16384)
        self.assertEqual(gui.resolve_ctx_text("bad", 16384), 16384)
        self.assertEqual(gui.resolve_ctx_text("64k", 16384), 65536)
        self.assertEqual(gui.format_ctx_short(None), "-")
        self.assertEqual(gui.format_ctx_short(1024), "1k")
        self.assertEqual(gui.format_ctx_short(8193), "8193")

    def test_ui_queue_respects_max_callbacks_per_tick(self) -> None:
        q = gui.UiQueue()
        seen: list[int] = []
        for index in range(5):
            q.post(lambda i=index: seen.append(i))
        self.assertEqual(q.drain(lambda fn: fn(), max_callbacks=2), 2)
        self.assertEqual(seen, [0, 1])
        self.assertEqual(q.drain(lambda fn: fn(), max_callbacks=2), 2)
        self.assertEqual(seen, [0, 1, 2, 3])
        self.assertEqual(q.drain(lambda fn: fn(), max_callbacks=2), 1)
        self.assertEqual(seen, [0, 1, 2, 3, 4])
        self.assertEqual(q.drain(lambda fn: fn(), max_callbacks=2), 0)

    def test_merge_models_dirs_preserves_order_and_dedupes(self) -> None:
        self.assertEqual(gui.merge_models_dirs((), "/a"), ("/a",))
        self.assertEqual(gui.merge_models_dirs(("/a",), "/a"), ("/a",))
        self.assertEqual(gui.merge_models_dirs(("/a", "/b"), "/b"), ("/a", "/b"))
        self.assertEqual(gui.merge_models_dirs(("/a", "/b"), "/c"), ("/a", "/b", "/c"))
        self.assertEqual(gui.merge_models_dirs(("/a", "  ", "/a"), " /c "), ("/a", "/c"))

    def test_resolve_download_dirs_adds_resolved_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            resolved = str(dest.resolve())
            self.assertEqual(gui.resolve_download_dirs((), dest), (resolved,))
            self.assertEqual(gui.resolve_download_dirs((resolved,), dest), (resolved,))
            self.assertEqual(gui.resolve_download_dirs(("/other",), dest), ("/other", resolved))

    def test_normalize_bind_host_accepts_hostnames_and_ipv6(self) -> None:
        self.assertEqual(gui.normalize_bind_host(""), "127.0.0.1")
        self.assertEqual(gui.normalize_bind_host("127.0.0.1"), "127.0.0.1")
        self.assertEqual(gui.normalize_bind_host("localhost"), "localhost")
        self.assertEqual(gui.normalize_bind_host("0.0.0.0"), "0.0.0.0")
        self.assertEqual(gui.normalize_bind_host("my-host.local"), "my-host.local")
        self.assertEqual(gui.normalize_bind_host("::1"), "::1")
        self.assertEqual(gui.normalize_bind_host("[::1]"), "::1")
        self.assertEqual(gui.normalize_bind_host(" [fe80::1] "), "fe80::1")
        self.assertIsNone(gui.normalize_bind_host("bad host"))
        self.assertIsNone(gui.normalize_bind_host("host;rm -rf /"))
        self.assertIsNone(gui.normalize_bind_host("::zz"))
        self.assertIsNone(gui.normalize_bind_host("[::1"))

    def test_clamp_geometry_keeps_saved_window_on_screen(self) -> None:
        self.assertEqual(gui.clamp_geometry("not-a-geom", 1920, 1080), "not-a-geom")
        self.assertEqual(gui.clamp_geometry("1180x760", 1920, 1080), "1180x760")
        self.assertEqual(gui.clamp_geometry("1180x760+100+80", 1920, 1080), "1180x760+100+80")
        self.assertEqual(gui.clamp_geometry("1180x760+1500+950", 1920, 1080), "1180x760+740+320")
        self.assertEqual(gui.clamp_geometry("2500x1500+0+0", 1920, 1080), "1920x1080+0+0")
        self.assertEqual(gui.clamp_geometry("1180x760-5000-5000", 1920, 1080), "1180x760+0+0")
        self.assertEqual(gui.clamp_geometry("200x150", 1920, 1080), "320x240")
        self.assertEqual(gui.clamp_geometry("800x600+10+10", 640, 480), "640x480+0+0")

    def test_build_model_rows_filter_sort_and_labels(self) -> None:
        base = Path(tempfile.gettempdir())
        m_a = _meta(base / "subA" / "qwen-coder-Q4_K_M.gguf", "Shared Name", model_type="code", quant="Q4_K_M", size_gb=4.0)
        m_b = _meta(base / "subB" / "qwen-coder-Q6_K.gguf", "Shared Name", model_type="code", quant="Q6_K", size_gb=6.0)
        m_c = _meta(base / "other" / "vision.gguf", "Vision Model", model_type="vision", quant="Q8_0", size_gb=8.0)
        rows = [
            (m_a, _fit(5.0, max_ctx=32768, exact=True)),
            (m_b, _fit(7.0, max_ctx=None, exact=False)),
            (m_c, _fit(9.5, status="needs_vram_freed", max_ctx=65536, exact=False)),
        ]

        built = gui.build_model_rows(rows, last_model=str(m_a.path))
        labels = [r.label for r in built]
        self.assertIn("* Shared Name (subA)", labels)
        self.assertIn("Shared Name (subB)", labels)
        vram_by_name = {(r.label, r.fit.total_gb): r.vram_text for r in built}
        self.assertEqual(vram_by_name[("Vision Model", 9.5)], "~9.5 GB")
        self.assertEqual(vram_by_name[("* Shared Name (subA)", 5.0)], "5.0 GB")

        by_type = gui.build_model_rows(rows, type_filter="vision")
        self.assertEqual([r.meta.display_name for r in by_type], ["Vision Model"])

        by_query = gui.build_model_rows(rows, query="Q6_K")
        self.assertEqual([r.fit.total_gb for r in by_query], [7.0])

        by_path = gui.build_model_rows(rows, query="other")
        self.assertEqual([r.meta.display_name for r in by_path], ["Vision Model"])

        sorted_ctx = gui.build_model_rows(rows, sort_col="maxctx")
        self.assertEqual([r.fit.max_fit_context for r in sorted_ctx], [None, 32768, 65536])

        reversed_size = gui.build_model_rows(rows, sort_col="size", sort_rev=True)
        self.assertEqual([r.fit.weights_gb for r in reversed_size], [9.0, 6.5, 4.5])

        none_match = gui.build_model_rows(rows, query="definitely-not-there")
        self.assertEqual(none_match, [])

    def test_parse_gpu_layers_and_extra_args(self) -> None:
        self.assertEqual(gui.parse_gpu_layers_text(""), (True, None))
        self.assertEqual(gui.parse_gpu_layers_text("Auto"), (True, None))
        self.assertEqual(gui.parse_gpu_layers_text(" 42 "), (True, 42))
        self.assertEqual(gui.parse_gpu_layers_text("0"), (True, 0))
        self.assertEqual(gui.parse_gpu_layers_text("-1"), (False, None))
        self.assertEqual(gui.parse_gpu_layers_text("lots"), (False, None))
        self.assertEqual(gui.parse_extra_args_text(""), ([], None))
        parts, err = gui.parse_extra_args_text('--parallel 2 --chat-template "my template"')
        self.assertIsNone(err)
        self.assertEqual(parts, ["--parallel", "2", "--chat-template", "my template"])
        bad_parts, bad_err = gui.parse_extra_args_text('"unclosed')
        self.assertIsNone(bad_parts)
        self.assertIsNotNone(bad_err)

    def test_read_log_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "server.log"
            self.assertEqual(gui.read_log_tail(path), "")
            path.write_text("first\nsecond\nthird\n", encoding="utf-8")
            self.assertEqual(gui.read_log_tail(path, max_lines=2), "second\nthird")


class TestTuiHelpers(unittest.TestCase):
    def setUp(self) -> None:
        tui.reset_vt_cache()

    def tearDown(self) -> None:
        tui.reset_vt_cache()

    def test_visible_len_strips_ansi(self) -> None:
        self.assertEqual(tui.visible_len("plain"), 5)
        self.assertEqual(tui.visible_len("\x1b[92mOK\x1b[0m"), 2)
        self.assertEqual(tui.visible_len("\x1b[1m\x1b[36mcode\x1b[0m"), 4)
        self.assertEqual(tui.visible_len(""), 0)

    def test_render_box_aligns_with_ansi_colored_content(self) -> None:
        with patch("gguf_run.tui.is_tty", return_value=True), patch("gguf_run.tui.platform.system", return_value="Linux"):
            body = [f"GPU: {tui.green('fits')}", f"Type: {tui.paint_type('code', 'code  ')} | ok", "plain line"]
            lines = tui.render_box("Hardware", body, min_width=20)
        widths = {tui.visible_len(line) for line in lines}
        self.assertEqual(len(widths), 1)
        for line in lines[1:-1]:
            plain = tui._ANSI_RE.sub("", line)
            self.assertTrue(plain.startswith("| "))
            self.assertTrue(plain.endswith(" |"))
        with patch("gguf_run.tui.colors_enabled", return_value=True):
            colored_title_lines = tui.render_box(tui.bold("Hardware"), ["body"], min_width=20)
        self.assertEqual(len({tui.visible_len(line) for line in colored_title_lines}), 1)

    def test_paint_fit_and_type_mapping(self) -> None:
        with patch("gguf_run.tui.colors_enabled", return_value=True):
            self.assertIn("\x1b[92m", tui.paint_fit("fits_vram", "fits"))
            self.assertIn("\x1b[93m", tui.paint_fit("needs_vram_freed", "needs"))
            self.assertIn("\x1b[93m", tui.paint_fit("partial_offload", "partial"))
            self.assertIn("\x1b[36m", tui.paint_fit("cpu_only", "cpu"))
            self.assertIn("\x1b[91m", tui.paint_fit("may_not_fit", "no"))
            self.assertIn("\x1b[36m", tui.paint_type("code", "code   "))
            self.assertIn("\x1b[95m", tui.paint_type("vision", "vision "))
            self.assertIn("\x1b[93m", tui.paint_type("reason", "reason "))
            self.assertIn("\x1b[2m", tui.paint_type("audio", "audio  "))
            self.assertEqual(tui.paint_type("chat", "chat   "), "chat   ")
        with patch("gguf_run.tui.colors_enabled", return_value=False):
            self.assertEqual(tui.paint_fit("fits_vram", "fits"), "fits")
            self.assertEqual(tui.paint_type("code", "code   "), "code   ")

    def test_colors_enabled_respects_tty_no_color_and_windows_vt(self) -> None:
        with patch("gguf_run.tui.is_tty", return_value=False), patch.dict(os.environ, {}, clear=False):
            self.assertFalse(tui.colors_enabled())
        env = dict(os.environ)
        env["NO_COLOR"] = ""
        with patch("gguf_run.tui.is_tty", return_value=True), patch.dict(os.environ, env, clear=True), patch("gguf_run.tui.platform.system", return_value="Linux"):
            self.assertFalse(tui.colors_enabled())
        with patch("gguf_run.tui.is_tty", return_value=True), patch.dict(os.environ, {}, clear=True), patch("gguf_run.tui.platform.system", return_value="Linux"):
            self.assertTrue(tui.colors_enabled())
        with (
            patch("gguf_run.tui.is_tty", return_value=True),
            patch.dict(os.environ, {}, clear=True),
            patch("gguf_run.tui.platform.system", return_value="Windows"),
            patch("gguf_run.tui._enable_windows_vt", return_value=False),
        ):
            self.assertFalse(tui.colors_enabled())
        with (
            patch("gguf_run.tui.is_tty", return_value=True),
            patch.dict(os.environ, {}, clear=True),
            patch("gguf_run.tui.platform.system", return_value="Windows"),
            patch("gguf_run.tui._enable_windows_vt", return_value=True),
        ):
            self.assertTrue(tui.colors_enabled())
        with (
            patch("gguf_run.tui.is_tty", return_value=True),
            patch.dict(os.environ, {"TERM": "dumb"}, clear=True),
            patch("gguf_run.tui.platform.system", return_value="Linux"),
        ):
            self.assertFalse(tui.colors_enabled())

    def test_enable_windows_vt_sets_flag_on_success_and_failure(self) -> None:
        with patch("gguf_run.tui.platform.system", return_value="Windows"):
            fake_ok = SimpleNamespace(GetStdHandle=lambda _h: 1, GetConsoleMode=lambda _h, _m: 1, SetConsoleMode=lambda _h, _m: 1)
            with patch("ctypes.windll", create=True, new=SimpleNamespace(kernel32=fake_ok)):
                tui.reset_vt_cache()
                self.assertTrue(tui._enable_windows_vt())
                self.assertTrue(tui._enable_windows_vt())
            fake_fail = SimpleNamespace(GetStdHandle=lambda _h: 1, GetConsoleMode=lambda _h, _m: 1, SetConsoleMode=lambda _h, _m: 0)
            with patch("ctypes.windll", create=True, new=SimpleNamespace(kernel32=fake_fail)):
                tui.reset_vt_cache()
                self.assertFalse(tui._enable_windows_vt())
            fake_exc = SimpleNamespace(GetStdHandle=lambda _h: (_ for _ in ()).throw(OSError("no console")))
            with patch("ctypes.windll", create=True, new=SimpleNamespace(kernel32=fake_exc)):
                tui.reset_vt_cache()
                self.assertFalse(tui._enable_windows_vt())

    def test_clear_screen_is_safe_headless_and_swallows_windows_errors(self) -> None:
        with patch("gguf_run.tui.is_tty", return_value=False), patch("gguf_run.tui.subprocess.run") as mock_run:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                tui.clear_screen()
            mock_run.assert_not_called()
            self.assertEqual(buf.getvalue(), "")

        buf = io.StringIO()
        with (
            patch("gguf_run.tui.is_tty", return_value=True),
            patch("gguf_run.tui.platform.system", return_value="Linux"),
            contextlib.redirect_stdout(buf),
        ):
            tui.clear_screen()
        self.assertIn("\x1b[2J", buf.getvalue())

        with (
            patch("gguf_run.tui.is_tty", return_value=True),
            patch("gguf_run.tui.platform.system", return_value="Windows"),
            patch("gguf_run.tui._enable_windows_vt", return_value=False),
            patch("gguf_run.tui.subprocess.run", side_effect=OSError("cls missing")),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            tui.clear_screen()

        with (
            patch("gguf_run.tui.is_tty", return_value=True),
            patch("gguf_run.tui.platform.system", return_value="Windows"),
            patch("gguf_run.tui._enable_windows_vt", return_value=False),
            patch("gguf_run.tui.subprocess.run", side_effect=subprocess.TimeoutExpired("cls", 1)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            tui.clear_screen()

    def test_launch_gui_import_error_is_wrapped(self) -> None:
        with patch.dict(sys.modules, {"tkinter": None}):
            with self.assertRaisesRegex(RuntimeError, "tkinter GUI unavailable"):
                gui.launch_gui(config_path=Path(tempfile.gettempdir()) / "never-used.json")

    def test_launch_gui_no_display_is_wrapped(self) -> None:
        import types

        fake = types.ModuleType("tkinter")

        class FakeTclError(Exception):
            pass

        class FakeTk:
            def __init__(self) -> None:
                raise FakeTclError("no display name and no $DISPLAY environment variable")

        fake.TclError = FakeTclError  # type: ignore[attr-defined]
        fake.Tk = FakeTk  # type: ignore[attr-defined]
        fake.filedialog = types.ModuleType("tkinter.filedialog")  # type: ignore[attr-defined]
        fake.messagebox = types.ModuleType("tkinter.messagebox")  # type: ignore[attr-defined]
        fake.ttk = types.ModuleType("tkinter.ttk")  # type: ignore[attr-defined]
        fake.font = types.ModuleType("tkinter.font")  # type: ignore[attr-defined]
        with (
            patch.dict(
                sys.modules,
                {
                    "tkinter": fake,
                    "tkinter.filedialog": fake.filedialog,
                    "tkinter.messagebox": fake.messagebox,
                    "tkinter.ttk": fake.ttk,
                    "tkinter.font": fake.font,
                },
            ),
            patch("gguf_run.gui.load_config", return_value=AppConfig()),
            patch("gguf_run.gui._enable_dpi_awareness"),
        ):
            with self.assertRaisesRegex(RuntimeError, "no display"):
                gui.launch_gui(config_path=Path(tempfile.gettempdir()) / "never-used.json")

    def test_launch_gui_constructs_window_without_display_errors(self) -> None:
        try:
            import tkinter as real_tk
        except Exception as exc:
            self.skipTest(f"tkinter unavailable: {exc}")
        probe = None
        try:
            probe = real_tk.Tk()
        except Exception as exc:
            self.skipTest(f"no usable display: {exc}")
        finally:
            if probe is not None:
                with contextlib.suppress(real_tk.TclError):
                    probe.destroy()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg_path = Path(tmp.name) / "cfg.json"
        from gguf_run.hardware import HardwareInfo

        with (
            patch("tkinter.Tk.mainloop", lambda _self: None),
            patch("gguf_run.gui.load_config", return_value=AppConfig(setup_complete=True)),
            patch("gguf_run.gui.suggest_model_dirs", return_value=[]),
            patch("gguf_run.gui.find_llama_server", return_value=None),
            patch("gguf_run.gui.detect_hardware", return_value=HardwareInfo(16.0, 8.0, 0.0, 0.0)),
            patch("gguf_run.gui.get_server_status", return_value={"running": False}),
            patch("gguf_run.gui.get_opencode_integration_status", return_value={"installed": False}),
            patch("gguf_run.gui.discover_gguf_models", return_value=[]),
        ):
            code = gui.launch_gui(config_path=cfg_path)
        root = real_tk._default_root
        if root is not None:
            with contextlib.suppress(real_tk.TclError):
                root.destroy()
        self.assertEqual(code, 0)
        self.assertFalse(cfg_path.exists())

    def test_render_box_strips_escape_injection_but_keeps_our_styling(self) -> None:
        with patch("gguf_run.tui.colors_enabled", return_value=True):
            lines = tui.render_box(
                "Evil\x1b]52;c;ZXZpbA==\x07", ["body \x1b[31mcolored\x1b[0m \x1b]0;title\x07"]
            )
        joined = "\n".join(lines)
        self.assertNotIn("\x07", joined)
        self.assertNotIn("\x1b]52", joined)
        self.assertNotIn("\x1b]0", joined)
        self.assertIn("\x1b[31mcolored\x1b[0m", joined)
        self.assertEqual(len({tui.visible_len(line) for line in lines}), 1)


if __name__ == "__main__":
    unittest.main()
