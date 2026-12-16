"""Unit tests for the interactive settings menu."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gguf_run.cli import parse_context_value
from gguf_run.config import AppConfig, load_config
from gguf_run.settings_menu import (
    prompt_main_menu_action,
    run_first_run_setup,
    run_settings_menu,
)


class TestSettingsMenu(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)

    def test_settings_menu_updates_and_persists_all_options(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        cache_path = self.tmp_dir / "hf_cache.json"
        cache_path.write_text('{"k": {}}\n', encoding="utf-8")

        models_dir = self.tmp_dir / "models"
        models_dir.mkdir()
        fake_exe = self.tmp_dir / "llama-server.exe"
        fake_exe.write_bytes(b"exe")

        inputs = [
            "1", "b",                 # browse models dir
            "2", str(fake_exe),       # custom llama-server path
            "3", "32k",               # default context
            "4", "0.0.0.0:9001",      # host & port
            "5", "my-local",          # alias
            "6",                      # toggle OpenCode sync OFF
            "7",                      # toggle HF lookup OFF
            "8",                      # clear HF cache
            "0",                      # back
        ]
        with (
            patch("builtins.input", side_effect=inputs),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            updated = run_settings_menu(
                AppConfig(),
                config_path=cfg_path,
                browse_folder_fn=lambda: str(models_dir),
                parse_ctx_fn=parse_context_value,
                hf_cache_path=cache_path,
            )

        self.assertEqual(updated.models_dirs, (str(models_dir.resolve()),))
        self.assertEqual(updated.llama_server_path, str(fake_exe.resolve()))
        self.assertEqual(updated.default_ctx, 32768)
        self.assertEqual(updated.default_host, "0.0.0.0")
        self.assertEqual(updated.default_port, 9001)
        self.assertEqual(updated.alias, "my-local")
        self.assertFalse(updated.sync_opencode)
        self.assertFalse(updated.hf_lookup)
        self.assertFalse(cache_path.exists())

        reloaded = load_config(path=cfg_path)
        self.assertEqual(reloaded, updated)

    def test_first_run_setup_wizard_completes_and_saves(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        models_dir = self.tmp_dir / "my-ggufs"
        models_dir.mkdir()

        inputs = [
            "b",      # Step 1: browse models folder
            "",       # Step 2: keep auto-detect engine
            "32k",    # Step 3: default context 32768
            "n",      # Step 4: disable HF lookup
        ]
        with (
            patch("builtins.input", side_effect=inputs),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cfg = run_first_run_setup(
                AppConfig(),
                config_path=cfg_path,
                browse_folder_fn=lambda: str(models_dir),
                parse_ctx_fn=parse_context_value,
                suggest_dirs_fn=lambda: [],
                find_engine_fn=lambda _p: None,
            )

        self.assertTrue(cfg.setup_complete)
        self.assertEqual(cfg.models_dirs, (str(models_dir.resolve()),))
        self.assertEqual(cfg.default_ctx, 32768)
        self.assertFalse(cfg.hf_lookup)
        self.assertEqual(load_config(path=cfg_path), cfg)

    def test_first_run_setup_eof_does_not_mark_complete(self) -> None:
        cfg_path = self.tmp_dir / "eof_config.json"
        with (
            patch("builtins.input", side_effect=EOFError),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cfg = run_first_run_setup(
                AppConfig(),
                config_path=cfg_path,
                suggest_dirs_fn=lambda: [],
                find_engine_fn=lambda _p: None,
            )
        self.assertFalse(cfg.setup_complete)
        self.assertFalse(cfg_path.exists())

    def test_settings_menu_rejects_bare_ipv6_and_empty_folder(self) -> None:
        cfg_path = self.tmp_dir / "v6_config.json"
        inputs = [
            "1", "+", "1", "", "4", "::1", "0",
        ]
        with (
            patch("builtins.input", side_effect=inputs),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            updated = run_settings_menu(
                AppConfig(),
                config_path=cfg_path,
                parse_ctx_fn=parse_context_value,
            )
        self.assertEqual(updated.default_host, "127.0.0.1")
        self.assertEqual(updated.default_port, 8080)
        self.assertEqual(updated.models_dirs, ())

    def test_parse_context_upper_bound(self) -> None:
        self.assertIsNotNone(parse_context_value("64k"))
        self.assertIsNotNone(parse_context_value("4096k"))
        self.assertIsNone(parse_context_value("999999999999999999k"))

    def test_main_menu_action_mapping(self) -> None:
        status = {"running": False, "ready": False, "host": "127.0.0.1", "port": 8080}
        oc = {"installed": False, "provider_key": None}
        for typed, expected in [
            ("", "launch"),
            ("1", "launch"),
            ("2", "quick"),
            ("5", "settings"),
            ("6", "opencode"),
            ("7", "setup"),
            ("0", "quit"),
        ]:
            with (
                patch("builtins.input", side_effect=[typed]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(
                    prompt_main_menu_action(AppConfig(), status, opencode_status=oc),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
