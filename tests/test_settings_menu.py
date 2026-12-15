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
from gguf_run.settings_menu import run_settings_menu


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


if __name__ == "__main__":
    unittest.main()
