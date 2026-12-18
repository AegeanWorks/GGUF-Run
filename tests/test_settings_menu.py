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

    def test_settings_menu_accepts_bare_ipv6_and_ignores_empty_folder(self) -> None:
        cfg_path = self.tmp_dir / "v6_config.json"
        inputs = [
            "1", "+", "1", "", "4", "::1", "4", "[::1]:7001", "4", "myhost", "4", "myhost:9090", "0",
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
        self.assertEqual(updated.default_host, "myhost")
        self.assertEqual(updated.default_port, 9090)
        self.assertEqual(updated.models_dirs, ())

        cfg_path2 = self.tmp_dir / "v6_only.json"
        with (
            patch("builtins.input", side_effect=["4", "::1", "0"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            only_v6 = run_settings_menu(AppConfig(), config_path=cfg_path2, parse_ctx_fn=parse_context_value)
        self.assertEqual(only_v6.default_host, "::1")
        self.assertEqual(only_v6.default_port, 8080)

    def test_settings_menu_rejects_invalid_alias_host_port_and_empty_notice(self) -> None:
        cfg_path = self.tmp_dir / "invalid_config.json"
        out = io.StringIO()
        inputs = [
            "5", "bad alias",
            "5", "",
            "4", "bad host",
            "4", "host:notaport",
            "4", "host:70000",
            "3", "\u00b2",
            "99",
            "0",
        ]
        with (
            patch("builtins.input", side_effect=inputs),
            contextlib.redirect_stdout(out),
        ):
            updated = run_settings_menu(AppConfig(), config_path=cfg_path, parse_ctx_fn=parse_context_value)
        self.assertEqual(updated.alias, "local-model")
        self.assertEqual(updated.default_host, "127.0.0.1")
        self.assertEqual(updated.default_port, 8080)
        self.assertEqual(updated.default_ctx, 16384)
        text = out.getvalue()
        self.assertIn("Invalid model alias", text)
        self.assertIn("Unchanged.", text)
        self.assertIn("Invalid host", text)
        self.assertIn("Invalid port", text)
        self.assertIn("Invalid context", text)
        self.assertIn("Unknown option", text)

    def test_settings_menu_eof_at_subprompt_keeps_running(self) -> None:
        cfg_path = self.tmp_dir / "eof_sub.json"
        with (
            patch("builtins.input", side_effect=["5", EOFError, "0"]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            updated = run_settings_menu(AppConfig(), config_path=cfg_path, parse_ctx_fn=parse_context_value)
        self.assertEqual(updated.alias, "local-model")

    def test_settings_menu_alias_change_syncs_opencode_and_prunes_old(self) -> None:
        cfg_path = self.tmp_dir / "alias_sync.json"
        out = io.StringIO()
        with (
            patch("builtins.input", side_effect=["5", "new-alias", "0"]),
            patch(
                "gguf_run.settings_menu.get_opencode_integration_status",
                return_value={"installed": True, "provider_key": "gguf-run", "status": "ok"},
            ),
            patch(
                "gguf_run.settings_menu.install_opencode_integration",
                return_value=(True, "updated OpenCode provider"),
            ) as mock_install,
            contextlib.redirect_stdout(out),
        ):
            updated = run_settings_menu(AppConfig(), config_path=cfg_path, parse_ctx_fn=parse_context_value)
        self.assertEqual(updated.alias, "new-alias")
        mock_install.assert_called_once_with(
            host="127.0.0.1",
            port=8080,
            ctx=16384,
            alias="new-alias",
            previous_alias="local-model",
        )
        self.assertIn("updated OpenCode provider", out.getvalue())

    def test_settings_display_surfaces_endpoint_mismatch_and_duplicates(self) -> None:
        from gguf_run.settings_menu import _print_settings

        out = io.StringIO()
        status = {
            "installed": True,
            "provider_key": "gguf-run",
            "status": "ok",
            "base_url": "http://127.0.0.1:8080/v1",
            "expected_base_url": "http://127.0.0.1:9090/v1",
            "endpoint_mismatch": True,
            "duplicate_matches": True,
        }
        with (
            patch("gguf_run.settings_menu.get_opencode_integration_status", return_value=status),
            contextlib.redirect_stdout(out),
        ):
            _print_settings(AppConfig(), self.tmp_dir / "cfg.json")
        self.assertIn("endpoint mismatch", out.getvalue())
        self.assertIn("duplicate alias entries", out.getvalue())

    def test_main_menu_surfaces_read_error_status(self) -> None:
        out = io.StringIO()
        status = {"running": False}
        oc = {"installed": False, "status": "read_error", "error": "bad bytes"}
        with (
            patch("builtins.input", side_effect=["0"]),
            contextlib.redirect_stdout(out),
        ):
            action = prompt_main_menu_action(AppConfig(), status, opencode_status=oc)
        self.assertEqual(action, "quit")
        self.assertIn("CONFIG ERROR", out.getvalue())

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

    def test_settings_menu_save_failure_keeps_previous_value(self) -> None:
        cfg_path = self.tmp_dir / "readonly_config.json"
        out = io.StringIO()
        with (
            patch("builtins.input", side_effect=["5", "new-alias", "0"]),
            patch("gguf_run.settings_menu.save_config", side_effect=OSError("disk full")),
            contextlib.redirect_stdout(out),
        ):
            updated = run_settings_menu(AppConfig(), config_path=cfg_path)
        self.assertEqual(updated.alias, "local-model")
        self.assertIn("Could not save settings", out.getvalue())
        self.assertFalse(cfg_path.exists())

    def test_first_run_setup_save_failure_still_returns_in_memory_config(self) -> None:
        cfg_path = self.tmp_dir / "wizard_readonly.json"
        models_dir = self.tmp_dir / "ggufs"
        models_dir.mkdir()
        out = io.StringIO()
        with (
            patch("builtins.input", side_effect=["b", "", "16k", "y"]),
            patch("gguf_run.settings_menu.save_config", side_effect=OSError("disk full")),
            contextlib.redirect_stdout(out),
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
        self.assertEqual(cfg.default_ctx, 16384)
        self.assertIn("could not save config", out.getvalue())
        self.assertFalse(cfg_path.exists())

    def test_first_run_setup_engine_prompt_matches_keep_current_behavior(self) -> None:
        cfg_path = self.tmp_dir / "wizard_engine.json"
        models_dir = self.tmp_dir / "existing_models"
        models_dir.mkdir()
        fake_exe = self.tmp_dir / "llama-server.exe"
        fake_exe.write_bytes(b"exe")
        prompts: list[str] = []
        answers = iter(["", "", "16k", "y"])

        def fake_input(prompt: str = "") -> str:
            prompts.append(prompt)
            return next(answers)

        with (
            patch("builtins.input", side_effect=fake_input),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            cfg = run_first_run_setup(
                AppConfig(models_dirs=(str(models_dir),), llama_server_path=str(fake_exe)),
                config_path=cfg_path,
                parse_ctx_fn=parse_context_value,
                suggest_dirs_fn=lambda: [],
                find_engine_fn=lambda _p: fake_exe,
            )
        self.assertTrue(any("keep current" in prompt for prompt in prompts))
        self.assertEqual(cfg.llama_server_path, str(fake_exe))

    def test_settings_menu_link_exception_is_reported_as_notice(self) -> None:
        cfg_path = self.tmp_dir / "link_error.json"
        out = io.StringIO()
        with (
            patch("builtins.input", side_effect=["9", "0"]),
            patch(
                "gguf_run.settings_menu.install_opencode_integration",
                side_effect=RuntimeError("boom"),
            ),
            contextlib.redirect_stdout(out),
        ):
            run_settings_menu(AppConfig(), config_path=cfg_path)
        self.assertIn("OpenCode / T3 link failed: boom", out.getvalue())


if __name__ == "__main__":
    unittest.main()
