"""Unit tests for GGUF discovery, atomic config persistence, and OpenCode sync."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gguf_run.client_sync import (
    get_opencode_integration_status,
    install_opencode_integration,
    sync_opencode_config,
)
from gguf_run.config import AppConfig, load_config, save_config
from gguf_run.discovery import discover_gguf_models, is_runnable_gguf
from tests.test_gguf_meta import _pack_gguf_str, build_synthetic_gguf


class TestDiscoveryConfigSync(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)

    def test_discovery_skips_mmproj_and_secondary_shards(self) -> None:
        payload = build_synthetic_gguf([
            ("general.name", 8, _pack_gguf_str("Demo Model")),
        ])
        good = self.tmp_dir / "demo-Q4_K_M.gguf"
        shard1 = self.tmp_dir / "big-00001-of-00002.gguf"
        shard2 = self.tmp_dir / "big-00002-of-00002.gguf"
        incomplete_shard = self.tmp_dir / "broken-00001-of-00003.gguf"
        mmproj = self.tmp_dir / "mmproj-model-f16.gguf"
        for f in (good, shard1, shard2, incomplete_shard, mmproj):
            f.write_bytes(payload)

        self.assertTrue(is_runnable_gguf(good))
        self.assertTrue(is_runnable_gguf(shard1))
        self.assertFalse(is_runnable_gguf(shard2))
        self.assertFalse(is_runnable_gguf(incomplete_shard))
        self.assertFalse(is_runnable_gguf(mmproj))

        discovered = discover_gguf_models([self.tmp_dir])
        names = {m.path.name for m in discovered}
        self.assertEqual(names, {"demo-Q4_K_M.gguf", "big-00001-of-00002.gguf"})

    def test_discovery_walks_nested_subfolders_case_insensitively(self) -> None:
        payload = build_synthetic_gguf([
            ("general.name", 8, _pack_gguf_str("Nested Model")),
        ])
        nested_dir = self.tmp_dir / "vendor" / "family"
        nested_dir.mkdir(parents=True)
        nested_file = nested_dir / "nested-Q4_K_M.GGUF"
        nested_file.write_bytes(payload)

        discovered = discover_gguf_models([self.tmp_dir])
        self.assertEqual([m.path.name for m in discovered], ["nested-Q4_K_M.GGUF"])

    def test_config_roundtrip_utf8_no_bom(self) -> None:
        cfg_path = self.tmp_dir / "config.json"
        cfg = AppConfig(
            models_dirs=(str(self.tmp_dir),),
            default_ctx=32768,
            default_port=9090,
            last_model=str(self.tmp_dir / "demo.gguf"),
            sync_opencode=False,
        )
        save_config(cfg, path=cfg_path)
        raw_bytes = cfg_path.read_bytes()
        self.assertFalse(raw_bytes.startswith(b"\xef\xbb\xbf"))

        loaded = load_config(path=cfg_path)
        self.assertEqual(loaded, cfg)

    def test_opencode_sync_updates_alias_without_bom(self) -> None:
        oc_path = self.tmp_dir / "opencode.json"
        initial = {
            "providers": {
                "localunc": {
                    "models": {
                        "local-model": {
                            "name": "Old Model (local)",
                            "limit": {"context": 8192},
                        }
                    }
                }
            }
        }
        oc_path.write_text(json.dumps(initial), encoding="utf-8")

        updated, msg = sync_opencode_config(
            "Gemma 4 12B",
            ctx=32768,
            alias="local-model",
            config_path=oc_path,
            reload_client=False,
        )
        self.assertTrue(updated)
        self.assertIn("synced", msg)
        raw = oc_path.read_bytes()
        self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
        parsed = json.loads(raw.decode("utf-8"))
        entry = parsed["providers"]["localunc"]["models"]["local-model"]
        self.assertEqual(entry["name"], "Gemma 4 12B (local)")
        self.assertEqual(entry["limit"]["context"], 32768)

    def test_install_opencode_integration_creates_and_preserves_providers(self) -> None:
        oc_path = self.tmp_dir / "new_opencode.json"
        st_before = get_opencode_integration_status(config_path=oc_path)
        self.assertFalse(st_before["installed"])

        ok, msg = install_opencode_integration(
            host="127.0.0.1",
            port=8085,
            ctx=32768,
            alias="local-model",
            config_path=oc_path,
            reload_client=False,
        )
        self.assertTrue(ok)
        self.assertIn("installed", msg)
        st_after = get_opencode_integration_status(config_path=oc_path)
        self.assertTrue(st_after["installed"])
        self.assertEqual(st_after["provider_key"], "gguf-run")
        self.assertEqual(st_after["base_url"], "http://127.0.0.1:8085/v1")

        # Existing unrelated providers must be preserved when updating
        data = json.loads(oc_path.read_text(encoding="utf-8"))
        data["providers"]["other"] = {"name": "Keep Me"}
        oc_path.write_text(json.dumps(data), encoding="utf-8")

        ok2, msg2 = install_opencode_integration(
            host="127.0.0.1",
            port=8090,
            ctx=65536,
            alias="local-model",
            config_path=oc_path,
            reload_client=False,
        )
        self.assertTrue(ok2)
        self.assertIn("updated", msg2)
        final = json.loads(oc_path.read_text(encoding="utf-8"))
        self.assertIn("other", final["providers"])
        self.assertEqual(final["providers"]["gguf-run"]["settings"]["baseURL"], "http://127.0.0.1:8090/v1")
        self.assertEqual(final["providers"]["gguf-run"]["models"]["local-model"]["limit"]["context"], 65536)
        self.assertTrue(oc_path.with_suffix(".json.bak").is_file())

    def test_config_extra_fields_roundtrip_and_validation(self) -> None:
        cfg_path = self.tmp_dir / "extra_config.json"
        cfg = AppConfig(
            models_dirs=(str(self.tmp_dir),),
            extra_server_args=("--parallel", "2"),
            flash_attn=True,
            window_geometry="1180x760+10+20",
        )
        save_config(cfg, path=cfg_path)
        loaded = load_config(path=cfg_path)
        self.assertEqual(loaded, cfg)

        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["extra_server_args"], ["--parallel", "2"])
        self.assertEqual(raw["window_geometry"], "1180x760+10+20")
        self.assertTrue(raw["flash_attn"])
        raw["window_geometry"] = "not-a-geometry"
        raw["flash_attn"] = "yes"
        cfg_path.write_text(json.dumps(raw), encoding="utf-8")
        reloaded = load_config(path=cfg_path)
        self.assertIsNone(reloaded.window_geometry)
        self.assertFalse(reloaded.flash_attn)

    def test_opencode_sync_supports_jsonc_and_singular_provider_schema(self) -> None:
        oc_path = self.tmp_dir / "jsonc_opencode.json"
        oc_path.write_text(
            '{\n'
            '  // user comment\n'
            '  "$schema": "https://opencode.ai/config.json",\n'
            '  "provider": {\n'
            '    "my-local": {\n'
            '      "options": {"baseURL": "http://127.0.0.1:8080/v1"},\n'
            '      "models": {\n'
            '        "local-model": {"name": "Old"}, /// trailing comment\n'
            '      },\n'
            '    },\n'
            '  },\n'
            '}\n',
            encoding="utf-8",
        )
        st = get_opencode_integration_status(alias="local-model", config_path=oc_path)
        self.assertTrue(st["installed"])
        self.assertEqual(st["status"], "ok")
        self.assertEqual(st["provider_key"], "my-local")
        self.assertEqual(st["schema"], "provider")

        ok, msg = install_opencode_integration(
            host="127.0.0.1",
            port=8095,
            ctx=32768,
            alias="local-model",
            model_name="Qwen Coder",
            config_path=oc_path,
            reload_client=False,
        )
        self.assertTrue(ok, msg)
        data = json.loads(oc_path.read_text(encoding="utf-8"))
        self.assertNotIn("providers", data)
        prov = data["provider"]["my-local"]
        self.assertEqual(prov["options"]["baseURL"], "http://127.0.0.1:8095/v1")
        self.assertEqual(prov["models"]["local-model"]["name"], "Qwen Coder (local)")
        self.assertEqual(prov["models"]["local-model"]["limit"]["context"], 32768)
        self.assertEqual(prov["models"]["local-model"]["modelID"], "local-model")

    def test_opencode_status_reports_invalid_json_and_unsupported_schema(self) -> None:
        broken = self.tmp_dir / "broken_opencode.json"
        broken.write_text("{not json", encoding="utf-8")
        st = get_opencode_integration_status(config_path=broken)
        self.assertFalse(st["installed"])
        self.assertEqual(st["status"], "invalid_json")
        self.assertIsNotNone(st["error"])

        empty = self.tmp_dir / "empty_opencode.json"
        empty.write_text("{}\n", encoding="utf-8")
        st2 = get_opencode_integration_status(config_path=empty)
        self.assertFalse(st2["installed"])
        self.assertEqual(st2["status"], "unsupported_schema")

    def test_opencode_sync_updates_duplicate_aliases_and_skips_noop_writes(self) -> None:
        oc_path = self.tmp_dir / "dup_opencode.json"
        initial = {
            "providers": {
                "one": {"models": {"local-model": {"name": "A", "limit": {"context": 4096}}}},
                "two": {"models": {"local-model": {"name": "B", "limit": {"context": 4096}}}},
            }
        }
        oc_path.write_text(json.dumps(initial), encoding="utf-8")
        st = get_opencode_integration_status(alias="local-model", config_path=oc_path)
        self.assertTrue(st["duplicate_matches"])

        ok, msg = sync_opencode_config(
            "Model X",
            ctx=16384,
            alias="local-model",
            host="127.0.0.1",
            port=8081,
            config_path=oc_path,
            reload_client=False,
        )
        self.assertTrue(ok, msg)
        data = json.loads(oc_path.read_text(encoding="utf-8"))
        for key in ("one", "two"):
            entry = data["providers"][key]["models"]["local-model"]
            self.assertEqual(entry["modelID"], "local-model")
            self.assertEqual(entry["name"], "Model X (local)")
            self.assertEqual(entry["limit"]["context"], 16384)

        bak = oc_path.with_suffix(".json.bak")
        self.assertTrue(bak.is_file())
        bak.unlink()
        ok2, msg2 = sync_opencode_config(
            "Model X",
            ctx=16384,
            alias="local-model",
            host="127.0.0.1",
            port=8081,
            config_path=oc_path,
            reload_client=False,
        )
        self.assertTrue(ok2, msg2)
        self.assertIn("already up to date", msg2)
        self.assertFalse(bak.exists())

    def test_opencode_reload_failure_is_reported_in_message(self) -> None:
        oc_path = self.tmp_dir / "reload_opencode.json"
        oc_path.write_text(
            json.dumps({"providers": {"p": {"models": {"local-model": {"name": "Old"}}}}}),
            encoding="utf-8",
        )
        fake_proc = type("Proc", (), {"returncode": 2, "stdout": "", "stderr": "reload exploded\nmore"})()
        with (
            patch("gguf_run.client_sync.shutil.which", return_value="opencode"),
            patch("gguf_run.client_sync.subprocess.run", return_value=fake_proc),
        ):
            ok, msg = sync_opencode_config(
                "Model Y",
                ctx=8192,
                alias="local-model",
                config_path=oc_path,
                reload_client=True,
            )
        self.assertTrue(ok)
        self.assertIn("opencode reload failed", msg)
        self.assertIn("exited 2", msg)
        self.assertIn("reload exploded", msg)

    def test_discovery_survives_unreadable_metadata(self) -> None:
        payload = build_synthetic_gguf([("general.name", 8, _pack_gguf_str("Good Model"))])
        good = self.tmp_dir / "good-Q4_K_M.gguf"
        broken = self.tmp_dir / "broken-Q8_0.gguf"
        good.write_bytes(payload)
        broken.write_bytes(payload)

        def fake_read(path: Path):
            if path.name == "broken-Q8_0.gguf":
                raise OSError("permission denied")
            from gguf_run.gguf_meta import read_gguf_metadata as real_read

            return real_read(path)

        with patch("gguf_run.discovery.read_gguf_metadata", side_effect=fake_read):
            models = discover_gguf_models([self.tmp_dir])
        names = {m.path.name: m for m in models}
        self.assertIn("good-Q4_K_M.gguf", names)
        self.assertIn("broken-Q8_0.gguf", names)
        self.assertEqual(names["good-Q4_K_M.gguf"].display_name, "Good Model")
        self.assertFalse(names["broken-Q8_0.gguf"].header_parsed)
        self.assertEqual(names["broken-Q8_0.gguf"].display_name, "broken-Q8_0")

    def test_install_into_existing_config_without_providers_block(self) -> None:
        import contextlib
        import io

        for name, payload in [
            ("empty_obj.json", "{}\n"),
            ("schema_only.json", json.dumps({"$schema": "https://opencode.ai/config.json"})),
            ("bad_providers.json", json.dumps({"providers": []})),
        ]:
            oc_path = self.tmp_dir / name
            oc_path.write_text(payload, encoding="utf-8")
            ok, msg = install_opencode_integration(
                host="127.0.0.1",
                port=8091,
                ctx=16384,
                alias="local-model",
                config_path=oc_path,
                reload_client=False,
            )
            self.assertTrue(ok, f"{name}: {msg}")
            self.assertEqual(msg.startswith("installed") or "updated" in msg, True, msg)
            data = json.loads(oc_path.read_text(encoding="utf-8"))
            self.assertIn("providers", data)
            self.assertIn("gguf-run", data["providers"])
            st = get_opencode_integration_status(config_path=oc_path)
            self.assertTrue(st["installed"])
            self.assertEqual(st["base_url"], "http://127.0.0.1:8091/v1")

        # A status check for an existing {} config still reports unsupported_schema
        # until install creates the providers block, once it is installed it is ok.
        empty = self.tmp_dir / "status_empty_obj.json"
        empty.write_text("{}\n", encoding="utf-8")
        self.assertEqual(get_opencode_integration_status(config_path=empty)["status"], "unsupported_schema")
        self.assertTrue(install_opencode_integration(config_path=empty, reload_client=False)[0])
        self.assertTrue(get_opencode_integration_status(config_path=empty)["installed"])

    def test_install_and_status_handle_blank_and_non_utf8_files(self) -> None:
        blank = self.tmp_dir / "blank_opencode.json"
        blank.write_bytes(b"")
        st = get_opencode_integration_status(config_path=blank)
        self.assertFalse(st["installed"])
        self.assertEqual(st["status"], "missing_file")
        ok, msg = install_opencode_integration(
            host="127.0.0.1", port=8080, ctx=8192, alias="local-model",
            config_path=blank, reload_client=False,
        )
        self.assertTrue(ok, msg)
        self.assertTrue(get_opencode_integration_status(config_path=blank)["installed"])

        bad_utf8 = self.tmp_dir / "bad_utf8_opencode.json"
        raw_bad = b"\xff\xfe{not utf8}"
        bad_utf8.write_bytes(raw_bad)
        st_bad = get_opencode_integration_status(config_path=bad_utf8)
        self.assertFalse(st_bad["installed"])
        self.assertEqual(st_bad["status"], "read_error")
        self.assertIsNotNone(st_bad["error"])
        ok_bad, _msg_bad = install_opencode_integration(config_path=bad_utf8, reload_client=False)
        self.assertFalse(ok_bad)
        self.assertEqual(bad_utf8.read_bytes(), raw_bad)

    def test_jsonc_rewrite_is_disclosed_with_backup(self) -> None:
        oc_path = self.tmp_dir / "jsonc_note.json"
        oc_path.write_text(
            '{\n  // comment\n  "providers": {"p": {"models": {"local-model": {"name": "Old"}}}}\n}\n',
            encoding="utf-8",
        )
        ok, msg = install_opencode_integration(
            host="127.0.0.1", port=8080, ctx=16384, alias="local-model",
            config_path=oc_path, reload_client=False,
        )
        self.assertTrue(ok, msg)
        self.assertIn("JSONC comments", msg)
        self.assertIn("jsonc_note.json.bak", msg)
        self.assertTrue(oc_path.with_suffix(".json.bak").is_file())
        json.loads(oc_path.read_text(encoding="utf-8"))

    def test_ipv6_hosts_are_bracketed_and_endpoint_mismatch_reported(self) -> None:
        oc_path = self.tmp_dir / "v6_opencode.json"
        ok, msg = install_opencode_integration(
            host="::1", port=8086, ctx=16384, alias="local-model",
            config_path=oc_path, reload_client=False,
        )
        self.assertTrue(ok, msg)
        data = json.loads(oc_path.read_text(encoding="utf-8"))
        self.assertEqual(data["providers"]["gguf-run"]["settings"]["baseURL"], "http://[::1]:8086/v1")

        st = get_opencode_integration_status(
            alias="local-model", config_path=oc_path, host="::1", port=8086
        )
        self.assertTrue(st["installed"])
        self.assertFalse(st["endpoint_mismatch"])
        self.assertEqual(st["expected_base_url"], "http://[::1]:8086/v1")

        st_wrong = get_opencode_integration_status(
            alias="local-model", config_path=oc_path, host="127.0.0.1", port=8086
        )
        self.assertTrue(st_wrong["installed"])
        self.assertTrue(st_wrong["endpoint_mismatch"])
        self.assertEqual(st_wrong["expected_base_url"], "http://127.0.0.1:8086/v1")

        updated, msg2 = sync_opencode_config(
            "Model", 16384, alias="local-model", host="[::1]", port=9099,
            config_path=oc_path, reload_client=False,
        )
        self.assertTrue(updated, msg2)
        data2 = json.loads(oc_path.read_text(encoding="utf-8"))
        self.assertEqual(data2["providers"]["gguf-run"]["settings"]["baseURL"], "http://[::1]:9099/v1")

    def test_install_can_prune_previous_alias(self) -> None:
        oc_path = self.tmp_dir / "rename_opencode.json"
        ok, msg = install_opencode_integration(
            host="127.0.0.1", port=8080, ctx=16384, alias="local-model",
            config_path=oc_path, reload_client=False,
        )
        self.assertTrue(ok, msg)
        ok2, msg2 = install_opencode_integration(
            host="127.0.0.1", port=8080, ctx=16384, alias="new-model",
            previous_alias="local-model", config_path=oc_path, reload_client=False,
        )
        self.assertTrue(ok2, msg2)
        models = json.loads(oc_path.read_text(encoding="utf-8"))["providers"]["gguf-run"]["models"]
        self.assertIn("new-model", models)
        self.assertNotIn("local-model", models)

    def test_config_quarantine_bak_format_version_and_validation(self) -> None:
        import contextlib
        import io

        from gguf_run.config import CONFIG_FORMAT_VERSION, ConfigVersionError

        cfg_path = self.tmp_dir / "cfg.json"
        corrupt_text = "{truncated"
        cfg_path.write_text(corrupt_text, encoding="utf-8")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            loaded = load_config(path=cfg_path)
        self.assertEqual(loaded, AppConfig())
        self.assertIn("corrupt JSON", stderr.getvalue())
        quarantine = self.tmp_dir / "cfg.json.corrupt"
        self.assertTrue(quarantine.is_file())
        self.assertEqual(quarantine.read_text(encoding="utf-8"), corrupt_text)
        self.assertEqual(cfg_path.read_text(encoding="utf-8"), corrupt_text)

        save_config(AppConfig(alias="first"), path=cfg_path)
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["format_version"], CONFIG_FORMAT_VERSION)
        # Unknown keys from other tools survive a load/save roundtrip.
        raw["other_tool"] = {"mode": "keep"}
        cfg_path.write_text(json.dumps(raw), encoding="utf-8")
        with_extras = load_config(path=cfg_path)
        save_config(replace(with_extras, alias="second"), path=cfg_path)
        raw_saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(raw_saved["other_tool"], {"mode": "keep"})
        self.assertEqual(raw_saved["alias"], "second")
        # Restore state for the .bak assertions below.
        save_config(AppConfig(alias="first"), path=cfg_path)
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertNotIn("other_tool", raw)
        save_config(AppConfig(alias="second"), path=cfg_path)
        bak = self.tmp_dir / "cfg.json.bak"
        self.assertTrue(bak.is_file())
        self.assertEqual(json.loads(bak.read_text(encoding="utf-8"))["alias"], "first")
        self.assertEqual(load_config(path=cfg_path).alias, "second")

        # Newer format_version: refused by loader without quarantine/modification,
        # and save_config refuses to overwrite it.
        newer_path = self.tmp_dir / "newer.json"
        newer_payload = json.dumps({"format_version": CONFIG_FORMAT_VERSION + 1, "alias": "future"})
        newer_path.write_text(newer_payload, encoding="utf-8")
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            newer_loaded = load_config(path=newer_path)
        self.assertEqual(newer_loaded, AppConfig())
        self.assertIn("unsupported format_version", stderr.getvalue())
        self.assertEqual(newer_path.read_text(encoding="utf-8"), newer_payload)
        self.assertFalse(self.tmp_dir.joinpath("newer.json.corrupt").exists())
        with self.assertRaises(ConfigVersionError):
            save_config(AppConfig(), path=newer_path)
        self.assertEqual(newer_path.read_text(encoding="utf-8"), newer_payload)
        with self.assertRaises(OSError):
            save_config(AppConfig(), path=newer_path)

        # Invalid stored fields are normalized on load.
        bad_fields = self.tmp_dir / "bad_fields.json"
        bad_fields.write_text(
            json.dumps({
                "format_version": 1,
                "default_ctx": 1000000000,
                "default_host": "bad host",
                "alias": "bad alias",
            }),
            encoding="utf-8",
        )
        normalized = load_config(path=bad_fields)
        self.assertEqual(normalized.default_ctx, 16384)
        self.assertEqual(normalized.default_host, "127.0.0.1")
        self.assertEqual(normalized.alias, "local-model")


if __name__ == "__main__":
    unittest.main()
