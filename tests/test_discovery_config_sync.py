"""Unit tests for GGUF discovery, atomic config persistence, and OpenCode sync."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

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


if __name__ == "__main__":
    unittest.main()
