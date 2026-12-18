"""Unit tests for model type classification and cached Hugging Face lookup."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gguf_run.gguf_meta import GgufMetadata, classify_model_type, extract_hf_repo_id
from gguf_run.hf_lookup import HfModelInfo, enrich_models_with_hf


class TestHfLookupAndModelTypes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)

    def test_extract_hf_repo_id(self) -> None:
        self.assertEqual(
            extract_hf_repo_id("https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct-GGUF"),
            "Qwen/Qwen2.5-Coder-7B-Instruct-GGUF",
        )
        self.assertIsNone(extract_hf_repo_id("https://example.com/model"))
        self.assertIsNone(extract_hf_repo_id(None))

    def test_classify_model_type_from_headers_and_hf_pipeline(self) -> None:
        self.assertEqual(classify_model_type("Qwen2.5 Coder 7B"), "code")
        self.assertEqual(classify_model_type("Qwen3-VL-8B-Instruct"), "vision")
        self.assertEqual(classify_model_type("DeepSeek-R1-Distill-Qwen-7B"), "reason")
        self.assertEqual(classify_model_type("nomic-embed-text-v1.5"), "embed")
        self.assertEqual(classify_model_type("flux-abliterated-v2"), "image")
        self.assertEqual(classify_model_type("Kokoro-82M"), "audio")
        self.assertEqual(classify_model_type("Llama 3.2 3B Instruct"), "chat")
        # Words containing 'code' as a substring must NOT be misclassified as 'code'
        self.assertEqual(classify_model_type("Universal-Decoder-7B"), "chat")
        self.assertEqual(classify_model_type("Unicode-Chat-8B"), "chat")
        self.assertEqual(
            classify_model_type("Generic Model", pipeline_tag="image-text-to-text"),
            "vision",
        )

    def test_enrich_models_uses_and_persists_cache(self) -> None:
        cache_file = self.tmp_dir / "hf_cache.json"
        meta = GgufMetadata(
            path=self.tmp_dir / "demo-model-Q4_K_M.gguf",
            file_size_bytes=1024,
            display_name="Demo Vision Model",
            model_type="chat",
        )
        fake_info = HfModelInfo(
            repo_id="org/Demo-Vision-Model",
            pipeline_tag="image-text-to-text",
            model_type="vision",
            tags=("vision", "gguf"),
        )
        with patch("gguf_run.hf_lookup.fetch_hf_model_info", return_value=fake_info) as mock_fetch:
            first = enrich_models_with_hf([meta], enabled=True, cache_path=cache_file)
            self.assertEqual(mock_fetch.call_count, 1)
            self.assertEqual(first[0].model_type, "vision")
            self.assertEqual(first[0].hf_repo, "org/Demo-Vision-Model")
            self.assertTrue(cache_file.is_file())

            # Second run must hit cache without calling HF API again
            second = enrich_models_with_hf([meta], enabled=True, cache_path=cache_file)
            self.assertEqual(mock_fetch.call_count, 1)
            self.assertEqual(second[0].model_type, "vision")

        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        self.assertEqual(len(raw), 1)

    def test_enrich_models_caches_misses_to_avoid_repeat_network_stalls(self) -> None:
        cache_file = self.tmp_dir / "hf_miss_cache.json"
        meta = GgufMetadata(
            path=self.tmp_dir / "custom-local-model.gguf",
            file_size_bytes=1024,
            display_name="Custom Local Model",
            model_type="chat",
        )
        progress_msgs: list[str] = []
        with patch("gguf_run.hf_lookup.fetch_hf_model_info", return_value=None) as mock_fetch:
            enrich_models_with_hf(
                [meta],
                enabled=True,
                cache_path=cache_file,
                on_progress=progress_msgs.append,
            )
            self.assertEqual(mock_fetch.call_count, 1)
            self.assertEqual(len(progress_msgs), 1)
            # Second run must NOT re-query HF for the cached miss
            enrich_models_with_hf([meta], enabled=True, cache_path=cache_file)
            self.assertEqual(mock_fetch.call_count, 1)

    def test_transient_fetch_errors_are_not_cached(self) -> None:
        from gguf_run.hf_lookup import FetchError

        cache_file = self.tmp_dir / "hf_transient_cache.json"
        meta = GgufMetadata(
            path=self.tmp_dir / "custom-local-model.gguf",
            file_size_bytes=1024,
            display_name="Custom Local Model",
            model_type="chat",
        )
        with patch("gguf_run.hf_lookup.fetch_hf_model_info", side_effect=FetchError("offline")) as mock_fetch:
            enrich_models_with_hf([meta], enabled=True, cache_path=cache_file)
            self.assertEqual(mock_fetch.call_count, 1)
            self.assertFalse(cache_file.exists())
            # A later run retries because the outage was never cached as a miss.
            enrich_models_with_hf([meta], enabled=True, cache_path=cache_file)
            self.assertEqual(mock_fetch.call_count, 2)

    def test_http_get_json_distinguishes_404_from_transient_errors(self) -> None:
        import urllib.error
        from unittest.mock import MagicMock

        from gguf_run.hf_lookup import FetchError, _http_get_json

        not_found = urllib.error.HTTPError("https://huggingface.co/api/models/org/x", 404, "Not Found", {}, None)
        opener = MagicMock()
        opener.open.side_effect = not_found
        with patch("gguf_run.hf_lookup.urllib.request.build_opener", return_value=opener):
            self.assertIsNone(_http_get_json("https://huggingface.co/api/models/org/x"))
        not_found.close()

        unavailable = urllib.error.HTTPError("https://huggingface.co/api/models/org/x", 503, "Unavailable", {}, None)
        opener = MagicMock()
        opener.open.side_effect = unavailable
        with patch("gguf_run.hf_lookup.urllib.request.build_opener", return_value=opener):
            with self.assertRaises(FetchError):
                _http_get_json("https://huggingface.co/api/models/org/x")
        unavailable.close()

        opener = MagicMock()
        opener.open.side_effect = urllib.error.URLError("dns failure")
        with patch("gguf_run.hf_lookup.urllib.request.build_opener", return_value=opener):
            with self.assertRaises(FetchError):
                _http_get_json("https://huggingface.co/api/models/org/x")

    def test_fetch_model_info_propagates_transient_error(self) -> None:
        from gguf_run.hf_lookup import FetchError, fetch_hf_model_info

        meta = GgufMetadata(
            path=self.tmp_dir / "x.gguf",
            file_size_bytes=1,
            display_name="x",
            hf_repo="org/x",
        )
        with patch("gguf_run.hf_lookup._http_get_json", side_effect=FetchError("503")):
            with self.assertRaises(FetchError):
                fetch_hf_model_info(meta)

    def test_http_get_json_success_oversized_bad_json_and_non_hf_url(self) -> None:
        from unittest.mock import MagicMock

        from gguf_run.hf_lookup import FetchError, _http_get_json

        class _Resp:
            def __init__(self, status: int, payload: bytes) -> None:
                self.status = status
                self._payload = payload

            def read(self, _size: int = -1) -> bytes:
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

        opener = MagicMock()
        opener.open.return_value = _Resp(200, b'{"id": "org/x"}')
        with patch("gguf_run.hf_lookup.urllib.request.build_opener", return_value=opener):
            self.assertEqual(_http_get_json("https://huggingface.co/api/models/org/x"), {"id": "org/x"})

        opener = MagicMock()
        opener.open.return_value = _Resp(200, b"x" * 40)
        with (
            patch("gguf_run.hf_lookup.MAX_HTTP_RESPONSE_BYTES", 10),
            patch("gguf_run.hf_lookup.urllib.request.build_opener", return_value=opener),
        ):
            with self.assertRaisesRegex(FetchError, "too large"):
                _http_get_json("https://huggingface.co/api/models/org/x")

        opener = MagicMock()
        opener.open.return_value = _Resp(200, b"{not json")
        with patch("gguf_run.hf_lookup.urllib.request.build_opener", return_value=opener):
            with self.assertRaisesRegex(FetchError, "Invalid JSON"):
                _http_get_json("https://huggingface.co/api/models/org/x")

        for bad_url in ("https://evil.example/x", "http://huggingface.co/api/models/x"):
            with self.assertRaises(ValueError):
                _http_get_json(bad_url)

    def test_fetch_search_fallback_skips_irrelevant_hits(self) -> None:
        from gguf_run.hf_lookup import fetch_hf_model_info

        meta = GgufMetadata(
            path=self.tmp_dir / "Some-Qwen-Model-Q4_K_M.gguf",
            file_size_bytes=1024,
            display_name="Some Qwen Model",
            hf_repo=None,
        )
        results = [
            {"id": "org/unrelated-xyz", "pipeline_tag": "text-generation"},
            {"id": "org/Qwen-Model-GGUF", "pipeline_tag": "text-generation", "tags": ["gguf"]},
        ]
        with patch("gguf_run.hf_lookup._http_get_json", return_value=results) as mock_get:
            info = fetch_hf_model_info(meta)
        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info.repo_id, "org/Qwen-Model-GGUF")
        self.assertIn("search=", mock_get.call_args.args[0])

        with patch("gguf_run.hf_lookup._http_get_json", return_value=[{"id": "org/unrelated-xyz"}]):
            self.assertIsNone(fetch_hf_model_info(meta))
        with patch("gguf_run.hf_lookup._http_get_json", return_value={"not": "a-list"}):
            self.assertIsNone(fetch_hf_model_info(meta))

    def test_enrich_caps_lookups_retries_generic_errors_and_applies_cache_when_disabled(self) -> None:
        cache_file = self.tmp_dir / "cap_cache.json"
        metas = [
            GgufMetadata(
                path=self.tmp_dir / f"model-{i}.gguf",
                file_size_bytes=1,
                display_name=f"Model {i}",
                hf_repo=f"org/model-{i}",
            )
            for i in range(3)
        ]
        fake_info = HfModelInfo(repo_id="org/model-0", pipeline_tag="text-generation", model_type="chat")
        with patch("gguf_run.hf_lookup.fetch_hf_model_info", return_value=fake_info) as mock_fetch:
            enrich_models_with_hf(metas, enabled=True, cache_path=cache_file, max_lookups=2)
            self.assertEqual(mock_fetch.call_count, 2)

        generic_cache = self.tmp_dir / "generic_cache.json"
        meta = GgufMetadata(
            path=self.tmp_dir / "x.gguf", file_size_bytes=1, display_name="X Model", hf_repo="org/x"
        )
        with patch("gguf_run.hf_lookup.fetch_hf_model_info", side_effect=RuntimeError("boom")) as mock_fetch:
            enrich_models_with_hf([meta], enabled=True, cache_path=generic_cache)
            enrich_models_with_hf([meta], enabled=True, cache_path=generic_cache)
            self.assertEqual(mock_fetch.call_count, 2)
            self.assertFalse(generic_cache.exists())

        cached = self.tmp_dir / "cached_only.json"
        cached.write_text(
            json.dumps({
                "repo:org/cached": {
                    "repo_id": "org/cached",
                    "pipeline_tag": "feature-extraction",
                    "model_type": "embed",
                    "tags": ["gguf"],
                }
            }),
            encoding="utf-8",
        )
        monkey = GgufMetadata(
            path=self.tmp_dir / "cached.gguf", file_size_bytes=1, display_name="Cached", hf_repo="org/cached"
        )
        with patch("gguf_run.hf_lookup.fetch_hf_model_info") as mock_fetch:
            result = enrich_models_with_hf([monkey], enabled=False, cache_path=cached)
        mock_fetch.assert_not_called()
        self.assertEqual(result[0].model_type, "embed")
        self.assertEqual(result[0].hf_repo, "org/cached")

    def test_corrupt_cache_file_is_ignored(self) -> None:
        cache_file = self.tmp_dir / "corrupt_cache.json"
        cache_file.write_text("{broken", encoding="utf-8")
        meta = GgufMetadata(path=self.tmp_dir / "x.gguf", file_size_bytes=1, display_name="Xmodel", hf_repo="org/x")
        fake_info = HfModelInfo(repo_id="org/x", pipeline_tag="text-generation", model_type="chat")
        with patch("gguf_run.hf_lookup.fetch_hf_model_info", return_value=fake_info):
            result = enrich_models_with_hf([meta], enabled=True, cache_path=cache_file)
        self.assertEqual(result[0].hf_repo, "org/x")

    def test_enrich_returns_within_bounded_wall_time_on_stalled_lookup(self) -> None:
        import threading
        import time

        release = threading.Event()
        meta = GgufMetadata(
            path=self.tmp_dir / "stalled.gguf",
            file_size_bytes=1,
            display_name="Stalled Model",
            hf_repo="org/stalled",
        )

        def slow_fetch(_meta, timeout=1.5):
            release.wait(5.0)
            return None

        cache_file = self.tmp_dir / "stall_cache.json"
        started = time.monotonic()
        with patch("gguf_run.hf_lookup.fetch_hf_model_info", side_effect=slow_fetch):
            enrich_models_with_hf([meta], enabled=True, cache_path=cache_file, timeout=0.05)
        elapsed = time.monotonic() - started
        release.set()
        self.assertLess(elapsed, 1.5)
        self.assertFalse(cache_file.exists())

    def test_oversized_cache_file_is_ignored(self) -> None:
        from gguf_run.hf_lookup import MAX_CACHE_FILE_BYTES, _load_cache

        big = self.tmp_dir / "huge_cache.json"
        with big.open("wb") as handle:
            handle.truncate(MAX_CACHE_FILE_BYTES + 1)
        self.assertEqual(_load_cache(big), {})

    def test_completed_lookup_is_cached_when_another_lookup_stalls(self) -> None:
        import threading

        release = threading.Event()
        slow_meta = GgufMetadata(
            path=self.tmp_dir / "slow.gguf",
            file_size_bytes=1,
            display_name="Slow Model",
            hf_repo="org/slow",
        )
        fast_meta = GgufMetadata(
            path=self.tmp_dir / "fast.gguf",
            file_size_bytes=1,
            display_name="Fast Model",
            hf_repo="org/fast",
        )

        def fake_fetch(meta, timeout=1.5):
            if meta.hf_repo == "org/slow":
                release.wait(3.0)
                return None
            return HfModelInfo(repo_id="org/fast", model_type="chat")

        cache_file = self.tmp_dir / "deadline_cache.json"
        try:
            with (
                patch("gguf_run.hf_lookup.fetch_hf_model_info", side_effect=fake_fetch),
                patch("gguf_run.hf_lookup.ENRICH_DEADLINE_GRACE_SECONDS", 0.01),
            ):
                result = enrich_models_with_hf(
                    [slow_meta, fast_meta],
                    enabled=True,
                    cache_path=cache_file,
                    timeout=0.02,
                )
        finally:
            release.set()
        self.assertEqual(result[1].hf_repo, "org/fast")
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        self.assertIn("repo:org/fast", cached)
        self.assertNotIn("repo:org/slow", cached)

    def test_cache_write_trims_oldest_entries_and_size(self) -> None:
        cache_file = self.tmp_dir / "trim_cache.json"
        seed = {f"q:old{i}": {"not_found": True} for i in range(3)}
        cache_file.write_text(json.dumps(seed), encoding="utf-8")
        meta = GgufMetadata(
            path=self.tmp_dir / "fresh.gguf",
            file_size_bytes=1,
            display_name="Fresh Model",
            hf_repo="org/fresh",
        )
        fake_info = HfModelInfo(repo_id="org/fresh", model_type="chat")
        with (
            patch("gguf_run.hf_lookup.fetch_hf_model_info", return_value=fake_info),
            patch("gguf_run.hf_lookup.MAX_CACHE_ENTRIES", 3),
        ):
            enrich_models_with_hf([meta], enabled=True, cache_path=cache_file)
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        self.assertIn("repo:org/fresh", data)
        self.assertLessEqual(len(data), 3)
        self.assertNotIn("q:old0", data)

        size_file = self.tmp_dir / "size_cache.json"
        metas = [
            GgufMetadata(
                path=self.tmp_dir / f"m{i}.gguf",
                file_size_bytes=1,
                display_name=f"Size Model {i}",
                hf_repo=f"org/model-{i}-with-a-long-name",
            )
            for i in range(3)
        ]
        def fake_fetch(meta, timeout=1.5):
            index = meta.hf_repo.rsplit("-", 1)[-1]
            return HfModelInfo(
                repo_id=meta.hf_repo,
                model_type="chat",
                tags=("gguf", "text-generation", f"tag{index}"),
            )

        with (
            patch("gguf_run.hf_lookup.fetch_hf_model_info", side_effect=fake_fetch),
            patch("gguf_run.hf_lookup.MAX_CACHE_FILE_BYTES", 500),
        ):
            enrich_models_with_hf(metas, enabled=True, cache_path=size_file)
        raw_size = size_file.stat().st_size
        self.assertLessEqual(raw_size, 500)
        self.assertIn("repo:org/model-2-with-a-long-name", json.loads(size_file.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
