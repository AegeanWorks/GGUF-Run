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


if __name__ == "__main__":
    unittest.main()
