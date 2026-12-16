"""Unit tests for Hugging Face GGUF search and download helpers."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gguf_run import hf_download
from gguf_run.cli import main
from gguf_run.config import AppConfig


class _FakeResponse:
    def __init__(self, payload: bytes = b"", *, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self._payload = payload
        self.status = status
        self.headers = headers or {"Content-Length": str(len(payload))}

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            data, self._payload = self._payload, b""
            return data
        data, self._payload = self._payload[:size], self._payload[size:]
        return data

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class TestHfDownload(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)

    def test_parse_repo_id_accepts_id_and_url(self) -> None:
        self.assertEqual(hf_download.parse_repo_id("Qwen/Qwen2.5-7B-Instruct-GGUF"), "Qwen/Qwen2.5-7B-Instruct-GGUF")
        self.assertEqual(
            hf_download.parse_repo_id("https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/main"),
            "Qwen/Qwen2.5-7B-Instruct-GGUF",
        )
        for bad in ("", "onlyone", "https://evil.example/a/b", "a/../b"):
            with self.assertRaises(ValueError):
                hf_download.parse_repo_id(bad)

    def test_list_repo_files_filters_gguf_and_sizes(self) -> None:
        payload = json.dumps({
            "siblings": [
                {"rfilename": "README.md", "size": 10},
                {"rfilename": "model-Q4_K_M.gguf", "size": 4 * 1024 ** 3},
                {"rfilename": "model-Q8_0.gguf", "size": True},
            ]
        }).encode("utf-8")
        with patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(payload)):
            files = hf_download.list_repo_gguf_files("org/repo")
        self.assertEqual([f.name for f in files], ["model-Q4_K_M.gguf", "model-Q8_0.gguf"])
        self.assertIsNone(files[1].size_bytes)

    def test_download_writes_atomically_and_rejects_unsafe_names(self) -> None:
        body = b"GGUF-TEST-BYTES"
        with patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(body)):
            path = hf_download.download_hf_gguf_file("org/repo", "sub/model-Q4_K_M.gguf", self.tmp_dir)
        self.assertEqual(path.name, "sub__model-Q4_K_M.gguf")
        self.assertEqual(path.read_bytes(), body)
        self.assertFalse((self.tmp_dir / ".sub__model-Q4_K_M.gguf.part").exists())
        for bad in ("../evil.gguf", "/abs.gguf", "model.bin"):
            with self.assertRaises(ValueError):
                hf_download.download_hf_gguf_file("org/repo", bad, self.tmp_dir)

    def test_select_repo_files_handles_single_and_shards(self) -> None:
        single = [hf_download.HfFile("a.gguf", 1)]
        self.assertEqual(hf_download.select_repo_gguf_files(single), single)
        shards = [
            hf_download.HfFile("m-00001-of-00002.gguf", 1),
            hf_download.HfFile("m-00002-of-00002.gguf", 1),
        ]
        self.assertEqual(hf_download.select_repo_gguf_files(shards), shards)
        mixed = [hf_download.HfFile("a.gguf", 1), hf_download.HfFile("b.gguf", 1)]
        self.assertEqual(hf_download.select_repo_gguf_files(mixed), [])

    def test_cli_hf_search_and_download(self) -> None:
        stdout = io.StringIO()
        with (
            patch("gguf_run.cli.search_hf_gguf_models", return_value=["org/a", "org/b"]),
            contextlib.redirect_stdout(stdout),
        ):
            code = main(["--hf-search", "qwen"])
        self.assertEqual(code, 0)
        self.assertEqual(stdout.getvalue().splitlines(), ["org/a", "org/b"])

        cfg_path = self.tmp_dir / "config.json"
        stdout = io.StringIO()
        files = [hf_download.HfFile("m-Q4_K_M.gguf", 1234)]
        with (
            patch("gguf_run.cli.list_repo_gguf_files", return_value=files),
            patch(
                "gguf_run.cli.download_hf_gguf_file",
                side_effect=lambda repo, name, dest, **_kw: (Path(dest) / name),
            ),
            contextlib.redirect_stdout(stdout),
        ):
            code = main([
                "--config", str(cfg_path),
                "--download", "org/repo",
                "--dest", str(self.tmp_dir),
            ])
        self.assertEqual(code, 0)
        self.assertIn("Saved:", stdout.getvalue())

        stderr = io.StringIO()
        with (
            patch("gguf_run.cli.list_repo_gguf_files", side_effect=RuntimeError("offline")),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            code = main(["--config", str(cfg_path), "--download", "org/repo", "--dest", str(self.tmp_dir)])
        self.assertEqual(code, 1)
        self.assertIn("offline", stderr.getvalue())

    def test_cli_download_requires_destination(self) -> None:
        cfg_path = self.tmp_dir / "empty.json"
        cfg = AppConfig(models_dirs=())
        with patch("gguf_run.cli.load_config", return_value=cfg):
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = main(["--config", str(cfg_path), "--download", "org/repo"])
        self.assertEqual(code, 2)
        self.assertIn("No destination folder", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
