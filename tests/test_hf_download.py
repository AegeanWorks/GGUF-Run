"""Unit tests for Hugging Face GGUF search and download helpers."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
import urllib.error
from unittest.mock import patch

from gguf_run import hf_download
from gguf_run.cli import _choose_hf_files, main
from gguf_run.config import AppConfig


class _FakeResponse:
    def __init__(self, payload: bytes = b"", *, status: int = 200, headers: dict[str, str] | None = None) -> None:
        self._payload = payload
        self.status = status
        self.headers = {"Content-Length": str(len(payload))} if headers is None else headers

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
            code = main(["--config", str(self.tmp_dir / "config.json"), "--hf-search", "qwen"])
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

    def test_parse_repo_id_variants_and_errors(self) -> None:
        self.assertEqual(hf_download.parse_repo_id("hf.co/org/repo"), "org/repo")
        self.assertEqual(hf_download.parse_repo_id("https://hf.co/org/repo"), "org/repo")
        self.assertEqual(hf_download.parse_repo_id("www.huggingface.co/org/repo/blob/main/x.gguf"), "org/repo")
        self.assertEqual(hf_download.parse_repo_id("  HTTPS://HuggingFace.co/org/repo  "), "org/repo")
        self.assertEqual(hf_download.parse_repo_id("https://huggingface.co/org/repo?tab=files"), "org/repo")
        for bad in ("", "   ", "hf.co/onlyone", "ftp://huggingface.co/a/b", "https://hf.co.evil.com/a/b"):
            with self.assertRaises(ValueError):
                hf_download.parse_repo_id(bad)

    def test_validate_filename_rejects_windows_unsafe_names(self) -> None:
        self.assertEqual(hf_download._validate_filename("sub/model-Q4_K_M.gguf"), "sub/model-Q4_K_M.gguf")
        self.assertEqual(hf_download._validate_filename("sub\\model.gguf"), "sub/model.gguf")
        for bad in (
            "C:model.gguf",
            "sub/../evil.gguf",
            "sub//model.gguf",
            "model?.gguf",
            "model*.gguf",
            "model<.gguf",
            "a:b.gguf",
            "model.gguf.",
            "sub/model .",
            "CON.gguf",
            "sub/nul.gguf",
            "COM1.gguf",
            "bad\x01name.gguf",
        ):
            with self.assertRaises(ValueError):
                hf_download._validate_filename(bad)

    def test_list_repo_reads_lfs_hash_and_size(self) -> None:
        sha = "a" * 64
        payload = json.dumps({
            "siblings": [
                {
                    "rfilename": "model-Q4_K_M.gguf",
                    "size": 100,
                    "lfs": {"sha256": sha.upper(), "size": 4 * 1024 ** 3},
                },
                {"rfilename": "model-Q8_0.gguf", "lfs": {"sha256": "nothex"}},
            ]
        }).encode("utf-8")
        with patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(payload)):
            files = hf_download.list_repo_gguf_files("org/repo")
        by_name = {f.name: f for f in files}
        self.assertEqual(by_name["model-Q4_K_M.gguf"].sha256, sha)
        self.assertEqual(by_name["model-Q4_K_M.gguf"].size_bytes, 100)
        self.assertIsNone(by_name["model-Q8_0.gguf"].sha256)
        self.assertIsNone(by_name["model-Q8_0.gguf"].size_bytes)

    def test_select_repo_files_rejects_incomplete_or_ambiguous_shards(self) -> None:
        lone = [hf_download.HfFile("m-00001-of-00002.gguf", 1)]
        self.assertEqual(hf_download.select_repo_gguf_files(lone), [])
        missing = [
            hf_download.HfFile("m-00001-of-00003.gguf", 1),
            hf_download.HfFile("m-00003-of-00003.gguf", 1),
        ]
        self.assertEqual(hf_download.select_repo_gguf_files(missing), [])
        duplicate = [
            hf_download.HfFile("m-00001-of-00002.gguf", 1),
            hf_download.HfFile("other/m-00001-of-00002.gguf", 1),
        ]
        self.assertEqual(hf_download.select_repo_gguf_files(duplicate), [])
        mixed_totals = [
            hf_download.HfFile("m-00001-of-00002.gguf", 1),
            hf_download.HfFile("m-00002-of-00003.gguf", 1),
        ]
        self.assertEqual(hf_download.select_repo_gguf_files(mixed_totals), [])
        full_unsorted = [
            hf_download.HfFile("m-00002-of-00002.gguf", 1),
            hf_download.HfFile("m-00001-of-00002.gguf", 1),
        ]
        self.assertEqual(
            [f.name for f in hf_download.select_repo_gguf_files(full_unsorted)],
            ["m-00001-of-00002.gguf", "m-00002-of-00002.gguf"],
        )

    def test_resume_uses_matching_content_range_and_hash(self) -> None:
        import hashlib

        prefix = b"GGUF-part1"
        full = prefix + b"-part2"
        sha = hashlib.sha256(full).hexdigest()
        part = self.tmp_dir / ".m.gguf.part"
        part.write_bytes(prefix)
        (self.tmp_dir / ".m.gguf.part.json").write_text(
            json.dumps({"repo": "org/repo", "file": "m.gguf", "size": len(full), "sha256": sha}),
            encoding="utf-8",
        )
        resp = _FakeResponse(
            b"-part2",
            status=206,
            headers={
                "Content-Length": str(len(b"-part2")),
                "Content-Range": f"bytes {len(prefix)}-{len(full) - 1}/{len(full)}",
            },
        )
        with patch("gguf_run.hf_download._http_open", return_value=resp) as mock_open:
            path = hf_download.download_hf_gguf_file(
                "org/repo",
                "m.gguf",
                self.tmp_dir,
                expected_size=len(full),
                expected_sha256=sha,
            )
        self.assertEqual(path.read_bytes(), full)
        self.assertEqual(mock_open.call_args.args[2]["Range"], f"bytes={len(prefix)}-")
        self.assertFalse(part.exists())
        self.assertFalse((self.tmp_dir / ".m.gguf.part.json").exists())

    def test_stale_part_from_other_file_or_size_is_discarded(self) -> None:
        full = b"GGUF-fresh-download"
        part = self.tmp_dir / ".m.gguf.part"
        part.write_bytes(b"GGUF-old-revision")
        (self.tmp_dir / ".m.gguf.part.json").write_text(
            json.dumps({"repo": "org/repo", "file": "m.gguf", "size": 999, "sha256": None}),
            encoding="utf-8",
        )
        resp = _FakeResponse(full, status=200)
        with patch("gguf_run.hf_download._http_open", return_value=resp) as mock_open:
            path = hf_download.download_hf_gguf_file(
                "org/repo", "m.gguf", self.tmp_dir, expected_size=len(full)
            )
        self.assertEqual(path.read_bytes(), full)
        self.assertNotIn("Range", mock_open.call_args.args[2])

        # A legacy .part without sidecar is untrusted and restarted from zero.
        part.write_bytes(b"GGUF-legacy-partial")
        resp = _FakeResponse(b"GGUF-new", status=200)
        with patch("gguf_run.hf_download._http_open", return_value=resp) as mock_open:
            path = hf_download.download_hf_gguf_file("org/repo", "m.gguf", self.tmp_dir)
        self.assertEqual(path.read_bytes(), b"GGUF-new")
        self.assertNotIn("Range", mock_open.call_args.args[2])

    def test_416_restarts_from_zero_once(self) -> None:
        prefix = b"GGUF-part"
        full = b"GGUF-whole-file"
        part = self.tmp_dir / ".m.gguf.part"
        part.write_bytes(prefix)
        (self.tmp_dir / ".m.gguf.part.json").write_text(
            json.dumps({"repo": "org/repo", "file": "m.gguf", "size": None, "sha256": None}),
            encoding="utf-8",
        )
        error_416 = urllib.error.HTTPError("https://huggingface.co/x", 416, "Range Not Satisfiable", {}, None)
        self.addCleanup(error_416.close)
        calls: list[dict[str, str]] = []

        @contextlib.contextmanager
        def fake_open(url, timeout, headers=None):
            calls.append(dict(headers or {}))
            if headers and "Range" in headers:
                raise error_416
            yield _FakeResponse(full, status=200)

        with patch("gguf_run.hf_download._http_open", side_effect=fake_open):
            path = hf_download.download_hf_gguf_file("org/repo", "m.gguf", self.tmp_dir)
        self.assertEqual(path.read_bytes(), full)
        self.assertEqual(len(calls), 2)
        self.assertIn("Range", calls[0])
        self.assertNotIn("Range", calls[1])

    def test_non_gguf_body_and_sha_mismatch_are_rejected(self) -> None:
        with patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(b"<html>error</html>", status=200)):
            with self.assertRaisesRegex(RuntimeError, "not a GGUF model"):
                hf_download.download_hf_gguf_file("org/repo", "m.gguf", self.tmp_dir)
        self.assertFalse((self.tmp_dir / "m.gguf").exists())
        self.assertFalse((self.tmp_dir / ".m.gguf.part").exists())

        with patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(b"GGUF-bytes", status=200)):
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                hf_download.download_hf_gguf_file(
                    "org/repo", "m.gguf", self.tmp_dir, expected_sha256="0" * 64
                )
        self.assertFalse((self.tmp_dir / "m.gguf").exists())

    def test_incomplete_download_keeps_part_for_resume(self) -> None:
        resp = _FakeResponse(b"GGUF-part", status=200, headers={"Content-Length": "100"})
        with patch("gguf_run.hf_download._http_open", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "Incomplete download"):
                hf_download.download_hf_gguf_file("org/repo", "m.gguf", self.tmp_dir)
        part = self.tmp_dir / ".m.gguf.part"
        self.assertEqual(part.read_bytes(), b"GGUF-part")

    def test_cancel_callback_keeps_part_and_raises_cancelled(self) -> None:
        resp = _FakeResponse(b"GGUF-cancel-me", status=200)
        with patch("gguf_run.hf_download._http_open", return_value=resp):
            with self.assertRaises(hf_download.DownloadCancelled):
                hf_download.download_hf_gguf_file(
                    "org/repo", "m.gguf", self.tmp_dir, cancel=lambda: True
                )
        self.assertFalse((self.tmp_dir / "m.gguf").exists())
        part = self.tmp_dir / ".m.gguf.part"
        self.assertTrue(part.is_file())
        # The .part kept enough identity metadata to resume next time.
        sidecar = json.loads((self.tmp_dir / ".m.gguf.part.json").read_text(encoding="utf-8"))
        self.assertEqual(sidecar["repo"], "org/repo")
        self.assertEqual(sidecar["file"], "m.gguf")

    def test_cli_download_interprets_http_errors_with_hints(self) -> None:
        cfg_path = self.tmp_dir / "cfg.json"
        files = [hf_download.HfFile("m.gguf", 16)]
        error = urllib.error.HTTPError("https://huggingface.co/x", 403, "Forbidden", {}, None)
        self.addCleanup(error.close)
        stderr = io.StringIO()
        with (
            patch("gguf_run.cli.list_repo_gguf_files", return_value=files),
            patch("gguf_run.cli.download_hf_gguf_file", side_effect=error),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(stderr),
        ):
            code = main(["--config", str(cfg_path), "--download", "org/repo", "--dest", str(self.tmp_dir)])
        self.assertEqual(code, 1)
        self.assertIn("403", stderr.getvalue())

    def test_cli_download_save_dir_persists_models_dir_and_dest(self) -> None:
        cfg_path = self.tmp_dir / "cfg.json"
        models_dir = self.tmp_dir / "models"
        dest_dir = self.tmp_dir / "downloads"
        models_dir.mkdir()
        files = [hf_download.HfFile("m-Q4_K_M.gguf", 16, "b" * 64)]
        with (
            patch("gguf_run.cli.list_repo_gguf_files", return_value=files),
            patch("gguf_run.cli.download_hf_gguf_file", return_value=dest_dir / "m-Q4_K_M.gguf") as mock_dl,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = main([
                "--config", str(cfg_path),
                "--models-dir", str(models_dir),
                "--save-dir",
                "--download", "org/repo",
                "--dest", str(dest_dir),
            ])
        self.assertEqual(code, 0)
        self.assertEqual(mock_dl.call_args.kwargs["expected_sha256"], "b" * 64)
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(saved["models_dirs"]),
            {str(models_dir.resolve()), str(dest_dir.resolve())},
        )

    def test_cli_download_flag_validation(self) -> None:
        cfg_path = self.tmp_dir / "cfg.json"
        cases = [
            (["--dest", str(self.tmp_dir)], "--dest requires --download"),
            (["--hf-file", "x.gguf"], "--hf-file requires --download"),
            (["--download", "org/repo", "--dest", "  "], "--dest ''"),
            (["--download", "   "], "--download requires a repo id"),
            (["--hf-search", "  "], "--hf-search requires a query"),
            (["--download", "org/repo", "--hf-search", "qwen"], "cannot be combined"),
        ]
        for argv, message in cases:
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                code = main(["--config", str(cfg_path), *argv])
            self.assertEqual(code, 2, argv)
            self.assertIn(message, stderr.getvalue(), argv)

    def test_choose_hf_files_rejects_ambiguous_basenames(self) -> None:
        files = [
            hf_download.HfFile("q4/model.gguf", 10),
            hf_download.HfFile("q8/model.gguf", 10),
            hf_download.HfFile("q4/unique.gguf", 10),
        ]
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertIsNone(_choose_hf_files(files, ["model.gguf"], interactive=False))
        self.assertIn("ambiguous", stderr.getvalue())
        chosen = _choose_hf_files(files, ["unique.gguf"], interactive=False)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen[0].name, "q4/unique.gguf")
        chosen = _choose_hf_files(files, ["q8/model.gguf"], interactive=False)
        assert chosen is not None
        self.assertEqual(chosen[0].name, "q8/model.gguf")

    def test_redirect_handler_allows_hf_cdn_and_blocks_others(self) -> None:
        import urllib.request

        handler = hf_download._HfHttpsRedirectHandler()
        req = urllib.request.Request("https://huggingface.co/org/repo/resolve/main/m.gguf")
        allowed = handler.redirect_request(
            req, None, 302, "Found", {}, "https://cdn-lfs.huggingface.co/repos/x"
        )
        self.assertIsNotNone(allowed)
        self.assertEqual(allowed.full_url, "https://cdn-lfs.huggingface.co/repos/x")
        for blocked in (
            "https://evil.example/file",
            "http://huggingface.co/file",
            "https://hf.co.evil.com/file",
            "https://huggingface.co.evil.com/file",
        ):
            with self.assertRaises(urllib.error.URLError):
                handler.redirect_request(req, None, 302, "Found", {}, blocked)

    def test_search_hf_gguf_models_parsing_and_cap(self) -> None:
        payload = json.dumps([
            {"id": "org/a"},
            {"id": "org/b"},
            {"not_id": 1},
            "garbage",
        ]).encode("utf-8")
        with patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(payload)) as mock_open:
            repos = hf_download.search_hf_gguf_models("qwen gguf", limit=2)
        self.assertEqual(repos, ["org/a", "org/b"])
        url = mock_open.call_args.args[0]
        self.assertIn("search=qwen+gguf", url)
        self.assertIn("filter=gguf", url)
        self.assertIn("limit=2", url)

        with patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(b"{\"id\": \"x\"}")) as mock_open:
            self.assertEqual(hf_download.search_hf_gguf_models("qwen"), [])

        with (
            patch("gguf_run.hf_download.MAX_METADATA_BYTES", 8),
            patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(b"x" * 20)),
        ):
            with self.assertRaisesRegex(RuntimeError, "too large"):
                hf_download.search_hf_gguf_models("qwen")

    def test_complete_part_finalizes_without_network(self) -> None:
        import hashlib

        full = b"GGUF-complete-file"
        sha = hashlib.sha256(full).hexdigest()
        part = self.tmp_dir / ".m.gguf.part"
        part.write_bytes(full)
        (self.tmp_dir / ".m.gguf.part.json").write_text(
            json.dumps({"repo": "org/repo", "file": "m.gguf", "size": len(full), "sha256": sha}),
            encoding="utf-8",
        )
        with patch("gguf_run.hf_download._http_open") as mock_open:
            path = hf_download.download_hf_gguf_file(
                "org/repo", "m.gguf", self.tmp_dir, expected_size=len(full), expected_sha256=sha
            )
        mock_open.assert_not_called()
        self.assertEqual(path.read_bytes(), full)
        self.assertFalse(part.exists())
        self.assertFalse((self.tmp_dir / ".m.gguf.part.json").exists())

    def test_resume_range_mismatch_restarts_once_then_fails(self) -> None:
        prefix = b"GGUF-part1"
        full = b"GGUF-part1-rest"
        part = self.tmp_dir / ".m.gguf.part"
        part.write_bytes(prefix)
        (self.tmp_dir / ".m.gguf.part.json").write_text(
            json.dumps({"repo": "org/repo", "file": "m.gguf", "size": None, "sha256": None}),
            encoding="utf-8",
        )
        responses = [
            _FakeResponse(b"bad", status=206, headers={"Content-Range": "bytes 0-2/12"}),
            _FakeResponse(full, status=200),
        ]

        @contextlib.contextmanager
        def fake_open(url, timeout, headers=None):
            yield responses.pop(0)

        with patch("gguf_run.hf_download._http_open", side_effect=fake_open) as mock_open:
            path = hf_download.download_hf_gguf_file("org/repo", "m.gguf", self.tmp_dir)
        self.assertEqual(path.read_bytes(), full)
        self.assertEqual(mock_open.call_count, 2)

        part.write_bytes(prefix)
        (self.tmp_dir / ".m.gguf.part.json").write_text(
            json.dumps({"repo": "org/repo", "file": "m.gguf", "size": None, "sha256": None}),
            encoding="utf-8",
        )

        @contextlib.contextmanager
        def always_bad(url, timeout, headers=None):
            # Mismatch the requested offset both with and without a Range header.
            cr = "bytes 0-2/12" if headers and "Range" in headers else "bytes 5-7/12"
            yield _FakeResponse(b"bad", status=206, headers={"Content-Range": cr})

        with patch("gguf_run.hf_download._http_open", side_effect=always_bad):
            with self.assertRaisesRegex(RuntimeError, "Download restart failed"):
                hf_download.download_hf_gguf_file("org/repo", "m.gguf", self.tmp_dir)

    def test_download_http_error_matrix_and_progress(self) -> None:
        cases = [
            (urllib.error.HTTPError("https://huggingface.co/x", 403, "Forbidden", {}, None), "Access denied"),
            (urllib.error.HTTPError("https://huggingface.co/x", 404, "Not Found", {}, None), "404"),
            (urllib.error.HTTPError("https://huggingface.co/x", 500, "Server Error", {}, None), "HTTP 500"),
            (urllib.error.URLError("dns failure"), "Download request failed"),
        ]
        for index, (error, snippet) in enumerate(cases):
            if isinstance(error, urllib.error.HTTPError):
                self.addCleanup(error.close)
            dest = self.tmp_dir / f"case{index}"
            with patch("gguf_run.hf_download._http_open", side_effect=error):
                with self.assertRaisesRegex(RuntimeError, snippet):
                    hf_download.download_hf_gguf_file("org/repo", "m.gguf", dest)

        progress: list[tuple[int, int | None]] = []
        payload = b"GGUF-progress-payload"
        with patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(payload, status=200)):
            path = hf_download.download_hf_gguf_file(
                "org/repo", "m.gguf", self.tmp_dir, progress=lambda dl, total: progress.append((dl, total))
            )
        self.assertEqual(path.read_bytes(), payload)
        self.assertEqual(progress[-1], (len(payload), len(payload)))
        self.assertEqual([p[0] for p in progress], sorted(p[0] for p in progress))

        progress.clear()
        with patch(
            "gguf_run.hf_download._http_open",
            return_value=_FakeResponse(payload, status=200, headers={}),
        ):
            hf_download.download_hf_gguf_file(
                "org/repo", "m.gguf", self.tmp_dir / "nohdr",
                progress=lambda dl, total: progress.append((dl, total)),
            )
        self.assertEqual(progress[-1], (len(payload), None))

    def test_zero_byte_and_unexpected_status_are_rejected(self) -> None:
        dest = self.tmp_dir / "zero"
        with patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(b"", status=200)):
            with self.assertRaisesRegex(RuntimeError, "0 bytes"):
                hf_download.download_hf_gguf_file("org/repo", "m.gguf", dest)
        self.assertFalse((dest / ".m.gguf.part").exists())

        with patch("gguf_run.hf_download._http_open", return_value=_FakeResponse(b"x", status=204)):
            with self.assertRaisesRegex(RuntimeError, "HTTP 204"):
                hf_download.download_hf_gguf_file("org/repo", "m.gguf", self.tmp_dir / "s204")

    def test_parse_content_range_edges(self) -> None:
        self.assertEqual(hf_download._parse_content_range("bytes 0-9/10"), (0, 9, 10))
        self.assertEqual(hf_download._parse_content_range("bytes 5-9/*"), (5, 9, None))
        self.assertIsNone(hf_download._parse_content_range(None))
        self.assertIsNone(hf_download._parse_content_range(""))
        self.assertIsNone(hf_download._parse_content_range("bytes 9-5/10"))
        self.assertIsNone(hf_download._parse_content_range("bytes 0-10/10"))
        self.assertIsNone(hf_download._parse_content_range("whatever"))
        self.assertIsNone(hf_download._parse_content_range("bytes 0-9"))

    def test_hf_co_redirect_allowed_and_superscript_device_rejected(self) -> None:
        import urllib.request

        handler = hf_download._HfHttpsRedirectHandler()
        req = urllib.request.Request("https://huggingface.co/org/repo/resolve/main/m.gguf")
        allowed = handler.redirect_request(req, None, 302, "Found", {}, "https://hf.co/org/repo")
        self.assertIsNotNone(allowed)
        with self.assertRaises(ValueError):
            hf_download._validate_filename("COM\u00b9.gguf")
        with self.assertRaises(ValueError):
            hf_download._validate_filename("LPT\u00b2.gguf")

    def test_part_symlink_hardlink_and_lock_are_rejected(self) -> None:
        dest = self.tmp_dir / "safety"
        dest.mkdir()
        final = dest / "m.gguf"
        part = dest / ".m.gguf.part"
        lock = dest / ".m.gguf.lock"
        lock.write_text("busy", encoding="utf-8")
        with patch("gguf_run.hf_download._http_open") as mock_open:
            with self.assertRaisesRegex(RuntimeError, "Another download appears to be writing"):
                hf_download.download_hf_gguf_file("org/repo", "m.gguf", dest)
        mock_open.assert_not_called()
        self.assertTrue(lock.exists())
        lock.unlink()

        # A hard-linked .part is refused before any network or write.
        victim = dest / "victim.bin"
        victim.write_bytes(b"do-not-touch")
        try:
            os.link(victim, part)
        except (OSError, AttributeError, NotImplementedError):
            self.skipTest("hard links are not supported on this filesystem")
        try:
            with patch("gguf_run.hf_download._http_open") as mock_open:
                with self.assertRaisesRegex(RuntimeError, "hard links"):
                    hf_download.download_hf_gguf_file("org/repo", "m.gguf", dest)
            mock_open.assert_not_called()
            self.assertEqual(victim.read_bytes(), b"do-not-touch")
        finally:
            part.unlink(missing_ok=True)

        # A symlinked .part is refused as well (skip if symlinks need privileges).
        target = dest / "elsewhere.bin"
        target.write_bytes(b"elsewhere")
        try:
            os.symlink(target, part)
        except (OSError, NotImplementedError):
            pass
        else:
            try:
                with self.assertRaisesRegex(RuntimeError, "symlink"):
                    hf_download.download_hf_gguf_file("org/repo", "m.gguf", dest)
                self.assertEqual(target.read_bytes(), b"elsewhere")
            finally:
                part.unlink(missing_ok=True)
        self.assertFalse(lock.exists())
        self.assertFalse(final.exists())

    def test_resume_prefix_is_hashed_only_after_206(self) -> None:
        import hashlib

        prefix = b"GGUF-part1"
        full = prefix + b"-part2"
        sha = hashlib.sha256(full).hexdigest()
        part = self.tmp_dir / ".m.gguf.part"
        part.write_bytes(prefix)
        (self.tmp_dir / ".m.gguf.part.json").write_text(
            json.dumps({"repo": "org/repo", "file": "m.gguf", "size": len(full), "sha256": sha}),
            encoding="utf-8",
        )
        prefix_reads_at_request: list[int] = []
        real_open = Path.open

        def spy_open(path_self, mode="r", *args, **kwargs):
            if path_self == part and "r" in mode:
                prefix_reads_at_request.append(1)
            return real_open(path_self, mode, *args, **kwargs)

        @contextlib.contextmanager
        def fake_open(url, timeout, headers=None):
            prefix_reads_at_request.append(0)
            yield _FakeResponse(full, status=200)

        with (
            patch.object(Path, "open", spy_open),
            patch("gguf_run.hf_download._http_open", side_effect=fake_open),
        ):
            path = hf_download.download_hf_gguf_file(
                "org/repo",
                "m.gguf",
                self.tmp_dir,
                expected_size=len(full),
                expected_sha256=sha,
            )
        self.assertEqual(path.read_bytes(), full)
        # The first marker is from fake_open: no prefix read happened before
        # the request; a 200 response then discards/restarts from byte zero.
        self.assertEqual(prefix_reads_at_request[0], 0)

    def test_download_lock_pid_heartbeat_and_stale_handling(self) -> None:
        dest = self.tmp_dir / "locks"
        dest.mkdir()
        final = dest / "m.gguf"
        lock = dest / ".m.gguf.lock"
        with hf_download._download_lock(final) as heartbeat:
            payload = json.loads(lock.read_text(encoding="utf-8"))
            self.assertEqual(payload["pid"], os.getpid())
            old = time.time() - 120
            os.utime(lock, (old, old))
            heartbeat()
            self.assertGreater(lock.stat().st_mtime, old + 60)
        self.assertFalse(lock.exists())

        # A lock whose owner PID is dead is reclaimed immediately.
        lock.write_text(json.dumps({"pid": 999999999}), encoding="utf-8")
        with patch("gguf_run.hf_download._pid_is_running", return_value=False):
            with hf_download._download_lock(final):
                self.assertEqual(
                    json.loads(lock.read_text(encoding="utf-8"))["pid"], os.getpid()
                )
        self.assertFalse(lock.exists())

        # A fresh lock held by a live owner still blocks a second download.
        lock.write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
        with patch("gguf_run.hf_download._pid_is_running", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "Another download appears to be writing"):
                with hf_download._download_lock(final):
                    pass
        self.assertTrue(lock.exists())

        # An aged lock is reclaimed even if its PID is alive and later reused.
        old = time.time() - 48 * 3600
        os.utime(lock, (old, old))
        with patch("gguf_run.hf_download._pid_is_running", return_value=True):
            with hf_download._download_lock(final):
                self.assertEqual(
                    json.loads(lock.read_text(encoding="utf-8"))["pid"], os.getpid()
                )
        self.assertFalse(lock.exists())

    def test_sidecar_oversized_is_treated_as_missing(self) -> None:
        from gguf_run.hf_download import MAX_SIDECAR_BYTES

        big = self.tmp_dir / ".m.gguf.part.json"
        with big.open("wb") as handle:
            handle.truncate(MAX_SIDECAR_BYTES + 1)
        self.assertIsNone(hf_download._read_sidecar(big))

    def test_cli_download_cancelled_and_nontty_progress(self) -> None:
        cfg_path = self.tmp_dir / "cfg.json"
        dest = self.tmp_dir / "dl"
        files = [hf_download.HfFile("m.gguf", 100)]
        stderr = io.StringIO()
        stdout = io.StringIO()

        def fake_download(repo, name, dest_dir, **kwargs):
            kwargs["progress"](50, 100)
            raise hf_download.DownloadCancelled("cancelled mid-transfer")

        with (
            patch("gguf_run.cli.list_repo_gguf_files", return_value=files),
            patch("gguf_run.cli.download_hf_gguf_file", side_effect=fake_download),
            patch("gguf_run.cli.sys.stdout.isatty", return_value=False),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            code = main(["--config", str(cfg_path), "--download", "org/repo", "--dest", str(dest)])
        self.assertEqual(code, 130)
        self.assertIn("Download cancelled: m.gguf", stderr.getvalue())
        self.assertIn("rerun to resume", stderr.getvalue())
        self.assertIn("50%", stdout.getvalue())

        stdout = io.StringIO()
        work_calls: list[tuple] = []

        def fake_progress_download(repo, name, dest_dir, **kwargs):
            kwargs["progress"](10, 100)
            kwargs["progress"](55, 100)
            kwargs["progress"](100, 100)
            work_calls.append((repo, name))
            out = Path(dest_dir) / "m.gguf"
            Path(dest_dir).mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"GGUF")
            return out

        with (
            patch("gguf_run.cli.list_repo_gguf_files", return_value=files),
            patch("gguf_run.cli.download_hf_gguf_file", side_effect=fake_progress_download),
            patch("gguf_run.cli.sys.stdout.isatty", return_value=False),
            contextlib.redirect_stdout(stdout),
        ):
            code2 = main([
                "--config", str(cfg_path), "--models-dir", str(self.tmp_dir),
                "--download", "org/repo", "--dest", str(dest), "--save-dir",
            ])
        self.assertEqual(code2, 0)
        out = stdout.getvalue()
        self.assertIn("10%", out)
        self.assertIn("100%", out)

    def test_cli_download_save_dir_persists_implicit_config_dest(self) -> None:
        cfg_path = self.tmp_dir / "cfg.json"
        models_dir = self.tmp_dir / "configured_models"
        models_dir.mkdir()
        cfg_path.write_text(json.dumps({"models_dirs": [str(models_dir)]}), encoding="utf-8")
        files = [hf_download.HfFile("m.gguf", 16)]
        with (
            patch("gguf_run.cli.list_repo_gguf_files", return_value=files),
            patch("gguf_run.cli.download_hf_gguf_file", return_value=models_dir / "m.gguf"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            code = main(["--config", str(cfg_path), "--download", "org/repo", "--save-dir"])
        self.assertEqual(code, 0)
        saved = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertIn(str(models_dir.resolve()), saved["models_dirs"])


if __name__ == "__main__":
    unittest.main()
