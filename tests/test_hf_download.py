"""Unit tests for Hugging Face GGUF search and download helpers."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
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


if __name__ == "__main__":
    unittest.main()
