"""Unit tests for the pure-Python GGUF v2/v3 header reader."""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile
import unittest

from gguf_run.gguf_meta import read_gguf_metadata


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_synthetic_gguf(kv_items: list[tuple[str, int, bytes]], pad_bytes: int = 0) -> bytes:
    """Build a valid minimal GGUF v3 binary payload for testing."""
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))  # version 3
    buf.extend(struct.pack("<Q", 0))  # tensor count
    buf.extend(struct.pack("<Q", len(kv_items)))  # kv count
    for key, value_type, encoded_val in kv_items:
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", value_type))
        buf.extend(encoded_val)
    if pad_bytes > 0:
        buf.extend(b"\x00" * pad_bytes)
    return bytes(buf)


class TestGgufMeta(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)

    def test_parses_v3_header_and_skips_arrays(self) -> None:
        # Include an array of strings (like tokenizer.ggml.tokens) before model keys
        tokens_array = struct.pack("<IQ", 8, 2) + _pack_gguf_str("hello") + _pack_gguf_str("world")
        payload = build_synthetic_gguf([
            ("tokenizer.ggml.tokens", 9, tokens_array),
            ("general.architecture", 8, _pack_gguf_str("qwen2")),
            ("general.name", 8, _pack_gguf_str("Qwen2.5 7B Instruct")),
            ("general.file_type", 4, struct.pack("<I", 15)),  # Q4_K_M
            ("qwen2.block_count", 4, struct.pack("<I", 28)),
            ("qwen2.context_length", 4, struct.pack("<I", 32768)),
            ("qwen2.embedding_length", 4, struct.pack("<I", 3584)),
            ("qwen2.attention.head_count", 4, struct.pack("<I", 28)),
            ("qwen2.attention.head_count_kv", 4, struct.pack("<I", 4)),
            ("qwen2.attention.key_length", 4, struct.pack("<I", 128)),
            ("qwen2.attention.value_length", 4, struct.pack("<I", 128)),
        ])
        gguf_path = self.tmp_dir / "qwen2.5-7b-q4_k_m.gguf"
        gguf_path.write_bytes(payload)

        meta = read_gguf_metadata(gguf_path)
        self.assertTrue(meta.header_parsed)
        self.assertEqual(meta.display_name, "Qwen2.5 7B Instruct")
        self.assertEqual(meta.architecture, "qwen2")
        self.assertEqual(meta.quantization, "Q4_K_M")
        self.assertEqual(meta.block_count, 28)
        self.assertEqual(meta.context_length, 32768)
        self.assertEqual(meta.head_count_kv, 4)
        self.assertEqual(meta.effective_head_dim_k, 128)
        self.assertEqual(meta.effective_head_dim_v, 128)

    def test_large_tokenizer_array_before_model_keys_keeps_metadata(self) -> None:
        tokens = b"".join(_pack_gguf_str("t") for _ in range(5000))
        tokens_array = struct.pack("<IQ", 8, 5000) + tokens
        payload = build_synthetic_gguf([
            ("tokenizer.ggml.tokens", 9, tokens_array),
            ("general.architecture", 8, _pack_gguf_str("qwen2")),
            ("general.name", 8, _pack_gguf_str("Real Model")),
            ("qwen2.block_count", 4, struct.pack("<I", 28)),
        ])
        gguf_path = self.tmp_dir / "big-tokenizer.gguf"
        gguf_path.write_bytes(payload)
        meta = read_gguf_metadata(gguf_path)
        self.assertTrue(meta.header_parsed)
        self.assertEqual(meta.architecture, "qwen2")
        self.assertEqual(meta.display_name, "Real Model")
        self.assertEqual(meta.block_count, 28)

    def test_truncated_kv_salvages_parsed_metadata(self) -> None:
        good = build_synthetic_gguf([
            ("general.architecture", 8, _pack_gguf_str("llama")),
            ("general.name", 8, _pack_gguf_str("Partial Model")),
            ("llama.block_count", 4, struct.pack("<I", 32)),
        ])
        truncated = good[:-2]
        gguf_path = self.tmp_dir / "truncated.gguf"
        gguf_path.write_bytes(truncated)
        meta = read_gguf_metadata(gguf_path)
        self.assertEqual(meta.architecture, "llama")
        self.assertEqual(meta.display_name, "Partial Model")

    def test_falls_back_cleanly_on_non_gguf_file(self) -> None:
        bad = self.tmp_dir / "my-model-IQ4_NL.gguf"
        bad.write_bytes(b"NOT_GGUF_DATA_AT_ALL_1234567890")
        meta = read_gguf_metadata(bad)
        self.assertFalse(meta.header_parsed)
        self.assertEqual(meta.display_name, "my-model-IQ4_NL")
        self.assertEqual(meta.quantization, "IQ4_NL")

    def test_oversized_kept_string_stays_stream_aligned(self) -> None:
        from gguf_run.gguf_meta import MAX_STRING_BYTES

        oversized = struct.pack("<Q", MAX_STRING_BYTES + 5) + (b"x" * (MAX_STRING_BYTES + 5))
        payload = build_synthetic_gguf([
            ("general.description", 8, oversized),
            ("general.name", 8, _pack_gguf_str("After Big")),
            ("llama.block_count", 4, struct.pack("<I", 7)),
        ])
        model_file = self.tmp_dir / "bigdesc.gguf"
        model_file.write_bytes(payload)
        meta = read_gguf_metadata(model_file)
        self.assertEqual(meta.display_name, "After Big")
        self.assertEqual(meta.block_count, 7)
        self.assertTrue(meta.header_parsed)

    def test_v2_header_parses_and_v1_falls_back(self) -> None:
        body = (
            b"GGUF"
            + struct.pack("<I", 2)
            + struct.pack("<Q", 0)
            + struct.pack("<Q", 3)
            + _pack_gguf_str("general.architecture") + struct.pack("<I", 8) + _pack_gguf_str("llama")
            + _pack_gguf_str("general.name") + struct.pack("<I", 8) + _pack_gguf_str("V2 Model")
            + _pack_gguf_str("llama.block_count") + struct.pack("<I", 4) + struct.pack("<I", 24)
        )
        v2 = self.tmp_dir / "v2.gguf"
        v2.write_bytes(body)
        meta = read_gguf_metadata(v2)
        self.assertTrue(meta.header_parsed)
        self.assertEqual(meta.architecture, "llama")
        self.assertEqual(meta.display_name, "V2 Model")
        self.assertEqual(meta.block_count, 24)

        v1 = self.tmp_dir / "v1.gguf"
        v1.write_bytes(b"GGUF" + struct.pack("<I", 1) + body[8:])
        meta_v1 = read_gguf_metadata(v1)
        self.assertFalse(meta_v1.header_parsed)
        self.assertEqual(meta_v1.display_name, "v1")

    def test_repo_url_extraction_and_mis_typed_integers(self) -> None:
        payload = build_synthetic_gguf([
            ("general.architecture", 8, _pack_gguf_str("llama")),
            ("general.name", 8, _pack_gguf_str("Repo Model")),
            ("general.repo_url", 8, _pack_gguf_str("https://huggingface.co/org/repo-model")),
            ("llama.block_count", 8, _pack_gguf_str("not-an-int")),
            ("llama.context_length", 4, struct.pack("<I", 8192)),
            ("qwen2.block_count", 4, struct.pack("<I", 99)),
        ])
        path = self.tmp_dir / "repo.gguf"
        path.write_bytes(payload)
        meta = read_gguf_metadata(path)
        self.assertEqual(meta.hf_repo, "org/repo-model")
        self.assertIsNone(meta.block_count)
        self.assertEqual(meta.context_length, 8192)

    def test_classify_architecture_and_pipeline_matrix(self) -> None:
        from gguf_run.gguf_meta import classify_model_type

        self.assertEqual(classify_model_type("x", architecture="llava"), "vision")
        self.assertEqual(classify_model_type("x", architecture="qwen2_vl"), "vision")
        self.assertEqual(classify_model_type("x", architecture="bert"), "embed")
        self.assertEqual(classify_model_type("x", architecture="nomic-bert"), "embed")
        self.assertEqual(classify_model_type("x", architecture="whisper"), "audio")
        self.assertEqual(classify_model_type("x", architecture="flux"), "image")
        self.assertEqual(classify_model_type("x", pipeline_tag="text-to-image"), "image")
        self.assertEqual(classify_model_type("x", pipeline_tag="feature-extraction"), "embed")
        self.assertEqual(classify_model_type("x", pipeline_tag="automatic-speech-recognition"), "audio")
        self.assertEqual(classify_model_type("x", pipeline_tag="visual-question-answering"), "vision")

    def test_parser_limit_helpers(self) -> None:
        import io

        from gguf_run import gguf_meta

        stream = io.BytesIO(b"abcdef")
        with self.assertRaises(ValueError):
            gguf_meta._bounded_seek(stream, -1)
        with self.assertRaises(EOFError):
            gguf_meta._bounded_seek(stream, 100)

        # Unsupported value/element type.
        with self.assertRaises(ValueError):
            gguf_meta._skip_value(io.BytesIO(b""), 99)
        with self.assertRaises(ValueError):
            gguf_meta._skip_value(io.BytesIO(struct.pack("<IQ", 99, 0)), gguf_meta._TYPE_ARRAY)

        # String array count above cap is rejected before touching payload.
        huge_str_array = struct.pack("<IQ", gguf_meta._TYPE_STRING, gguf_meta.MAX_ARRAY_SKIP_STRING_COUNT + 1)
        with self.assertRaises(ValueError):
            gguf_meta._skip_value(io.BytesIO(huge_str_array), gguf_meta._TYPE_ARRAY)

        # Scalar array count above the 8x cap is rejected.
        huge_scalar = struct.pack("<IQ", gguf_meta._TYPE_UINT8, gguf_meta.MAX_ARRAY_SKIP_STRING_COUNT * 8 + 1)
        with self.assertRaises(ValueError):
            gguf_meta._skip_value(io.BytesIO(huge_scalar), gguf_meta._TYPE_ARRAY)

        # Nested array count cap.
        nested = struct.pack("<IQ", gguf_meta._TYPE_ARRAY, 1025)
        with self.assertRaises(ValueError):
            gguf_meta._skip_value(io.BytesIO(nested), gguf_meta._TYPE_ARRAY)

        # Depth cap.
        deep = io.BytesIO(b"")
        with self.assertRaises(ValueError):
            gguf_meta._skip_value(deep, gguf_meta._TYPE_UINT8, _depth=9)

        # Skipping a non-kept string advances past its bytes.
        data = struct.pack("<Q", 3) + b"abc" + b"TAIL"
        s = io.BytesIO(data)
        gguf_meta._read_string(s, keep=False)
        self.assertEqual(s.read(), b"TAIL")

        # _read_value on an array returns None and leaves the stream aligned.
        arr = struct.pack("<IQ", gguf_meta._TYPE_UINT32, 2) + struct.pack("<II", 1, 2) + b"END"
        v = io.BytesIO(arr)
        self.assertIsNone(gguf_meta._read_value(v, gguf_meta._TYPE_ARRAY))
        self.assertEqual(v.read(), b"END")

    def test_header_budgets_stop_crafted_files_quickly(self) -> None:
        import time

        from gguf_run import gguf_meta

        budget = gguf_meta._HeaderBudget()
        with self.assertRaisesRegex(ValueError, "skip budget"):
            budget.skip(gguf_meta.MAX_TOTAL_SKIP_BYTES + 1)
        with self.assertRaisesRegex(ValueError, "metadata budget"):
            gguf_meta._HeaderBudget().keep(gguf_meta.MAX_TOTAL_KEPT_BYTES + 1)
        elem_budget = gguf_meta._HeaderBudget()
        for _ in range(gguf_meta.MAX_TOTAL_SKIP_ELEMENTS):
            elem_budget.element()
        with self.assertRaisesRegex(ValueError, "array budget"):
            elem_budget.element()

        # Tiny crafted file declaring a 100 MB string inside a skipped array:
        # the aggregate budget trips before any seek/read.
        huge_len = gguf_meta.MAX_TOTAL_SKIP_BYTES + 10
        array_payload = struct.pack("<IQ", 8, 1) + struct.pack("<Q", huge_len)
        payload = build_synthetic_gguf([
            ("tokenizer.ggml.tokens", 9, array_payload),
            ("general.name", 8, _pack_gguf_str("Should Not Reach")),
        ])
        path = self.tmp_dir / "crafted.gguf"
        path.write_bytes(payload)
        started = time.monotonic()
        meta = read_gguf_metadata(path)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.0)
        # The scan stopped at the budget: the later metadata key was not reached.
        self.assertEqual(meta.display_name, "crafted")
        self.assertIsNone(meta.block_count)

        # Many wanted metadata strings exceeding the kept-byte aggregate budget.
        entries: list[tuple[str, int, bytes]] = []
        big_string = struct.pack("<Q", gguf_meta.MAX_STRING_BYTES) + (b"z" * gguf_meta.MAX_STRING_BYTES)
        for index in range(5):
            entries.append((f"m{index}.block_count", 8, big_string))
        kept_path = self.tmp_dir / "kept_budget.gguf"
        kept_path.write_bytes(build_synthetic_gguf(entries))
        meta_kept = read_gguf_metadata(kept_path)
        # Parsed part of the header but retained at most the budgeted bytes.
        self.assertTrue(meta_kept.header_parsed)
        self.assertLess(len(kept_path.read_bytes()), 7 * 1024 * 1024)

    def test_display_name_and_fallback_are_sanitized(self) -> None:
        payload = build_synthetic_gguf([
            ("general.name", 8, _pack_gguf_str("Evil\x1b]52;c;ZXZpbA==\x07Model")),
        ])
        path = self.tmp_dir / "evil.gguf"
        path.write_bytes(payload)
        meta = read_gguf_metadata(path)
        self.assertEqual(meta.display_name, "Evil?]52;c;ZXZpbA==?Model")
        self.assertNotIn("\x1b", meta.display_name)
        self.assertNotIn("\x07", meta.display_name)

        bad_name = self.tmp_dir / "bad\x1b]52;x.gguf"
        meta_bad = read_gguf_metadata(bad_name)
        self.assertNotIn("\x1b", meta_bad.display_name)

    def test_extract_hf_repo_id_rejects_dot_segments(self) -> None:
        from gguf_run.gguf_meta import extract_hf_repo_id

        self.assertIsNone(extract_hf_repo_id("https://huggingface.co/../api"))
        self.assertIsNone(extract_hf_repo_id("https://huggingface.co/./repo"))
        self.assertIsNone(extract_hf_repo_id("https://huggingface.co/owner/.."))
        self.assertIsNone(extract_hf_repo_id("https://huggingface.co/owner/"))
        self.assertEqual(extract_hf_repo_id("https://huggingface.co/owner/repo.git"), "owner/repo.git")

    def test_header_larger_than_first_buffer_step_grows_buffer(self) -> None:
        from gguf_run import gguf_meta

        tokens = [f"tok{i:05d}-xxxxxxxxxxxx".encode() for i in range(60000)]
        # Build a synthetic large string array (~1.8 MB) before wanted keys.
        entries: list[bytes] = []
        entries.append(_pack_gguf_str("general.architecture"))
        entries.append(struct.pack("<I", 8) + _pack_gguf_str("llama"))
        entries.append(_pack_gguf_str("tokenizer.ggml.tokens"))
        token_blob = b"".join(
            struct.pack("<Q", len(tok)) + tok for tok in tokens
        )
        entries.append(struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(tokens)) + token_blob)
        entries.append(_pack_gguf_str("general.name"))
        entries.append(struct.pack("<I", 8) + _pack_gguf_str("After Huge Array"))
        entries.append(_pack_gguf_str("llama.block_count"))
        entries.append(struct.pack("<I", 4) + struct.pack("<I", 28))
        payload = (
            b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", len(entries) // 2)
            + b"".join(entries)
        )
        self.assertGreater(len(payload), gguf_meta._HEADER_BUFFER_STEPS[0])
        path = self.tmp_dir / "big_header.gguf"
        path.write_bytes(payload)
        meta = read_gguf_metadata(path)
        self.assertTrue(meta.header_parsed)
        self.assertEqual(meta.architecture, "llama")
        self.assertEqual(meta.display_name, "After Huge Array")
        self.assertEqual(meta.block_count, 28)

        # A truncated large header stops at the buffer it has and does not crash.
        short_path = self.tmp_dir / "big_header_trunc.gguf"
        short_path.write_bytes(payload[: len(payload) - 12])
        meta_short = read_gguf_metadata(short_path)
        self.assertEqual(meta_short.architecture, "llama")

    def test_truncated_or_malformed_preamble_is_not_header_parsed(self) -> None:
        for size in (0, 4, 16, 20, 23):
            path = self.tmp_dir / f"trunc_{size}.gguf"
            path.write_bytes((b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 0))[:size])
            self.assertFalse(read_gguf_metadata(path).header_parsed, f"size={size}")

        bad_magic = self.tmp_dir / "bad_magic.gguf"
        bad_magic.write_bytes(b"NOPE" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 0))
        self.assertFalse(read_gguf_metadata(bad_magic).header_parsed)

        bad_version = self.tmp_dir / "bad_version.gguf"
        bad_version.write_bytes(b"GGUF" + struct.pack("<I", 9) + struct.pack("<Q", 0) + struct.pack("<Q", 0))
        self.assertFalse(read_gguf_metadata(bad_version).header_parsed)

        empty_header = self.tmp_dir / "empty_header.gguf"
        empty_header.write_bytes(b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 0))
        self.assertTrue(read_gguf_metadata(empty_header).header_parsed)

    def test_header_parser_resumes_across_feeds_without_double_budget(self) -> None:
        from gguf_run import gguf_meta

        tokens_array = struct.pack("<IQ", 8, 3) + _pack_gguf_str("aa") + _pack_gguf_str("bbb") + _pack_gguf_str("cccc")
        payload = build_synthetic_gguf([
            ("general.architecture", 8, _pack_gguf_str("llama")),
            ("tokenizer.ggml.tokens", 9, tokens_array),
            ("general.name", 8, _pack_gguf_str("Resumed Model")),
            ("llama.block_count", 4, struct.pack("<I", 28)),
        ])
        cut = payload.index(b"general.name") + 5  # mid-entry, inside the next key
        parser = gguf_meta._HeaderParser()
        parser.feed(payload[:cut])
        self.assertFalse(parser.completed)
        self.assertFalse(parser.malformed)
        self.assertEqual(parser.kv.get("general.architecture"), "llama")
        self.assertNotIn("general.name", parser.kv)

        parser.feed(payload)
        self.assertTrue(parser.completed)
        self.assertEqual(parser.kv.get("general.architecture"), "llama")
        self.assertEqual(parser.kv.get("general.name"), "Resumed Model")
        self.assertEqual(parser.kv.get("llama.block_count"), 28)
        # The token array's elements were counted once, not per growth step.
        self.assertEqual(parser.budget.elements, 3)

    def test_header_parser_stops_on_malformed_value(self) -> None:
        from gguf_run import gguf_meta

        payload = build_synthetic_gguf([
            ("general.architecture", 8, _pack_gguf_str("llama")),
            ("bad.value", 99, b""),
            ("general.name", 8, _pack_gguf_str("After Bad")),
        ])
        parser = gguf_meta._HeaderParser()
        parser.feed(payload)
        self.assertTrue(parser.malformed)
        self.assertFalse(parser.completed)
        self.assertTrue(parser.header_ok)
        self.assertEqual(parser.kv.get("general.architecture"), "llama")
        self.assertNotIn("general.name", parser.kv)

        # Feeding a larger buffer after a format error must be a no-op.
        parser.feed(payload + b"\x00" * 64)
        self.assertNotIn("general.name", parser.kv)

        path = self.tmp_dir / "malformed_value.gguf"
        path.write_bytes(payload)
        meta = read_gguf_metadata(path)
        self.assertTrue(meta.header_parsed)
        self.assertEqual(meta.architecture, "llama")
        self.assertEqual(meta.display_name, "malformed_value")

    def test_short_header_read_returns_unparsed_fallback(self) -> None:
        import io
        from unittest.mock import patch

        path = self.tmp_dir / "short_read.gguf"
        header = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", 0) + struct.pack("<Q", 0)
        path.write_bytes(header + b"\x00" * 64)
        with patch.object(Path, "open", return_value=io.BytesIO(header[:20])):
            meta = read_gguf_metadata(path)
        self.assertFalse(meta.header_parsed)

    def test_memory_cursor_semantics_and_budget(self) -> None:
        from gguf_run import gguf_meta

        cursor = gguf_meta._MemoryCursor(b"0123456789")
        self.assertEqual(cursor.read(3), b"012")
        self.assertEqual(cursor.tell(), 3)
        self.assertEqual(cursor.seek(2, 1), 5)
        self.assertEqual(cursor.read(), b"56789")
        self.assertEqual(cursor.seek(0, 2), 10)
        self.assertEqual(cursor.seek(-3, 2), 7)
        self.assertEqual(cursor.read(2), b"78")

        # skip_string_array advances correctly and honors the element budget.
        strings = struct.pack("<Q", 2) + b"ab" + struct.pack("<Q", 3) + b"xyz" + b"TAIL"
        cur2 = gguf_meta._MemoryCursor(strings)
        budget = gguf_meta._HeaderBudget()
        cur2.skip_string_array(2, budget)
        self.assertEqual(cur2.tell(), len(strings) - 4)
        self.assertEqual(cur2.read(), b"TAIL")
        self.assertEqual(budget.skip_bytes, 5)
        self.assertEqual(budget.elements, 2)
        cur3 = gguf_meta._MemoryCursor(struct.pack("<Q", 500) + b"x" * 500)
        with self.assertRaises(EOFError):
            cur3.skip_string_array(2, gguf_meta._HeaderBudget())


if __name__ == "__main__":
    unittest.main()
