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


if __name__ == "__main__":
    unittest.main()
