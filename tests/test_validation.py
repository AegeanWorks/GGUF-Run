"""Unit tests for shared validation helpers."""

from __future__ import annotations

import unittest

from gguf_run.validation import (
    format_url_host,
    normalize_kv_cache_type,
    parse_kv_cache_type,
    sanitize_text,
    is_loopback_host,
    normalize_bind_host,
    parse_context_value,
    parse_host_port_input,
    parse_port_value,
    to_int_strict,
    validate_alias,
    validate_host,
)


class TestValidation(unittest.TestCase):
    def test_validate_host_matrix(self) -> None:
        self.assertEqual(validate_host("127.0.0.1"), "127.0.0.1")
        self.assertEqual(validate_host("localhost"), "localhost")
        self.assertEqual(validate_host("my-host.local"), "my-host.local")
        self.assertEqual(validate_host("::1"), "::1")
        self.assertEqual(validate_host("[::1]"), "::1")
        self.assertEqual(validate_host(" [fe80::1] "), "fe80::1")
        for bad in ("", "   ", "bad host", "http://127.0.0.1", "host:8080", "::zz", "[::1", "a;b", "\u00b2"):
            self.assertIsNone(validate_host(bad), bad)
        self.assertEqual(normalize_bind_host(""), "127.0.0.1")
        self.assertEqual(normalize_bind_host("  "), "127.0.0.1")
        self.assertIsNone(normalize_bind_host("bad host"))

    def test_parse_context_bounds_and_unicode_digits(self) -> None:
        self.assertEqual(parse_context_value("512"), 512)
        self.assertEqual(parse_context_value("16k"), 16384)
        self.assertEqual(parse_context_value(" 32K "), 32768)
        self.assertEqual(parse_context_value("4096k"), 4 * 1024 * 1024)
        for bad in ("", "511", "4097k", "abc", "1.5k", "\u00b2", "\u0661\u0666k", "9" * 5000):
            self.assertIsNone(parse_context_value(bad), bad)

    def test_to_int_strict_and_port(self) -> None:
        self.assertEqual(to_int_strict(" 42 "), 42)
        self.assertEqual(to_int_strict("0"), 0)
        self.assertIsNone(to_int_strict(""))
        self.assertIsNone(to_int_strict("-1"))
        self.assertIsNone(to_int_strict("12x"))
        self.assertIsNone(to_int_strict("\u00b2"))
        self.assertIsNone(to_int_strict("9" * 5000))
        self.assertEqual(parse_port_value("8080"), 8080)
        self.assertEqual(parse_port_value(" 1 "), 1)
        self.assertEqual(parse_port_value("65535"), 65535)
        for bad in ("0", "65536", "-1", "abc", "", "\u00b2"):
            self.assertIsNone(parse_port_value(bad), bad)

    def test_alias_and_url_helpers(self) -> None:
        self.assertEqual(validate_alias("local-model"), "local-model")
        self.assertEqual(validate_alias(" Qwen2.5_7B "), "Qwen2.5_7B")
        for bad in ("", "   ", "bad alias", "a/b", "x:1", "mod\u00e8le"):
            self.assertIsNone(validate_alias(bad), bad)
        self.assertEqual(format_url_host("127.0.0.1"), "127.0.0.1")
        self.assertEqual(format_url_host("::1"), "[::1]")
        self.assertEqual(format_url_host("[::1]"), "[::1]")
        self.assertEqual(format_url_host("localhost"), "localhost")

    def test_loopback_host_matrix(self) -> None:
        for good in ("localhost", "LOCALHOST", "127.0.0.1", "127.0.0.2", "::1", "[::1]"):
            self.assertTrue(is_loopback_host(good), good)
        for bad in ("", "0.0.0.0", "192.168.1.5", "example.com", "::", "not a host"):
            self.assertFalse(is_loopback_host(bad), bad)

    def test_sanitize_text_replaces_controls_but_keeps_tab_newline(self) -> None:
        self.assertEqual(sanitize_text("ok\tline\nnext"), "ok\tline\nnext")
        self.assertEqual(sanitize_text("evil\x1b]52;c;x\x07name"), "evil?]52;c;x?name")
        self.assertEqual(sanitize_text("a\x00b\x9fc"), "a?b?c")
        self.assertEqual(sanitize_text("plain unicode \u00e9"), "plain unicode \u00e9")

    def test_kv_cache_type_aliases_and_defaults(self) -> None:
        self.assertEqual(parse_kv_cache_type("f16"), "f16")
        self.assertEqual(parse_kv_cache_type(" Q8_0 "), "q8_0")
        self.assertEqual(parse_kv_cache_type("q8"), "q8_0")
        self.assertEqual(parse_kv_cache_type("Q4-0"), "q4_0")
        self.assertEqual(parse_kv_cache_type("q4"), "q4_0")
        self.assertIsNone(parse_kv_cache_type("fp32"))
        self.assertIsNone(parse_kv_cache_type(""))
        self.assertEqual(normalize_kv_cache_type("q8"), "q8_0")
        self.assertEqual(normalize_kv_cache_type(None), "f16")
        self.assertEqual(normalize_kv_cache_type(3), "f16")
        self.assertEqual(normalize_kv_cache_type("bogus"), "f16")

    def test_parse_host_port_input_matrix(self) -> None:
        host, port, err = parse_host_port_input("", current_host="127.0.0.1", current_port=8080)
        self.assertEqual((host, port, err), (None, None, "Unchanged."))

        host, port, err = parse_host_port_input("host:9001", current_host="127.0.0.1", current_port=8080)
        self.assertEqual((host, port, err), ("host", 9001, None))

        host, port, err = parse_host_port_input("host", current_host="127.0.0.1", current_port=8080)
        self.assertEqual((host, port, err), ("host", 8080, None))

        host, port, err = parse_host_port_input("9090", current_host="127.0.0.1", current_port=8080)
        self.assertEqual((host, port, err), ("127.0.0.1", 9090, None))

        host, port, err = parse_host_port_input(":9090", current_host="127.0.0.1", current_port=8080)
        self.assertEqual((host, port, err), ("127.0.0.1", 9090, None))

        host, port, err = parse_host_port_input("[::1]:7001", current_host="127.0.0.1", current_port=8080)
        self.assertEqual((host, port, err), ("::1", 7001, None))

        host, port, err = parse_host_port_input("[::1]", current_host="127.0.0.1", current_port=8080)
        self.assertEqual((host, port, err), ("::1", 8080, None))

        host, port, err = parse_host_port_input("::1", current_host="127.0.0.1", current_port=8080)
        self.assertEqual((host, port, err), ("::1", 8080, None))

        # A trailing colon with no port keeps the current port.
        host, port, err = parse_host_port_input("host:", current_host="127.0.0.1", current_port=8080)
        self.assertEqual((host, port, err), ("host", 8080, None))

        for bad in ("[::1", "[::1]x", "host:notaport", "host:0", "host:70000", "bad host"):
            host, port, err = parse_host_port_input(bad, current_host="127.0.0.1", current_port=8080)
            self.assertIsNone(host, bad)
            self.assertIsNone(port, bad)
            self.assertIsNotNone(err, bad)


if __name__ == "__main__":
    unittest.main()
