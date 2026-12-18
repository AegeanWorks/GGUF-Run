"""Shared validation and parsing helpers for hosts, ports, context and aliases."""

from __future__ import annotations

import ipaddress
import re
from typing import Optional

MAX_CONTEXT_TOKENS = 4 * 1024 * 1024
MIN_CONTEXT_TOKENS = 512
_ALIAS_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
KV_CACHE_TYPES = ("f16", "q8_0", "q4_0")
_KV_CACHE_ALIASES = {"f16": "f16", "q8": "q8_0", "q8_0": "q8_0", "q4": "q4_0", "q4_0": "q4_0"}


def parse_kv_cache_type(raw: str) -> Optional[str]:
    """Normalize a KV cache type name: f16 (default), q8_0, q4_0 (q8/q4 accepted)."""
    text = raw.strip().lower().replace("-", "_")
    return _KV_CACHE_ALIASES.get(text)


def normalize_kv_cache_type(raw: object, *, default: str = "f16") -> str:
    """Validate a stored KV cache type; invalid values fall back to `default`."""
    if isinstance(raw, str):
        parsed = parse_kv_cache_type(raw)
        if parsed is not None:
            return parsed
    return default


def sanitize_text(text: str) -> str:
    """Replace terminal control characters (except tab/newline) with '?'.

    Model metadata, repo ids and file names come from untrusted files and APIs;
    printing them raw to a terminal allows escape-sequence injection (OSC 52
    clipboard writes, cursor spoofing). Tk renders text literally, so this is
    for terminal/TUI output and stored display names.
    """
    return _CONTROL_CHARS_RE.sub("?", text)


def to_int_strict(text: str) -> Optional[int]:
    """Parse a non-negative ASCII integer; superscripts and other Unicode digits fail."""
    stripped = text.strip()
    if not stripped or not stripped.isascii() or not stripped.isdigit():
        return None
    try:
        return int(stripped)
    except ValueError:
        return None


def validate_host(raw: str) -> Optional[str]:
    """Validate a bind host and return it without IPv6 brackets, or None if invalid.

    Empty input is invalid here; use `normalize_bind_host` when an empty value
    should fall back to the default.
    """
    text = raw.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if not text or any(ch.isspace() for ch in text):
        return None
    if ":" in text:
        try:
            ipaddress.IPv6Address(text)
        except ValueError:
            return None
        return text
    if not all(ch.isascii() and (ch.isalnum() or ch in ".-_") for ch in text):
        return None
    return text


def normalize_bind_host(raw: str, *, default: str = "127.0.0.1") -> Optional[str]:
    """Validate a stored/entered bind host; empty input falls back to `default`."""
    text = raw.strip()
    if not text:
        return default
    return validate_host(text)


def format_url_host(host: str) -> str:
    """Bracket bare IPv6 addresses for use in URLs (http://[::1]:8080/v1)."""
    bare = host.strip()
    if bare.startswith("[") and bare.endswith("]"):
        bare = bare[1:-1]
    if ":" in bare:
        return f"[{bare}]"
    return bare


def is_loopback_host(host: str) -> bool:
    """True for localhost, 127.0.0.0/8 and ::1 (bracketed IPv6 accepted)."""
    bare = host.strip()
    if bare.startswith("[") and bare.endswith("]"):
        bare = bare[1:-1]
    if not bare:
        return False
    if bare.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(bare).is_loopback
    except ValueError:
        return False


def parse_context_value(raw: str) -> Optional[int]:
    """Parse context token counts such as '16384', '16k', or '32K' within 512..4M."""
    text = raw.strip().lower()
    if not text:
        return None
    multiplier = 1
    if text.endswith("k"):
        multiplier = 1024
        text = text[:-1].strip()
    number = to_int_strict(text)
    if number is None:
        return None
    value = number * multiplier
    return value if MIN_CONTEXT_TOKENS <= value <= MAX_CONTEXT_TOKENS else None


def parse_port_value(raw: str) -> Optional[int]:
    """Parse a TCP port in 1..65535 using strict ASCII digits."""
    number = to_int_strict(raw)
    if number is None or not 1 <= number <= 65535:
        return None
    return number


def validate_alias(raw: str) -> Optional[str]:
    """Validate a provider model alias: letters, digits, dot, underscore, hyphen."""
    text = raw.strip()
    if not text or not _ALIAS_RE.match(text):
        return None
    return text


def parse_host_port_input(
    raw: str, *, current_host: str, current_port: int
) -> tuple[Optional[str], Optional[int], Optional[str]]:
    """Parse a settings-menu endpoint entry.

    Accepts `host:port`, `host` (keeps current port), `port` or `:port` (keeps
    current host), `[::1]:8080`, `[::1]` and bare IPv6 like `::1` (keeps the
    current port). Returns (host, port, error_message); error is None on success.
    """
    text = raw.strip()
    if not text:
        return None, None, "Unchanged."
    host_part = ""
    port_part: Optional[str] = None
    if text.startswith("["):
        closing = text.find("]")
        if closing < 0:
            return None, None, "Invalid IPv6 host: missing ']'. Use [::1]:8080 or a hostname/IPv4."
        host_part = text[1:closing]
        remainder = text[closing + 1 :]
        if remainder.startswith(":"):
            port_part = remainder[1:]
        elif remainder:
            return None, None, f"Invalid endpoint '{text}'. Use [::1]:8080 or a hostname/IPv4."
    elif text.count(":") > 1:
        host_part = text
    elif ":" in text:
        host_part, port_part = text.rsplit(":", 1)
    elif to_int_strict(text) is not None:
        port_part = text
    else:
        host_part = text

    new_host = current_host
    if host_part.strip():
        validated = validate_host(host_part)
        if validated is None:
            return None, None, (
                f"Invalid host '{host_part}'. Use a hostname/IPv4, bracketed [::1]:8080, or bare IPv6 like ::1."
            )
        new_host = validated

    new_port = current_port
    if port_part is not None and port_part.strip():
        parsed_port = parse_port_value(port_part)
        if parsed_port is None:
            return None, None, f"Invalid port '{port_part.strip()}' (expected 1-65535)."
        new_port = parsed_port
    return new_host, new_port, None
