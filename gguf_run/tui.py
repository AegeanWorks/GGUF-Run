"""Zero-dependency terminal UI helpers: ASCII art banner, ANSI styling, and in-place redraw."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_VT_ENABLED = False

ASCII_LOGO = (
    r"   ____  ____ _   _ _____     ____              ",
    r"  / ___|/ ___| | | |  ___|   |  _ \ _   _ _ __  ",
    r" | |  _| |  _| | | | |_ _____| |_) | | | | '_ \ ",
    r" | |_| | |_| | |_| |  _|_____|  _ <| |_| | | | |",
    r"  \____|\____|\___/|_|       |_| \_\\__,_|_| |_|",
)


def _enable_windows_vt() -> None:
    global _VT_ENABLED
    if _VT_ENABLED or platform.system().lower() != "windows":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_uint32()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
        _VT_ENABLED = True
    except Exception:
        _VT_ENABLED = True


def is_tty() -> bool:
    try:
        return bool(sys.stdout.isatty())
    except Exception:
        return False


def colors_enabled() -> bool:
    if os.environ.get("NO_COLOR") is not None:
        return False
    if not is_tty():
        return False
    _enable_windows_vt()
    return True


def clear_screen() -> None:
    """Clear the terminal buffer and move cursor home when running in an interactive TTY."""
    if not is_tty():
        return
    if platform.system().lower() == "windows":
        try:
            subprocess.run(["cmd", "/c", "cls"], timeout=2.0, check=False)
        except (OSError, subprocess.TimeoutExpired):
            pass
    _enable_windows_vt()
    sys.stdout.write("\x1b[3J\x1b[2J\x1b[H")
    sys.stdout.flush()


def visible_len(text: str) -> int:
    return len(_ANSI_RE.sub("", text))


def _style(text: str, code: str) -> str:
    if not colors_enabled():
        return text
    return f"\x1b[{code}m{text}\x1b[0m"


def bold(text: str) -> str:
    return _style(text, "1")


def dim(text: str) -> str:
    return _style(text, "2")


def cyan(text: str) -> str:
    return _style(text, "36")


def magenta(text: str) -> str:
    return _style(text, "95")


def green(text: str) -> str:
    return _style(text, "92")


def yellow(text: str) -> str:
    return _style(text, "93")


def red(text: str) -> str:
    return _style(text, "91")


def paint_fit(status: str, label: str) -> str:
    if status == "fits_vram":
        return green(label)
    if status in ("needs_vram_freed", "partial_offload"):
        return yellow(label)
    if status == "cpu_only":
        return cyan(label)
    return red(label)


def paint_type(model_type: str, padded: str) -> str:
    if model_type == "code":
        return cyan(padded)
    if model_type == "vision":
        return magenta(padded)
    if model_type == "reason":
        return yellow(padded)
    if model_type in ("image", "audio", "embed"):
        return dim(padded)
    return padded


def render_banner(version: str, subtitle: str = "Local llama-server launcher & VRAM fit checker") -> list[str]:
    """Return the ASCII logo lines with version and subtitle."""
    lines = [magenta(line) for line in ASCII_LOGO]
    lines.append(f"  {bold(f'v{version}')}  {dim('--  ' + subtitle)}")
    return lines


def render_box(title: str, body_lines: list[str], *, min_width: int = 74) -> list[str]:
    """Render a clean ASCII framed box that aligns even with ANSI color codes."""
    inner_w = max(min_width, visible_len(title) + 4, *(visible_len(line) + 2 for line in body_lines))
    top_label = f" {title} " if title else ""
    dashes = max(0, inner_w - len(top_label) - 1)
    top = "+" + "-" + top_label + ("-" * dashes) + "+"
    bottom = "+" + ("-" * inner_w) + "+"
    out = [dim(top)]
    for line in body_lines:
        pad = max(0, inner_w - visible_len(line) - 2)
        out.append(f"{dim('|')} {line}{' ' * pad} {dim('|')}")
    out.append(dim(bottom))
    return out
