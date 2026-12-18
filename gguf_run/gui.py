"""Instant-launch dark-mode native desktop GUI for GGUF-Run (stdlib tkinter/ttk)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import logging
import os
from pathlib import Path
import platform
import queue
import re
import shlex
import subprocess
import threading
from typing import Any, Callable, Optional
import webbrowser

from gguf_run import __version__
from gguf_run.client_sync import (
    get_opencode_integration_status,
    install_opencode_integration,
    sync_opencode_config,
)
from gguf_run.config import AppConfig, load_config, save_config
from gguf_run.discovery import discover_gguf_models, find_llama_server, suggest_model_dirs
from gguf_run.fit import FitEstimate, estimate_fit
from gguf_run.gguf_meta import GgufMetadata
from gguf_run.hardware import HardwareInfo, detect_hardware
from gguf_run.hf_download import (
    DownloadCancelled,
    HfFile,
    download_hf_gguf_file,
    list_repo_gguf_files,
    parse_repo_id,
    search_hf_gguf_models,
)
from gguf_run.hf_lookup import default_hf_cache_path, enrich_models_with_hf
from gguf_run.server import (
    default_log_path,
    find_reserved_extra_arg,
    get_server_status,
    start_server,
    stop_server,
)
from gguf_run.validation import (
    MAX_CONTEXT_TOKENS,
    format_url_host,
    normalize_bind_host,
    parse_context_value,
    parse_kv_cache_type,
    parse_port_value,
    to_int_strict,
    validate_alias,
)

BG_ROOT = "#0f111a"
BG_CARD = "#171a26"
BG_INPUT = "#212538"
BG_SELECT = "#2e244d"
BG_STRIPE = "#141827"
FG_TEXT = "#f8fafc"
FG_MUTED = "#b6c2d6"
FG_DIM = "#a3aec2"
ACCENT = "#a466f5"
ACCENT_HOVER = "#8452e8"
ACCENT_ACTIVE = "#6d28d9"
ACCENT_SOFT = "#c4a0ff"
ACCENT_BG = "#7c3aed"  # primary button / active pill background (white text >= 5.7:1)
_GEOMETRY_RE = re.compile(r"^(\d+)x(\d+)(?:([+-]\d+)([+-]\d+))?$")
GREEN = "#22c55e"
GREEN_SOFT = "#86efac"
YELLOW = "#eab308"
CYAN = "#38bdf8"
RED = "#f87171"
RED_SOFT = "#fca5a5"
BORDER = "#2a2f45"

FIT_COLORS = {
    "fits_vram": GREEN,
    "needs_vram_freed": YELLOW,
    "partial_offload": YELLOW,
    "cpu_only": CYAN,
    "may_not_fit": RED,
    "pending": FG_MUTED,
}


class UiQueue:
    """Thread-safe callback queue drained on the Tk main thread."""

    def __init__(self) -> None:
        self._q: queue.Queue[Callable[[], Any]] = queue.Queue()

    def post(self, fn: Callable[[], Any]) -> None:
        self._q.put(fn)

    def drain(
        self,
        call: Callable[[Callable[[], Any]], None],
        max_callbacks: Optional[int] = None,
    ) -> int:
        count = 0
        while max_callbacks is None or count < max_callbacks:
            try:
                fn = self._q.get_nowait()
            except queue.Empty:
                return count
            call(fn)
            count += 1
        return count


@dataclass(frozen=True)
class ModelRow:
    meta: GgufMetadata
    fit: FitEstimate
    label: str
    vram_text: str
    fit_text: str


def format_ctx_short(tokens: Optional[int]) -> str:
    if tokens is None:
        return "-"
    if tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return str(tokens)


def parse_ctx_text(raw: str) -> Optional[int]:
    return parse_context_value(raw)


def merge_models_dirs(existing: tuple[str, ...] | list[str], new_dir: str) -> tuple[str, ...]:
    """Append a folder to the configured list, preserving order and deduplicating."""
    merged: list[str] = []
    for item in (*existing, new_dir):
        cleaned = str(item).strip()
        if cleaned and cleaned not in merged:
            merged.append(cleaned)
    return tuple(merged)


def clamp_geometry(geometry: str, screen_w: int, screen_h: int) -> str:
    """Keep a restored window geometry on screen (clamp size, pull off-screen origins)."""
    match = _GEOMETRY_RE.match(geometry)
    if not match:
        return geometry
    width = max(320, min(int(match.group(1)), max(320, screen_w)))
    height = max(240, min(int(match.group(2)), max(240, screen_h)))
    if match.group(3) is None:
        return f"{width}x{height}"
    raw_x = int(match.group(3))
    raw_y = int(match.group(4))
    x = 0 if width >= screen_w else max(0, min(raw_x, screen_w - width))
    y = 0 if height >= screen_h else max(0, min(raw_y, screen_h - height))
    return f"{width}x{height}{x:+d}{y:+d}"


def resolve_download_dirs(existing: tuple[str, ...] | list[str], dest: Path) -> tuple[str, ...]:
    """Add a download destination to the configured model folders if missing."""
    resolved = str(dest.expanduser().resolve())
    current = tuple(existing)
    if resolved in current:
        return current
    return merge_models_dirs(current, resolved)


def resolve_ctx_text(raw: str, default_ctx: int) -> int:
    parsed = parse_ctx_text(raw)
    return parsed if parsed is not None else default_ctx


def parse_gpu_layers_text(raw: str) -> tuple[bool, Optional[int]]:
    text = raw.strip().lower()
    if not text or text == "auto":
        return True, None
    value = to_int_strict(text)
    if value is None:
        return False, None
    return True, value


def parse_extra_args_text(raw: str) -> tuple[Optional[list[str]], Optional[str]]:
    text = raw.strip()
    if not text:
        return [], None
    try:
        parts = shlex.split(text, posix=platform.system().lower() != "windows")
    except ValueError as exc:
        return None, str(exc)
    cleaned: list[str] = []
    for part in parts:
        if len(part) >= 2 and part[0] == part[-1] and part[0] in ("'", '"'):
            part = part[1:-1]
        if part:
            cleaned.append(part)
    return cleaned, None


def _pending_fit(meta: GgufMetadata) -> FitEstimate:
    weights = round(meta.file_size_gb, 2)
    return FitEstimate(
        weights_gb=weights,
        kv_cache_gb=0.0,
        overhead_gb=0.0,
        total_gb=weights,
        status="pending",
        status_label="checking hardware...",
        recommended_gpu_layers=99,
        max_fit_context=None,
        exact_kv=False,
    )


def build_model_rows(
    rows: list[tuple[GgufMetadata, FitEstimate]],
    *,
    query: str = "",
    type_filter: str = "all",
    sort_col: str = "model",
    sort_rev: bool = False,
    last_model: Optional[str] = None,
) -> list[ModelRow]:
    """Filter, sort, and label model rows without any Tk dependency."""
    needle = query.strip().lower()
    name_counts: dict[str, int] = {}
    for meta, _fit in rows:
        key = meta.display_name.lower()
        name_counts[key] = name_counts.get(key, 0) + 1

    filtered: list[tuple[GgufMetadata, FitEstimate]] = []
    for meta, fit in rows:
        if type_filter != "all" and (meta.model_type or "chat") != type_filter:
            continue
        if needle:
            haystacks = (
                meta.display_name.lower(),
                str(meta.path).lower(),
                meta.path.name.lower(),
                (meta.model_type or "").lower(),
                (meta.quantization or "").lower(),
            )
            if not any(needle in item for item in haystacks):
                continue
        filtered.append((meta, fit))

    def _sort_key(item: tuple[GgufMetadata, FitEstimate]) -> tuple[Any, ...]:
        meta, fit = item
        name = meta.display_name.lower()
        if sort_col == "type":
            return ((meta.model_type or "").lower(), name)
        if sort_col == "quant":
            return ((meta.quantization or "").lower(), name)
        if sort_col == "size":
            return (fit.weights_gb, name)
        if sort_col == "vram":
            return (fit.total_gb, name)
        if sort_col == "maxctx":
            return (fit.max_fit_context or 0, name)
        if sort_col == "fit":
            return (fit.status, name)
        return (name, meta.path.name.lower())

    filtered.sort(key=_sort_key, reverse=sort_rev)

    out: list[ModelRow] = []
    for meta, fit in filtered:
        label = meta.display_name
        if name_counts.get(meta.display_name.lower(), 0) > 1 and meta.path.parent.name:
            label = f"{label} ({meta.path.parent.name})"
        if last_model and str(meta.path) == last_model:
            label = f"* {label}"
        vram_text = f"{'' if fit.exact_kv else '~'}{fit.total_gb:.1f} GB"
        out.append(
            ModelRow(
                meta=meta,
                fit=fit,
                label=label,
                vram_text=vram_text,
                fit_text=fit.status_label,
            )
        )
    return out


def read_log_tail(path: Path, max_lines: int = 200, max_bytes: int = 65536) -> str:
    if not path.is_file():
        return ""
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            chunk = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    lines = chunk.splitlines()
    return "\n".join(lines[-max_lines:])


def _enable_dpi_awareness() -> None:
    if platform.system().lower() != "windows":
        return
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        return


def launch_gui(
    *,
    config_path: Optional[Path] = None,
    models_dirs_override: Optional[list[str]] = None,
    llama_server_override: Optional[str] = None,
    no_hf: bool = False,
) -> int:
    """Launch the native desktop GUI. Returns exit code (0 on clean close)."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk
        import tkinter.font as tkfont
    except Exception as exc:
        raise RuntimeError(f"tkinter GUI unavailable: {exc}") from exc

    cfg = load_config(path=config_path)
    if models_dirs_override:
        cfg = replace(cfg, models_dirs=tuple(str(Path(d).expanduser().resolve()) for d in models_dirs_override))
    if llama_server_override:
        cfg = replace(cfg, llama_server_path=llama_server_override)

    _enable_dpi_awareness()
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        raise RuntimeError(f"tkinter GUI unavailable (no display?): {exc}") from exc
    root.title(f"GGUF-Run v{__version__}")
    root.configure(bg=BG_ROOT)
    try:
        dpi = max(1.0, round(root.winfo_fpixels("1i") / 96.0, 2))
    except Exception:
        dpi = 1.0
    default_width = int(1180 * dpi)
    default_height = int(760 * dpi)
    initial_geometry = cfg.window_geometry or f"{default_width}x{default_height}"
    min_width = int(960 * dpi)
    min_height = int(620 * dpi)
    try:
        screen_w = int(root.winfo_screenwidth())
        screen_h = int(root.winfo_screenheight())
    except Exception:
        screen_w, screen_h = 0, 0
    if screen_w > 0 and screen_h > 0:
        initial_geometry = clamp_geometry(initial_geometry, screen_w, screen_h)
        min_width = min(min_width, max(320, screen_w))
        min_height = min(min_height, max(240, screen_h))
    root.geometry(initial_geometry)
    root.minsize(min_width, min_height)

    sys_name = platform.system().lower()
    preferred_family = "Segoe UI" if sys_name == "windows" else ("SF Pro Text" if sys_name == "darwin" else "DejaVu Sans")
    try:
        families = set(tkfont.families(root))
        base_family = preferred_family if preferred_family in families else str(tkfont.nametofont("TkDefaultFont").actual("family"))
        mono_preferred = "Consolas" if sys_name == "windows" else ("Menlo" if sys_name == "darwin" else "monospace")
        mono_family = mono_preferred if mono_preferred in families else str(tkfont.nametofont("TkFixedFont").actual("family"))
    except Exception:
        base_family = preferred_family
        mono_family = "monospace"

    body_font = (base_family, 10)
    meta_font = (base_family, 9)
    small_font = (base_family, 8)
    title_font = (base_family, 15, "bold")
    brand_font = (base_family, 17, "bold")
    button_font = (base_family, 9)
    button_bold_font = (base_family, 9, "bold")
    try:
        body_linespace = tkfont.Font(root=root, font=body_font).metrics("linespace")
    except Exception:
        body_linespace = 19
    row_height = max(28, int(body_linespace * 1.55))

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    style.configure("TFrame", background=BG_ROOT)
    style.configure("Card.TFrame", background=BG_CARD)
    style.configure("TLabel", background=BG_ROOT, foreground=FG_TEXT, font=body_font)
    style.configure("Card.TLabel", background=BG_CARD, foreground=FG_TEXT, font=body_font)
    style.configure("Muted.TLabel", background=BG_CARD, foreground=FG_MUTED, font=meta_font)
    style.configure("Title.TLabel", background=BG_CARD, foreground=FG_TEXT, font=title_font)
    style.configure(
        "Treeview",
        background=BG_CARD,
        foreground=FG_TEXT,
        fieldbackground=BG_CARD,
        borderwidth=0,
        rowheight=row_height,
        font=body_font,
    )
    style.configure(
        "Treeview.Heading",
        background=BG_INPUT,
        foreground=FG_TEXT,
        relief="flat",
        font=(base_family, 9, "bold"),
    )
    style.map("Treeview", background=[("selected", BG_SELECT)], foreground=[("selected", FG_TEXT)])
    style.map("Treeview.Heading", background=[("active", BORDER)])

    state: dict[str, Any] = {
        "cfg": cfg,
        "hw": HardwareInfo(0.0, 0.0, 0.0, 0.0),
        "hw_ready": False,
        "llama_path": None,
        "models": [],
        "rows": [],
        "fit_by_path": {},
        "item_to_meta": {},
        "type_filter": "all",
        "sort_col": "model",
        "sort_rev": False,
        "busy": False,
        "busy_kind": None,
        "cancel_launch": False,
        "scan_gen": 0,
        "scan_inflight": False,
        "rescan_pending": False,
        "scan_workers_left": 0,
        "scanning": True,
        "hf_pending": False,
        "settings_win": None,
        "download_win": None,
        "download_running": False,
        "cancel_download": False,
        "closing": False,
        "refreshing_table": False,
        "link_running": False,
        "status_refresh_running": False,
        "status_seq": 0,
        "ui_queue": UiQueue(),
        "ui_poll_id": None,
        "server_status": {"running": False, "ready": False, "health": "unreachable"},
        "last_log_path": str(default_log_path()),
        "search_after_id": None,
        "status_poll_id": None,
        "log_window": None,
        "log_after_id": None,
        "log_last_content": None,
        "log_last_stamp": None,
    }

    def _alive() -> bool:
        if state["closing"]:
            return False
        try:
            return bool(root.winfo_exists())
        except Exception:
            return False

    def _safe(fn: Callable[[], Any]) -> None:
        if not _alive():
            return
        try:
            fn()
        except Exception:
            logging.getLogger(__name__).exception("GUI callback failed")

    def _ui_call(fn: Callable[[], Any]) -> None:
        if state["closing"]:
            return
        state["ui_queue"].post(fn)

    MAX_UI_CALLBACKS_PER_TICK = 200

    def _drain_ui_queue() -> None:
        if state["closing"] or not _alive():
            return
        drained = 0
        try:
            drained = state["ui_queue"].drain(_safe, MAX_UI_CALLBACKS_PER_TICK)
        finally:
            if not state["closing"] and _alive():
                # Yield back to Tk after a full batch so a callback storm cannot
                # freeze redraws; poll quickly while work arrives and back off
                # when the queue is idle so the app can actually sleep.
                if drained >= MAX_UI_CALLBACKS_PER_TICK:
                    delay = 10
                elif drained > 0:
                    delay = 30
                else:
                    delay = 150
                try:
                    state["ui_poll_id"] = root.after(delay, _drain_ui_queue)
                except tk.TclError:
                    state["ui_poll_id"] = None

    def _widget_alive(widget: Any) -> bool:
        try:
            return bool(widget.winfo_exists())
        except Exception:
            return False

    button_colors: dict[Any, tuple[str, str]] = {}

    def _bind_hover(btn: tk.Button) -> None:
        def on_enter(_event: Any) -> None:
            if str(btn.cget("state")) != "disabled":
                _normal, hover = button_colors.get(btn, (BG_INPUT, BG_INPUT))
                btn.configure(bg=hover)

        def on_leave(_event: Any) -> None:
            if str(btn.cget("state")) != "disabled":
                _normal, _hover = button_colors.get(btn, (BG_INPUT, BG_INPUT))
                btn.configure(bg=_normal)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)

    def _style_button(btn: tk.Button, bg: str, hover: str, active: str, *, fg: str = FG_TEXT) -> None:
        button_colors[btn] = (bg, hover)
        btn.configure(bg=bg, activebackground=active, fg=fg)

    def _btn(
        parent: tk.Widget,
        text: str,
        command: Any,
        *,
        kind: str = "secondary",
        padx: Optional[int] = None,
        pady: Optional[int] = None,
        font: Any = None,
    ) -> tk.Button:
        kinds = {
            "primary": (ACCENT_BG, ACCENT_HOVER, ACCENT_ACTIVE, "#ffffff", 16, 7, button_bold_font),
            "secondary": (BG_INPUT, "#2b3149", BORDER, FG_TEXT, 10, 5, button_font),
            "quiet": (BG_CARD, "#222739", BG_INPUT, FG_MUTED, 8, 4, meta_font),
            "danger": ("#3b1717", "#5c1f1f", "#7f1d1d", RED_SOFT, 10, 5, button_font),
            "pill": (BG_INPUT, "#2b3149", ACCENT, FG_TEXT, 8, 3, small_font),
        }
        bg, hover, active, fg, default_px, default_py, default_font = kinds.get(kind, kinds["secondary"])
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=active,
            activeforeground=FG_TEXT,
            disabledforeground=FG_DIM,
            relief="flat",
            bd=0,
            padx=default_px if padx is None else padx,
            pady=default_py if pady is None else pady,
            cursor="hand2",
            font=default_font if font is None else font,
            highlightthickness=1,
            highlightbackground=BORDER,
            highlightcolor=ACCENT,
            takefocus=1,
        )
        button_colors[btn] = (bg, hover)
        _bind_hover(btn)
        return btn

    # ---------------- Header Card ----------------
    header = tk.Frame(root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=16, pady=10)
    header.pack(fill="x", padx=12, pady=(12, 8))

    header_top = tk.Frame(header, bg=BG_CARD)
    header_top.pack(fill="x")

    tk.Label(header_top, text="GGUF-Run", bg=BG_CARD, fg=ACCENT, font=brand_font).pack(side="left")
    tk.Label(header_top, text=f" v{__version__}", bg=BG_CARD, fg=FG_MUTED, font=meta_font).pack(side="left", pady=(5, 0))
    tk.Label(
        header_top,
        text="F5 Refresh  |  Ctrl+F Search  |  Enter Launch",
        bg=BG_CARD,
        fg=FG_DIM,
        font=small_font,
    ).pack(side="left", padx=(16, 0), pady=(4, 0))

    server_pill = tk.Label(
        header_top,
        text="STOPPED",
        bg=BG_INPUT,
        fg=FG_MUTED,
        padx=12,
        pady=4,
        font=(base_family, 9, "bold"),
    )
    server_pill.pack(side="right", padx=(8, 0))

    oc_pill_btn = _btn(header_top, "OpenCode / T3 Bridge", lambda: _link_opencode(), kind="secondary", padx=10, pady=4)
    oc_pill_btn.pack(side="right", padx=(8, 0))

    hw_var = tk.StringVar(value="Detecting RAM, GPU VRAM, and llama-server...")
    hw_label = tk.Label(
        header,
        textvariable=hw_var,
        bg=BG_CARD,
        fg=FG_MUTED,
        font=meta_font,
        anchor="w",
        justify="left",
    )
    hw_label.pack(fill="x", pady=(8, 0))
    hw_label.bind("<Configure>", lambda event: hw_label.configure(wraplength=max(200, event.width - 4)))

    # ---------------- Toolbar ----------------
    toolbar = tk.Frame(root, bg=BG_ROOT)
    toolbar.pack(fill="x", padx=12, pady=(0, 8))

    tk.Label(toolbar, text="Search", bg=BG_ROOT, fg=FG_MUTED, font=meta_font).pack(side="left", padx=(0, 6))
    search_var = tk.StringVar()
    search_entry = tk.Entry(
        toolbar,
        textvariable=search_var,
        bg=BG_INPUT,
        fg=FG_TEXT,
        insertbackground=FG_TEXT,
        relief="flat",
        font=body_font,
        width=24,
        highlightthickness=1,
        highlightbackground=BORDER,
        highlightcolor=ACCENT,
    )
    search_entry.pack(side="left", ipady=5, padx=(0, 10))

    type_buttons: dict[str, tk.Button] = {}
    type_bar = tk.Frame(toolbar, bg=BG_ROOT)
    type_bar.pack(side="left")

    def _set_type_filter(kind: str) -> None:
        state["type_filter"] = kind
        for key, btn in type_buttons.items():
            if key == kind:
                _style_button(btn, ACCENT_BG, ACCENT_HOVER, ACCENT_ACTIVE, fg="#ffffff")
            else:
                _style_button(btn, BG_INPUT, "#2b3149", BORDER, fg=FG_TEXT)
        _refresh_table()

    for kind in ("all", "chat", "code", "vision", "reason", "image", "audio", "embed"):
        lbl = "All" if kind == "all" else kind
        b = _btn(type_bar, lbl, lambda k=kind: _set_type_filter(k), kind="pill")
        b.pack(side="left", padx=2)
        if kind == "all":
            _style_button(b, ACCENT_BG, ACCENT_HOVER, ACCENT_ACTIVE, fg="#ffffff")
        type_buttons[kind] = b

    settings_btn = _btn(toolbar, "Settings", lambda: _open_settings_dialog(), kind="secondary")
    settings_btn.pack(side="right", padx=(6, 0))
    refresh_btn = _btn(toolbar, "Refresh (F5)", lambda: _start_background_scan(), kind="secondary")
    refresh_btn.pack(side="right", padx=(6, 0))
    browse_btn = _btn(toolbar, "Browse Folder", lambda: _browse_models_folder(), kind="secondary")
    browse_btn.pack(side="right", padx=(6, 0))
    download_btn = _btn(toolbar, "Download HF", lambda: _open_download_dialog(), kind="secondary")
    download_btn.pack(side="right", padx=(6, 0))

    # ---------------- Content: Model Table + Details Inspector ----------------
    content = tk.Frame(root, bg=BG_ROOT)
    content.pack(fill="both", expand=True, padx=12, pady=(0, 8))

    details_card = tk.Frame(
        content,
        bg=BG_CARD,
        highlightbackground=BORDER,
        highlightthickness=1,
        padx=12,
        pady=10,
    )
    details_card.pack(side="right", fill="y", padx=(8, 0))

    table_card = tk.Frame(content, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
    table_card.pack(side="left", fill="both", expand=True)

    cols = ("model", "type", "quant", "size", "vram", "maxctx", "fit")
    headings = {
        "model": ("Model", 250, "w", 140),
        "type": ("Type", 64, "center", 56),
        "quant": ("Quant", 76, "center", 64),
        "size": ("Size", 68, "e", 60),
        "vram": ("VRAM", 74, "e", 64),
        "maxctx": ("MaxCtx", 62, "e", 56),
        "fit": ("Fit", 138, "w", 110),
    }
    tree = ttk.Treeview(table_card, columns=cols, show="headings", selectmode="browse")
    for c, (label, width, anchor, minwidth) in headings.items():
        tree.heading(c, text=label, command=lambda col=c: _sort_by(col))
        tree.column(
            c,
            width=int(width * dpi),
            minwidth=int(minwidth * dpi),
            anchor=anchor,
            stretch=(c == "model"),
        )
    tree.tag_configure("fits_vram", foreground=GREEN)
    tree.tag_configure("needs_vram_freed", foreground=YELLOW)
    tree.tag_configure("partial_offload", foreground=YELLOW)
    tree.tag_configure("cpu_only", foreground=CYAN)
    tree.tag_configure("may_not_fit", foreground=RED)
    tree.tag_configure("pending", foreground=FG_MUTED)
    tree.tag_configure("odd", background=BG_STRIPE)
    tree.tag_configure("even", background=BG_CARD)

    vsb = ttk.Scrollbar(table_card, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=vsb.set)
    tree.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")

    empty_label = tk.Label(
        table_card,
        text="",
        bg=BG_CARD,
        fg=FG_MUTED,
        font=body_font,
        justify="center",
        wraplength=max(240, int(360 * dpi)),
    )

    tk.Label(details_card, text="MODEL DETAILS", bg=BG_CARD, fg=FG_MUTED, font=(base_family, 8, "bold"), anchor="w").pack(fill="x")
    detail_name_var = tk.StringVar(value="No model selected")
    detail_name_label = tk.Label(
        details_card,
        textvariable=detail_name_var,
        bg=BG_CARD,
        fg=FG_TEXT,
        font=(base_family, 11, "bold"),
        anchor="w",
        justify="left",
        wraplength=max(200, int(250 * dpi)),
    )
    detail_name_label.pack(fill="x", pady=(4, 2))

    detail_type_var = tk.StringVar(value="Select a model to inspect its path, KV cache, and fit details.")
    detail_type_label = tk.Label(
        details_card,
        textvariable=detail_type_var,
        bg=BG_CARD,
        fg=FG_MUTED,
        font=meta_font,
        anchor="w",
        justify="left",
        wraplength=max(200, int(250 * dpi)),
    )
    detail_type_label.pack(fill="x", pady=(0, 4))

    detail_path_var = tk.StringVar(value="")
    detail_path_label = tk.Label(
        details_card,
        textvariable=detail_path_var,
        bg=BG_CARD,
        fg=FG_DIM,
        font=small_font,
        anchor="w",
        justify="left",
        wraplength=max(200, int(250 * dpi)),
    )
    detail_path_label.pack(fill="x", pady=(0, 4))

    tk.Frame(details_card, bg=BORDER, height=1).pack(fill="x", pady=(2, 6))

    detail_fit_var = tk.StringVar(value="-")
    detail_fit_label = tk.Label(details_card, textvariable=detail_fit_var, bg=BG_CARD, fg=FG_TEXT, font=button_bold_font, anchor="w", justify="left")
    detail_fit_label.pack(fill="x", pady=(0, 4))

    def _detail_line() -> tk.StringVar:
        var = tk.StringVar(value="-")
        tk.Label(
            details_card,
            textvariable=var,
            bg=BG_CARD,
            fg=FG_TEXT,
            font=meta_font,
            anchor="w",
            justify="left",
            wraplength=max(200, int(250 * dpi)),
        ).pack(fill="x", pady=1)
        return var

    detail_size_var = _detail_line()
    detail_total_var = _detail_line()
    detail_limits_var = _detail_line()
    detail_arch_var = _detail_line()
    detail_hf_var = _detail_line()

    tk.Frame(details_card, bg=BG_CARD).pack(fill="both", expand=True)
    details_btns = tk.Frame(details_card, bg=BG_CARD)
    details_btns.pack(fill="x", pady=(6, 0))
    copy_path_btn = _btn(details_btns, "Copy Path", lambda: _copy_selected_path(), kind="quiet")
    copy_path_btn.pack(side="left")
    reveal_btn = _btn(details_btns, "Reveal File", lambda: _reveal_selected(), kind="quiet")
    reveal_btn.pack(side="left", padx=(4, 0))
    copy_path_btn.configure(state="disabled")
    reveal_btn.configure(state="disabled")

    # ---------------- Bottom Launch Dock ----------------
    dock = tk.Frame(root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=10)
    dock.pack(fill="x", padx=12, pady=(0, 12))

    dock_top = tk.Frame(dock, bg=BG_CARD)
    dock_top.pack(fill="x")
    selected_var = tk.StringVar(value="Select a model above (or double-click to launch)")
    tk.Label(
        dock_top,
        textvariable=selected_var,
        bg=BG_CARD,
        fg=FG_TEXT,
        font=(base_family, 10, "bold"),
        anchor="w",
    ).pack(side="left", fill="x", expand=True)

    options_row = tk.Frame(dock, bg=BG_CARD)
    options_row.pack(fill="x", pady=(6, 0))
    ctx_var = tk.StringVar(value=format_ctx_short(cfg.default_ctx))
    flash_var = tk.BooleanVar(value=bool(cfg.flash_attn))
    gpu_var = tk.StringVar(value="Auto")

    tk.Label(options_row, text="Context", bg=BG_CARD, fg=FG_MUTED, font=meta_font).pack(side="left", padx=(0, 4))
    ctx_preset_buttons: list[tk.Button] = []
    for preset in ("8k", "16k", "32k", "64k"):
        preset_btn = _btn(options_row, preset, lambda p=preset: _set_ctx_preset(p), kind="pill")
        preset_btn.pack(side="left", padx=1)
        ctx_preset_buttons.append(preset_btn)
    ctx_entry = tk.Entry(
        options_row,
        textvariable=ctx_var,
        bg=BG_INPUT,
        fg=FG_TEXT,
        insertbackground=FG_TEXT,
        relief="flat",
        width=8,
        font=body_font,
        justify="center",
        highlightthickness=1,
        highlightbackground=BORDER,
        highlightcolor=ACCENT,
    )
    ctx_entry.pack(side="left", ipady=4, padx=(6, 6))
    ctx_hint_label = tk.Label(options_row, text="", bg=BG_CARD, fg=RED, font=small_font)
    ctx_hint_label.pack(side="left", padx=(0, 8))

    flash_check = tk.Checkbutton(
        options_row,
        text="Flash Attn",
        variable=flash_var,
        bg=BG_CARD,
        fg=FG_MUTED,
        selectcolor=BG_INPUT,
        activebackground=BG_CARD,
        activeforeground=FG_TEXT,
        highlightthickness=1,
        highlightbackground=BG_CARD,
        highlightcolor=ACCENT,
        takefocus=1,
        cursor="hand2",
        font=meta_font,
    )
    flash_check.pack(side="left", padx=(0, 10))

    tk.Label(options_row, text="GPU layers", bg=BG_CARD, fg=FG_MUTED, font=meta_font).pack(side="left", padx=(0, 4))
    gpu_entry = tk.Entry(
        options_row,
        textvariable=gpu_var,
        bg=BG_INPUT,
        fg=FG_TEXT,
        insertbackground=FG_TEXT,
        relief="flat",
        width=6,
        font=meta_font,
        justify="center",
        highlightthickness=1,
        highlightbackground=BORDER,
        highlightcolor=ACCENT,
    )
    gpu_entry.pack(side="left", ipady=4)
    gpu_hint_label = tk.Label(options_row, text="", bg=BG_CARD, fg=RED, font=small_font)
    gpu_hint_label.pack(side="left", padx=(6, 0))

    actions_row = tk.Frame(dock, bg=BG_CARD)
    actions_row.pack(fill="x", pady=(8, 0))
    launch_btn = _btn(actions_row, "Launch Model", lambda: _launch_selected(), kind="primary")
    launch_btn.pack(side="left", padx=(0, 6))
    stop_btn = _btn(actions_row, "Stop", lambda: _stop_running(False), kind="quiet")
    stop_btn.pack(side="left", padx=(0, 6))
    copy_api_btn = _btn(actions_row, "Copy API URL", lambda: _copy_api_url(), kind="secondary")
    copy_api_btn.pack(side="left", padx=(0, 6))
    webui_btn = _btn(actions_row, "Open Web UI", lambda: _open_web_ui(), kind="secondary")
    webui_btn.pack(side="left", padx=(0, 6))
    log_btn = _btn(actions_row, "Server Log", lambda: _open_log_viewer(), kind="secondary")
    log_btn.pack(side="left")

    status_var = tk.StringVar(value="Ready.")
    status_label = tk.Label(
        dock,
        textvariable=status_var,
        bg=BG_CARD,
        fg=FG_MUTED,
        font=meta_font,
        anchor="w",
        justify="left",
        wraplength=max(300, int(1100 * dpi)),
    )
    status_label.pack(fill="x", pady=(8, 0))

    def _on_root_configure(event: Any) -> None:
        if event.widget is not root or not _alive():
            return
        try:
            status_label.configure(wraplength=max(300, int(event.width) - 48))
        except tk.TclError:
            pass

    root.bind("<Configure>", _on_root_configure, add="+")

    def _set_status(message: str, kind: str = "muted") -> None:
        colors = {"muted": FG_MUTED, "info": CYAN, "ok": GREEN_SOFT, "warn": YELLOW, "error": RED}
        status_var.set(message)
        status_label.configure(fg=colors.get(kind, FG_MUTED))

    def _ctx_state() -> tuple[int, Optional[str]]:
        raw = ctx_var.get()
        parsed = parse_ctx_text(raw)
        if parsed is None:
            if raw.strip():
                return state["cfg"].default_ctx, "Invalid context (512-4194304, e.g. 16k)"
            return state["cfg"].default_ctx, None
        return parsed, None

    def _current_ctx() -> int:
        return _ctx_state()[0]

    def _commit_ctx() -> bool:
        if state["closing"] or not _alive():
            return False
        _ctx, err = _ctx_state()
        if err:
            ctx_hint_label.configure(text=err, fg=RED)
            return False
        ctx_hint_label.configure(text="")
        _recompute_fits()
        return True

    def _set_ctx_preset(preset: str) -> None:
        ctx_var.set(preset)
        _commit_ctx()

    def _commit_gpu_layers() -> bool:
        valid, _override = parse_gpu_layers_text(gpu_var.get())
        if not valid:
            gpu_hint_label.configure(text="Auto or integer >= 0")
            return False
        gpu_hint_label.configure(text="")
        return True

    def _update_header_badges() -> None:
        c: AppConfig = state["cfg"]
        hw: HardwareInfo = state["hw"]
        lp: Optional[Path] = state["llama_path"]
        dirs_str = ", ".join(c.models_dirs) if c.models_dirs else "(no folder set)"
        if state["hw_ready"]:
            gpu_label = hw.gpu_name or ("GPU" if hw.total_vram_gb > 0 else "CPU mode")
            vram_str = (
                f"{hw.free_vram_gb:.1f}/{hw.total_vram_gb:.1f} GB VRAM"
                if hw.total_vram_gb > 0
                else "no GPU VRAM"
            )
            hw_text = f"RAM: {hw.free_ram_gb:.1f}/{hw.total_ram_gb:.1f} GB free  |  {gpu_label}: {vram_str}"
            engine_str = lp.name if lp else "llama-server NOT FOUND"
        else:
            hw_text = "Detecting RAM & GPU VRAM..."
            engine_str = lp.name if lp else "detecting llama-server..."
        hw_var.set(f"{hw_text}  |  Engine: {engine_str}  |  Folder: {dirs_str}")

        oc = get_opencode_integration_status(
            alias=c.alias, host=c.default_host, port=c.default_port
        )
        if oc.get("installed") and oc.get("endpoint_mismatch"):
            _style_button(oc_pill_btn, "#3b2f12", "#52401b", "#3b2f12", fg=YELLOW)
            oc_pill_btn.configure(text="OpenCode: endpoint mismatch (click to re-link)")
        elif oc.get("installed"):
            _style_button(oc_pill_btn, "#14532d", "#166534", "#14532d", fg=GREEN_SOFT)
            suffix = " OK" if not oc.get("duplicate_matches") else " OK, duplicate alias"
            oc_pill_btn.configure(text=f"OpenCode: {oc['provider_key']} ({suffix})")
        elif oc.get("status") in ("invalid_json", "invalid_config", "unsupported_schema", "read_error"):
            _style_button(oc_pill_btn, "#3b2f12", "#52401b", "#3b2f12", fg=YELLOW)
            oc_pill_btn.configure(text="OpenCode: config error")
        else:
            _style_button(oc_pill_btn, BG_INPUT, "#2b3149", ACCENT, fg=FG_TEXT)
            oc_pill_btn.configure(text="OpenCode / T3 Bridge")

    def _sync_action_states() -> None:
        if state["closing"]:
            return
        busy = bool(state["busy"])
        linking = bool(state["link_running"])
        locked = busy or linking
        running = bool(state["server_status"].get("running"))
        normal_or_disabled = "disabled" if locked else "normal"
        for widget in (launch_btn, settings_btn, refresh_btn, browse_btn, download_btn):
            widget.configure(state=normal_or_disabled)
        oc_pill_btn.configure(state="disabled" if locked else "normal")
        # Lock the dock controls while an operation owns the model/server:
        # changing ctx/gpu/flash mid-launch would recompute fits and UI state
        # for options the worker already captured.
        for widget in (*ctx_preset_buttons, flash_check):
            widget.configure(state=normal_or_disabled)
        for widget in type_buttons.values():
            widget.configure(state=normal_or_disabled)
        for widget in (ctx_entry, gpu_entry):
            widget.configure(state="disabled" if locked else "normal")
        launch_active = busy and state.get("busy_kind") == "launch"
        if busy:
            stop_btn.configure(state="normal" if (launch_active and not linking) else "disabled")
            webui_btn.configure(state="disabled")
            copy_api_btn.configure(state="disabled")
        else:
            stop_btn.configure(state="normal" if running else "disabled")
            webui_btn.configure(state="normal" if running else "disabled")
            copy_api_btn.configure(state="normal")
        if running:
            _style_button(stop_btn, "#3b1717", "#5c1f1f", "#7f1d1d", fg=RED_SOFT)
        else:
            _style_button(stop_btn, BG_INPUT, BG_INPUT, BG_INPUT, fg=FG_MUTED)
        log_btn.configure(state="normal")

    def _set_busy(flag: bool, kind: Optional[str] = None) -> None:
        state["busy"] = flag
        state["busy_kind"] = kind if flag else None
        if not state["closing"]:
            try:
                root.configure(cursor="watch" if flag else "")
            except tk.TclError:
                pass
        _sync_action_states()
        if not flag and state.get("rescan_pending") and not state["link_running"] and not state["scan_inflight"] and not state["closing"]:
            state["rescan_pending"] = False
            _start_background_scan()

    def _apply_server_status(st: dict[str, Any], *, bump: bool = True) -> None:
        if bump:
            state["status_seq"] += 1
        state["server_status"] = st
        c: AppConfig = state["cfg"]
        if st.get("log_path"):
            state["last_log_path"] = str(st["log_path"])
        if st.get("running"):
            port = st.get("port", c.default_port)
            label = (st.get("model_name") or "llama-server")[:24]
            if st.get("ready"):
                state_word = "READY"
            elif st.get("health") == "loading":
                state_word = "LOADING"
            else:
                state_word = "RUNNING"
            server_pill.configure(text=f"{state_word} :{port} ({label})", bg="#14532d", fg=GREEN_SOFT)
        else:
            server_pill.configure(text=f"STOPPED :{c.default_port}", bg=BG_INPUT, fg=FG_MUTED)
        _sync_action_states()

    def _refresh_server_pill() -> None:
        if state["closing"] or state["status_refresh_running"]:
            return
        state["status_refresh_running"] = True
        seq = state["status_seq"]
        c: AppConfig = state["cfg"]

        def _worker() -> None:
            try:
                st = get_server_status(host=c.default_host, port=c.default_port, health_timeout=0.35)
            except Exception:
                st = {
                    "running": False,
                    "ready": False,
                    "health": "error",
                    "host": c.default_host,
                    "port": c.default_port,
                }

            def _apply() -> None:
                state["status_refresh_running"] = False
                if state["status_seq"] != seq:
                    return
                _apply_server_status(st, bump=False)

            _ui_call(_apply)

        threading.Thread(target=_worker, daemon=True).start()

    def _recompute_fits() -> None:
        ctx = _current_ctx()
        hw: HardwareInfo = state["hw"]
        models: list[GgufMetadata] = state["models"]
        if state["hw_ready"]:
            rows = [
                (m, estimate_fit(m, hw, context_length=ctx, kv_cache_type=state["cfg"].kv_cache_type))
                for m in models
            ]
        else:
            rows = [(m, _pending_fit(m)) for m in models]
        state["rows"] = rows
        state["fit_by_path"] = {str(m.path): fit for m, fit in rows}
        _refresh_table()

    def _get_selected_meta() -> Optional[GgufMetadata]:
        sel = tree.selection()
        if not sel:
            return None
        return state["item_to_meta"].get(sel[0])

    def _update_headings() -> None:
        for col, (label, _width, _anchor, _minw) in headings.items():
            arrow = ""
            if col == state["sort_col"]:
                arrow = " ▼" if state["sort_rev"] else " ▲"
            tree.heading(col, text=label + arrow)

    def _sort_by(col: str) -> None:
        if state["sort_col"] == col:
            state["sort_rev"] = not state["sort_rev"]
        else:
            state["sort_col"] = col
            state["sort_rev"] = False
        _refresh_table()

    def _update_empty_state(row_count: int) -> None:
        if row_count > 0:
            empty_label.place_forget()
            return
        query = search_var.get().strip()
        if state["models"]:
            if query:
                text = f"No models match '{query}'.\nPress Esc in the search box to clear."
            elif state["type_filter"] != "all":
                text = f"No '{state['type_filter']}' models found.\nTry the 'All' filter."
            else:
                text = "No models match the current filters."
        elif state["scanning"]:
            text = "Scanning models...\nYour GGUF files will appear here."
        else:
            dirs = ", ".join(state["cfg"].models_dirs) or "(no folder set)"
            text = f"No GGUF models found.\nFolder: {dirs}\nClick 'Browse Folder' to choose a models folder."
        empty_label.configure(text=text)
        empty_label.place(relx=0.5, rely=0.5, anchor="center")
        try:
            empty_label.lift()
        except tk.TclError:
            pass

    def _refresh_table() -> None:
        if state["closing"]:
            return
        rows = build_model_rows(
            state["rows"],
            query=search_var.get(),
            type_filter=state["type_filter"],
            sort_col=state["sort_col"],
            sort_rev=state["sort_rev"],
            last_model=state["cfg"].last_model,
        )
        prev_sel = _get_selected_meta()
        state["refreshing_table"] = True
        try:
            tree.delete(*tree.get_children())
        finally:
            state["refreshing_table"] = False
        state["item_to_meta"].clear()
        last_path = state["cfg"].last_model
        reselect_id: Optional[str] = None
        for idx, row in enumerate(rows):
            iid = tree.insert(
                "",
                "end",
                values=(
                    row.label,
                    row.meta.model_type or "chat",
                    row.meta.quantization or "-",
                    f"{row.fit.weights_gb:.1f} GB",
                    row.vram_text,
                    format_ctx_short(row.fit.max_fit_context),
                    row.fit_text,
                ),
                tags=(row.fit.status, "odd" if idx % 2 else "even"),
            )
            state["item_to_meta"][iid] = row.meta
            if prev_sel and row.meta.path == prev_sel.path:
                reselect_id = iid
            elif reselect_id is None and last_path and str(row.meta.path) == last_path:
                reselect_id = iid
        _update_headings()
        if reselect_id:
            tree.selection_set(reselect_id)
            tree.see(reselect_id)
        _on_select()
        _update_empty_state(len(rows))

    def _on_select(_event: Any = None) -> None:
        if not _alive() or state.get("refreshing_table"):
            return
        meta = _get_selected_meta()
        if meta is None:
            selected_var.set("Select a model above (or double-click to launch)")
            detail_name_var.set("No model selected")
            detail_type_var.set("Select a model to inspect its path, KV cache, and fit details.")
            detail_path_var.set("")
            detail_fit_var.set("-")
            detail_fit_label.configure(fg=FG_MUTED)
            for var in (detail_size_var, detail_total_var, detail_limits_var, detail_arch_var, detail_hf_var):
                var.set("-")
            copy_path_btn.configure(state="disabled")
            reveal_btn.configure(state="disabled")
            return
        fit = state["fit_by_path"].get(str(meta.path))
        if fit is None:
            fit = _pending_fit(meta)
        selected_var.set(
            f"{meta.display_name}   [{meta.model_type or 'chat'} | {meta.quantization or '-'} | "
            f"{'' if fit.exact_kv else '~'}{fit.total_gb:.1f} GB | {fit.status_label}]"
        )
        detail_name_var.set(meta.display_name)
        detail_type_var.set(f"{meta.model_type or 'chat'}  |  quant: {meta.quantization or '-'}")
        detail_path_var.set(str(meta.path))
        detail_fit_var.set(f"Fit: {fit.status_label}")
        detail_fit_label.configure(fg=FIT_COLORS.get(fit.status, FG_TEXT))
        kv_kind = "exact" if fit.exact_kv else "est."
        detail_size_var.set(f"Weights: {fit.weights_gb:.2f} GB  |  KV: {fit.kv_cache_gb:.2f} GB ({kv_kind})")
        detail_total_var.set(
            f"Total est.: {'' if fit.exact_kv else '~'}{fit.total_gb:.2f} GB  |  Overhead: {fit.overhead_gb:.2f} GB"
        )
        max_ctx_text = format_ctx_short(fit.max_fit_context) if fit.max_fit_context else "does not fit"
        detail_limits_var.set(f"Max fit ctx: {max_ctx_text}  |  GPU layers: {fit.recommended_gpu_layers}")
        detail_arch_var.set(
            f"Arch: {meta.architecture or '-'}  |  layers: {meta.block_count or '-'}  |  train ctx: {meta.context_length or '-'}"
        )
        detail_hf_var.set(f"HF: {meta.hf_repo or 'not matched'}")
        copy_path_btn.configure(state="normal")
        reveal_btn.configure(state="normal")

    def _copy_to_clipboard(text: str) -> None:
        try:
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update_idletasks()
        except tk.TclError:
            pass

    def _copy_selected_path() -> None:
        meta = _get_selected_meta()
        if meta is None:
            return
        _copy_to_clipboard(str(meta.path))
        _set_status(f"Copied model path: {meta.path}", "ok")

    def _open_in_file_manager(target: Path) -> None:
        sys_lower = platform.system().lower()
        if sys_lower == "windows":
            os.startfile(str(target))  # type: ignore[attr-defined]
            return
        opener = ["open", str(target)] if sys_lower == "darwin" else ["xdg-open", str(target)]

        def _launch_opener() -> None:
            error_text: Optional[str] = None
            try:
                result = subprocess.run(
                    opener,
                    timeout=5.0,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if result.returncode != 0:
                    error_text = f"{opener[0]} exited with status {result.returncode}"
            except Exception as exc:
                error_text = str(exc)
            if error_text is not None:
                _ui_call(lambda: _set_status(f"Could not open folder: {error_text}", "error"))

        threading.Thread(target=_launch_opener, daemon=True).start()

    def _reveal_selected() -> None:
        meta = _get_selected_meta()
        if meta is None:
            return
        try:
            _open_in_file_manager(meta.path.parent)
            _set_status(f"Opened folder: {meta.path.parent}", "info")
        except Exception as exc:
            _set_status(f"Could not open folder: {exc}", "error")

    def _copy_api_url() -> None:
        st = state["server_status"]
        if st.get("running"):
            host = st.get("host", state["cfg"].default_host)
            port = st.get("port", state["cfg"].default_port)
        else:
            host = state["cfg"].default_host
            port = state["cfg"].default_port
        url = f"http://{format_url_host(host)}:{port}/v1"
        _copy_to_clipboard(url)
        _set_status(f"Copied API URL: {url}", "ok")

    def _open_web_ui() -> None:
        st = state["server_status"]
        if not st.get("running"):
            _set_status("Server is not running. Launch a model first.", "warn")
            return
        host = st.get("host", state["cfg"].default_host)
        port = st.get("port", state["cfg"].default_port)
        url = f"http://{format_url_host(host)}:{port}"
        try:
            webbrowser.open_new_tab(url)
            _set_status(f"Opening Web UI: {url}", "info")
        except Exception as exc:
            _set_status(f"Could not open Web UI: {exc}", "error")

    def _open_log_viewer() -> None:
        existing = state.get("log_window")
        if existing is not None and _widget_alive(existing):
            try:
                existing.deiconify()
                existing.lift()
                existing.focus_set()
            except tk.TclError:
                pass
            return
        win = tk.Toplevel(root)
        win.title("GGUF-Run Server Log")
        win.configure(bg=BG_CARD)
        win.geometry(f"{int(800 * dpi)}x{int(460 * dpi)}")
        win.transient(root)
        state["log_window"] = win
        state["log_last_content"] = None
        state["log_last_stamp"] = None
        log_path_var = tk.StringVar(value=f"Log: {state['last_log_path']}")
        top = tk.Frame(win, bg=BG_CARD, padx=12, pady=10)
        top.pack(fill="x")
        tk.Label(top, textvariable=log_path_var, bg=BG_CARD, fg=FG_MUTED, font=meta_font, anchor="w").pack(side="left", fill="x", expand=True)
        body = tk.Frame(win, bg=BG_CARD, padx=12, pady=(0, 8))
        body.pack(fill="both", expand=True)
        text_widget = tk.Text(
            body,
            bg=BG_ROOT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief="flat",
            wrap="none",
            font=(mono_family, 9),
            state="disabled",
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        yscroll = ttk.Scrollbar(body, orient="vertical", command=text_widget.yview)
        text_widget.configure(yscrollcommand=yscroll.set)
        text_widget.pack(side="left", fill="both", expand=True)
        yscroll.pack(side="right", fill="y")

        def _on_log_close() -> None:
            state["log_window"] = None
            aid = state.get("log_after_id")
            state["log_after_id"] = None
            if aid is not None:
                try:
                    win.after_cancel(aid)
                except tk.TclError:
                    pass
            _prune_button_colors()
            try:
                win.destroy()
            except tk.TclError:
                pass

        def _refresh_log() -> None:
            if state.get("log_window") is not win or not _widget_alive(win):
                return
            try:
                current_path = state.get("last_log_path") or str(default_log_path())
                log_path_var.set(f"Log: {current_path}")
                try:
                    minimized = bool(win.state() == "iconic")
                except tk.TclError:
                    minimized = False
                content = state.get("log_last_content")
                if not minimized:
                    try:
                        stat = Path(current_path).stat()
                        stamp: Any = (stat.st_mtime_ns, stat.st_size)
                    except OSError:
                        stamp = None
                    if stamp is None or stamp != state.get("log_last_stamp"):
                        content = read_log_tail(Path(current_path), max_lines=250, max_bytes=65536)
                        state["log_last_stamp"] = stamp
                if content != state.get("log_last_content"):
                    state["log_last_content"] = content
                    text_widget.configure(state="normal")
                    text_widget.delete("1.0", "end")
                    text_widget.insert("end", content or "(log file is empty or not created yet)")
                    text_widget.configure(state="disabled")
                    text_widget.see("end")
            except tk.TclError:
                pass
            finally:
                # Always reschedule while the window lives: an exception in one
                # refresh must not permanently freeze log tailing.
                if state.get("log_window") is win and _widget_alive(win):
                    try:
                        state["log_after_id"] = win.after(700, _refresh_log)
                    except tk.TclError:
                        pass

        def _copy_log_path() -> None:
            current = state.get("last_log_path") or str(default_log_path())
            _copy_to_clipboard(str(current))
            _set_status(f"Copied log path: {current}", "ok")

        def _open_log_file() -> None:
            current = Path(state.get("last_log_path") or default_log_path())
            if not current.is_file():
                _set_status("Log file does not exist yet.", "warn")
                return
            # server.json is state: only open a .log file inside the gguf-run
            # config folder so a tampered state path cannot ShellExecute an exe.
            try:
                resolved = current.resolve()
                resolved.relative_to(default_log_path().parent.resolve())
            except (OSError, ValueError):
                _set_status(
                    "Refusing to open a log path outside the gguf-run config folder.", "warn"
                )
                return
            if resolved.suffix.lower() != ".log":
                _set_status("Refusing to open a non-.log path.", "warn")
                return
            try:
                _open_in_file_manager(resolved)
            except Exception as exc:
                _set_status(f"Could not open log file: {exc}", "error")

        win.protocol("WM_DELETE_WINDOW", _on_log_close)
        win.bind("<Escape>", lambda _e: _on_log_close())
        log_btns = tk.Frame(win, bg=BG_CARD, padx=12, pady=(0, 10))
        log_btns.pack(fill="x")
        _btn(log_btns, "Copy Log Path", _copy_log_path, kind="secondary").pack(side="left")
        _btn(log_btns, "Open Log File", _open_log_file, kind="secondary").pack(side="left", padx=(6, 0))
        _btn(log_btns, "Close", _on_log_close, kind="quiet").pack(side="right")
        _refresh_log()
        try:
            win.focus_set()
        except tk.TclError:
            pass

    def _browse_models_folder() -> None:
        if state["busy"] or state["closing"] or state["link_running"]:
            return
        picked = filedialog.askdirectory(title="Select folder containing GGUF models", parent=root)
        if not picked:
            return
        resolved = str(Path(picked).expanduser().resolve())
        # Append to the configured folders (like Settings '+' and downloads)
        # instead of silently replacing a multi-folder setup.
        merged_dirs = merge_models_dirs(state["cfg"].models_dirs, resolved)
        new_cfg = replace(state["cfg"], models_dirs=merged_dirs, setup_complete=True)
        try:
            save_config(new_cfg, path=config_path)
        except OSError as exc:
            _set_status(f"Could not save config: {exc}", "error")
            messagebox.showerror("Save Failed", str(exc), parent=root)
            return
        state["cfg"] = new_cfg
        search_var.set("")
        state["type_filter"] = "all"
        for key, btn in type_buttons.items():
            if key == "all":
                _style_button(btn, ACCENT_BG, ACCENT_HOVER, ACCENT_ACTIVE, fg="#ffffff")
            else:
                _style_button(btn, BG_INPUT, "#2b3149", BORDER, fg=FG_TEXT)
        _update_header_badges()
        _start_background_scan()

    def _prompt_first_run_folder(gen: int) -> None:
        if state["closing"] or state["scan_gen"] != gen or state["cfg"].models_dirs:
            return
        _set_status("No models folder set. Choose a folder containing GGUF files...", "warn")
        _browse_models_folder()

    def _start_background_scan() -> None:
        if state["closing"]:
            return
        if state["busy"] or state["link_running"]:
            # Remember the request: _set_busy(False) / link completion re-runs it
            # instead of silently dropping a Refresh or post-settings rescan.
            state["rescan_pending"] = True
            return
        if state.get("scan_inflight"):
            state["rescan_pending"] = True
            return
        state["scan_inflight"] = True
        state["rescan_pending"] = False
        state["scan_workers_left"] = 2
        state["scan_gen"] += 1
        gen = state["scan_gen"]
        c: AppConfig = state["cfg"]
        state["scanning"] = True
        state["hf_pending"] = False
        _set_status("Scanning GGUF models...", "info")
        if not state["models"]:
            _refresh_table()

        def _models_worker() -> None:
            dirs = [Path(d) for d in c.models_dirs]
            if not dirs:
                try:
                    suggested = suggest_model_dirs()
                except Exception:
                    suggested = []
                if suggested:
                    dirs = suggested

                    def _save_suggested() -> None:
                        if state["closing"] or state["scan_gen"] != gen or state["cfg"].models_dirs:
                            return
                        # Persist every suggested folder (deduplicated), not only
                        # the first, so a user with multiple model roots keeps them.
                        suggested_dirs = tuple(dict.fromkeys(str(p) for p in suggested))
                        new_cfg = replace(state["cfg"], models_dirs=suggested_dirs, setup_complete=True)
                        try:
                            save_config(new_cfg, path=config_path)
                        except OSError:
                            pass
                        state["cfg"] = new_cfg
                        _update_header_badges()

                    _ui_call(_save_suggested)
                else:
                    _ui_call(lambda: _prompt_first_run_folder(gen))
                    return
            try:
                local_models = discover_gguf_models(dirs)
            except Exception as exc:
                err_text = str(exc)

                def _scan_failed() -> None:
                    if state["scan_gen"] != gen:
                        return
                    state["scanning"] = False
                    _set_status(f"Scan failed: {err_text}", "error")
                    _update_empty_state(0)

                _ui_call(_scan_failed)
                return
            try:
                cached_models = enrich_models_with_hf(local_models, enabled=False)
            except Exception:
                cached_models = local_models
            will_hf = bool(c.hf_lookup and not no_hf and cached_models)

            def _apply_local() -> None:
                if state["scan_gen"] != gen:
                    return
                state["models"] = cached_models
                state["scanning"] = False
                state["hf_pending"] = will_hf
                _recompute_fits()
                if will_hf:
                    _set_status(f"Found {len(cached_models)} GGUF model(s). Checking Hugging Face metadata...", "info")
                else:
                    _set_status(f"Found {len(cached_models)} GGUF model(s).", "ok" if cached_models else "warn")

            _ui_call(_apply_local)
            if will_hf:
                def _progress(msg: str) -> None:
                    def _apply_progress() -> None:
                        if state["scan_gen"] == gen:
                            _set_status(msg, "info")

                    _ui_call(_apply_progress)

                try:
                    enriched = enrich_models_with_hf(cached_models, enabled=True, on_progress=_progress)
                except Exception:
                    enriched = cached_models

                def _apply_hf() -> None:
                    if state["scan_gen"] != gen:
                        return
                    state["models"] = enriched
                    state["hf_pending"] = False
                    _recompute_fits()
                    n = len(enriched)
                    _set_status(f"Ready -- {n} GGUF model(s).", "ok" if n else "warn")

                _ui_call(_apply_hf)

        def _hw_worker() -> None:
            try:
                lp = find_llama_server(c.llama_server_path)
                hw = detect_hardware(lp)
            except Exception:
                lp = None
                hw = HardwareInfo(0.0, 0.0, 0.0, 0.0)

            def _apply_hw() -> None:
                if state["scan_gen"] != gen:
                    return
                state["llama_path"] = lp
                state["hw"] = hw
                was_ready = state["hw_ready"]
                state["hw_ready"] = True
                _update_header_badges()
                _recompute_fits()
                if not state["scanning"] and not state["hf_pending"]:
                    if state["models"]:
                        _set_status(f"Ready -- {len(state['models'])} GGUF model(s).", "ok")
                    elif not was_ready:
                        _set_status("No GGUF models found. Use Browse Folder to choose a models folder.", "warn")

            _ui_call(_apply_hw)

        def _worker_finished() -> None:
            state["scan_workers_left"] = max(0, state["scan_workers_left"] - 1)
            if state["scan_workers_left"] > 0:
                return
            state["scan_inflight"] = False
            if state["rescan_pending"] and not state["closing"]:
                if state["busy"] or state["link_running"]:
                    return
                state["rescan_pending"] = False
                _start_background_scan()

        def _run_models() -> None:
            try:
                _models_worker()
            finally:
                _ui_call(_worker_finished)

        def _run_hw() -> None:
            try:
                _hw_worker()
            finally:
                _ui_call(_worker_finished)

        threading.Thread(target=_run_models, daemon=True).start()
        threading.Thread(target=_run_hw, daemon=True).start()
        _refresh_server_pill()

    def _link_opencode(
        ctx_override: Optional[int] = None,
        parent: Any = None,
        *,
        host_override: Optional[str] = None,
        port_override: Optional[int] = None,
        alias_override: Optional[str] = None,
    ) -> None:
        if state["link_running"] or state["busy"] or state["closing"]:
            return
        state["link_running"] = True
        c: AppConfig = state["cfg"]
        ctx = ctx_override if ctx_override is not None else _current_ctx()
        host = host_override if host_override is not None else c.default_host
        port = port_override if port_override is not None else c.default_port
        alias = alias_override if alias_override is not None else c.alias
        _sync_action_states()
        _set_status("Linking OpenCode / T3 reusable provider...", "info")
        try:
            root.configure(cursor="watch")
        except tk.TclError:
            pass

        def _worker() -> None:
            try:
                ok, msg = install_opencode_integration(
                    host=host,
                    port=port,
                    ctx=ctx,
                    alias=alias,
                )
            except Exception as exc:
                ok, msg = False, str(exc)

            def _done() -> None:
                state["link_running"] = False
                if not state["closing"]:
                    try:
                        root.configure(cursor="")
                    except tk.TclError:
                        pass
                _update_header_badges()
                _sync_action_states()
                _set_status(msg, "ok" if ok else "error")
                if not ok:
                    dlg_parent = parent if parent is not None and _widget_alive(parent) else root
                    messagebox.showerror("OpenCode / T3 Bridge", msg, parent=dlg_parent)
                # Drain a rescan requested while linking; _set_busy does the same
                # after launch/stop, but link completion does not go through it.
                if state.get("rescan_pending") and not state["busy"] and not state["closing"]:
                    state["rescan_pending"] = False
                    _start_background_scan()

            _ui_call(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def _launch_selected(_event: Any = None) -> None:
        if state["busy"] or state["closing"] or state["link_running"]:
            return
        meta = _get_selected_meta()
        if meta is None:
            _set_status("Select a model from the table first.", "warn")
            return
        if not state["hw_ready"]:
            _set_status("Still detecting hardware; try launching again in a moment.", "warn")
            return
        ctx, ctx_err = _ctx_state()
        if ctx_err:
            ctx_hint_label.configure(text=ctx_err, fg=RED)
            _set_status(ctx_err, "error")
            return
        ctx_hint_label.configure(text="")
        valid_gpu, gpu_override = parse_gpu_layers_text(gpu_var.get())
        if not valid_gpu:
            gpu_hint_label.configure(text="Auto or integer >= 0")
            _set_status("Invalid GPU layers. Use 'Auto' or a non-negative integer.", "error")
            return
        gpu_hint_label.configure(text="")
        lp: Optional[Path] = state["llama_path"]
        if lp is None:
            _set_status("llama-server not found. Set the binary path in Settings.", "error")
            messagebox.showerror(
                "llama-server not found",
                "Could not find llama-server. Install llama.cpp or LM Studio, or set the binary path in Settings.",
                parent=root,
            )
            return
        c: AppConfig = state["cfg"]
        if c.default_host not in ("127.0.0.1", "localhost", "::1", "[::1]"):
            if not messagebox.askyesno(
                "Non-loopback Bind",
                f"GGUF-Run is configured to bind to '{c.default_host}' (not loopback).\n"
                "The API has no authentication and will be reachable from your network.\n"
                "Start the server anyway?",
                parent=root,
            ):
                return
        if state["server_status"].get("running"):
            if not messagebox.askyesno(
                "Switch Model",
                f"A llama-server is already running on {c.default_host}:{c.default_port}.\n"
                f"Stop it and start '{meta.display_name}'?",
                parent=root,
            ):
                return
        ctx_var.set(format_ctx_short(ctx))
        fit = state["fit_by_path"].get(str(meta.path))
        if fit is None:
            fit = estimate_fit(
                meta, state["hw"], context_length=ctx, kv_cache_type=c.kv_cache_type
            )
        ngl = fit.recommended_gpu_layers if gpu_override is None else gpu_override
        use_fa = bool(flash_var.get())
        extra_args = tuple(c.extra_server_args)
        state["cancel_launch"] = False
        _set_busy(True, "launch")
        launch_btn.configure(text="Starting...")
        fa_text = ", flash-attn" if use_fa else ""
        _set_status(f"Starting '{meta.display_name}' (ctx={ctx}, ngl={ngl}{fa_text})...", "info")

        def _worker() -> None:
            try:
                stop_server(host=c.default_host, port=c.default_port, stop_all_llama_servers=False)
                handle = start_server(
                    lp,
                    meta.path,
                    meta.display_name,
                    ctx=ctx,
                    gpu_layers=ngl,
                    host=c.default_host,
                    port=c.default_port,
                    alias=c.alias,
                    flash_attn=use_fa,
                    kv_cache_type=c.kv_cache_type,
                    wait_ready_seconds=45.0,
                    extra_args=extra_args,
                )
                if state.get("cancel_launch"):
                    cancel_err = ""
                    try:
                        stop_server(host=c.default_host, port=c.default_port, stop_all_llama_servers=False)
                    except Exception as exc:
                        cancel_err = str(exc)

                    def _done_cancel() -> None:
                        if state["closing"]:
                            return
                        _apply_server_status(
                            {
                                "running": False,
                                "ready": False,
                                "health": "unreachable",
                                "host": c.default_host,
                                "port": c.default_port,
                            }
                        )
                        _set_busy(False)
                        launch_btn.configure(text="Launch Model")
                        msg = "Launch cancelled." if not cancel_err else f"Launch cancelled; stop warning: {cancel_err}"
                        _set_status(msg, "warn")
                        _refresh_server_pill()

                    _ui_call(_done_cancel)
                    return
                sync_msg = ""
                if c.sync_opencode:
                    try:
                        synced, smsg = sync_opencode_config(
                            meta.display_name,
                            ctx=ctx,
                            alias=c.alias,
                            host=c.default_host,
                            port=c.default_port,
                        )
                        if synced:
                            sync_msg = f"  |  {smsg}"
                    except Exception as exc:
                        sync_msg = f"  |  OpenCode sync error: {exc}"

                def _done_ok() -> None:
                    if state["closing"]:
                        return
                    latest_cfg = state["cfg"]
                    new_cfg = replace(
                        latest_cfg,
                        default_ctx=ctx,
                        last_model=str(meta.path),
                        flash_attn=use_fa,
                        setup_complete=True,
                    )
                    save_warn = ""
                    try:
                        save_config(new_cfg, path=config_path)
                    except OSError as exc:
                        save_warn = f"  |  config save failed: {exc}"
                    state["cfg"] = new_cfg
                    state["last_log_path"] = handle.log_path
                    _apply_server_status(
                        {
                            "running": True,
                            "ready": handle.ready,
                            "health": "ok" if handle.ready else "loading",
                            "host": handle.host,
                            "port": handle.port,
                            "model_name": handle.model_name,
                            "pid": handle.pid,
                            "log_path": handle.log_path,
                            "alias": handle.alias,
                            "ctx": handle.ctx,
                            "gpu_layers": handle.gpu_layers,
                            "model_path": handle.model_path,
                        }
                    )
                    _set_busy(False)
                    launch_btn.configure(text="Launch Model")
                    _refresh_table()
                    tag = "Ready" if handle.ready else "Loading"
                    kind = "ok" if handle.ready else "info"
                    _set_status(
                        f"{tag}: http://{format_url_host(handle.host)}:{handle.port}/v1  (model '{handle.alias}', PID {handle.pid}){sync_msg}{save_warn}",
                        kind,
                    )

                _ui_call(_done_ok)
            except Exception as exc:
                err_text = str(exc)

                def _done_err() -> None:
                    if state["closing"]:
                        return
                    _apply_server_status(
                        {
                            "running": False,
                            "ready": False,
                            "health": "unreachable",
                            "host": c.default_host,
                            "port": c.default_port,
                        }
                    )
                    _set_busy(False)
                    launch_btn.configure(text="Launch Model")
                    lines = err_text.splitlines()
                    first = lines[0] if lines else "Unknown error"
                    _set_status(f"Launch failed: {first}", "error")
                    messagebox.showerror("Launch Failed", err_text, parent=root)
                    _refresh_server_pill()

                _ui_call(_done_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _stop_running(stop_all: bool = False) -> None:
        if state["closing"]:
            return
        if state["busy"]:
            if state.get("busy_kind") == "launch" and not stop_all:
                state["cancel_launch"] = True
                _set_status("Cancelling launch; stopping llama-server...", "warn")
            return
        c: AppConfig = state["cfg"]
        _set_busy(True, "stop")
        _set_status(
            "Stopping all llama-server processes..." if stop_all else "Stopping tracked llama-server...",
            "info",
        )

        def _worker() -> None:
            try:
                stopped = stop_server(
                    host=c.default_host,
                    port=c.default_port,
                    stop_all_llama_servers=stop_all,
                )
                err_text = None
            except Exception as exc:
                stopped = []
                err_text = str(exc)

            def _done() -> None:
                if err_text:
                    _set_busy(False)
                    _set_status(f"Stop failed: {err_text}", "error")
                    _refresh_server_pill()
                    return
                if stopped or stop_all:
                    _apply_server_status(
                        {
                            "running": False,
                            "ready": False,
                            "health": "unreachable",
                            "host": c.default_host,
                            "port": c.default_port,
                        }
                    )
                _set_busy(False)
                if stopped:
                    _set_status(f"Stopped llama-server (PID {', '.join(str(p) for p in stopped)}).", "ok")
                elif stop_all:
                    _set_status("Stopped any running llama-server processes.", "ok")
                else:
                    _set_status("No tracked llama-server running.", "warn")
                _refresh_server_pill()
                if not stopped and not stop_all and state["server_status"].get("running"):
                    if messagebox.askyesno(
                        "Stop Server",
                        "No tracked llama-server was stopped, but a server is responding.\n"
                        "Stop ALL llama-server processes on this machine?",
                        parent=root,
                        default=messagebox.NO,
                    ):
                        _stop_running(True)

            _ui_call(_done)

        threading.Thread(target=_worker, daemon=True).start()

    def _open_download_dialog() -> None:
        if state["busy"] or state["closing"] or state["link_running"]:
            return
        existing_win = state.get("download_win")
        if existing_win is not None and _widget_alive(existing_win):
            try:
                existing_win.deiconify()
                existing_win.lift()
                existing_win.focus_set()
            except tk.TclError:
                pass
            return
        c: AppConfig = state["cfg"]
        win = tk.Toplevel(root)
        win.title("Download GGUF from Hugging Face")
        win.configure(bg=BG_CARD)
        win.geometry(f"{int(760 * dpi)}x{int(560 * dpi)}")
        win.minsize(int(640 * dpi), int(480 * dpi))
        win.transient(root)
        state["download_win"] = win

        def _close_download() -> None:
            if state.get("download_running"):
                _set_status("Download in progress; wait for it to finish.", "warn")
                return
            state["download_win"] = None
            _prune_button_colors()
            try:
                win.destroy()
            except tk.TclError:
                pass

        win.protocol("WM_DELETE_WINDOW", _close_download)
        win.bind("<Escape>", lambda _e: _close_download())

        frame = tk.Frame(win, bg=BG_CARD, padx=16, pady=14)
        frame.pack(fill="both", expand=True)
        tk.Label(frame, text="Hugging Face GGUF Download", bg=BG_CARD, fg=FG_TEXT, font=title_font, anchor="w").pack(fill="x")
        tk.Label(
            frame,
            text="Search for a GGUF repo or paste an owner/repo id or huggingface.co URL.",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=meta_font,
            anchor="w",
        ).pack(fill="x", pady=(2, 8))

        repo_var = tk.StringVar(value="")
        query_var = tk.StringVar(value="")
        dest_var = tk.StringVar(value=c.models_dirs[0] if c.models_dirs else "")
        files_holder: list[HfFile] = []
        repos_holder: list[str] = []
        # Monotonic generations + in-flight flags: a slow earlier search/list can
        # never append duplicate entries into a list a newer request cleared.
        repos_gen = [0]
        files_gen = [0]
        search_busy = [False]
        fetch_busy = [False]
        search_btn: Optional[tk.Button] = None
        fetch_btn: Optional[tk.Button] = None
        download_buttons: list[tk.Button] = []
        # The repo that produced files_holder; a download must target this repo.
        fetched_repo: list[Optional[str]] = [None]

        def _set_download_buttons() -> None:
            locked = bool(state.get("download_running"))
            for btn in download_buttons:
                try:
                    btn.configure(state="disabled" if locked else "normal")
                except tk.TclError:
                    pass

        def _set_lookup_buttons() -> None:
            if search_btn is not None:
                try:
                    search_btn.configure(state="disabled" if search_busy[0] else "normal")
                except tk.TclError:
                    pass
            if fetch_btn is not None:
                try:
                    fetch_btn.configure(state="disabled" if fetch_busy[0] else "normal")
                except tk.TclError:
                    pass

        def _entry(parent: Any, var: tk.StringVar, width: int = 40) -> tk.Entry:
            return tk.Entry(
                parent,
                textvariable=var,
                bg=BG_INPUT,
                fg=FG_TEXT,
                insertbackground=FG_TEXT,
                relief="flat",
                font=body_font if width > 30 else meta_font,
                width=width,
                highlightthickness=1,
                highlightbackground=BORDER,
                highlightcolor=ACCENT,
            )

        row1 = tk.Frame(frame, bg=BG_CARD)
        row1.pack(fill="x", pady=3)
        tk.Label(row1, text="Repo", bg=BG_CARD, fg=FG_MUTED, font=meta_font, width=8, anchor="w").pack(side="left")
        repo_entry = _entry(row1, repo_var, width=42)
        repo_entry.pack(side="left", fill="x", expand=True, ipady=4)

        row_dest = tk.Frame(frame, bg=BG_CARD)
        row_dest.pack(fill="x", pady=3)
        tk.Label(row_dest, text="Save to", bg=BG_CARD, fg=FG_MUTED, font=meta_font, width=8, anchor="w").pack(side="left")
        _entry(row_dest, dest_var, width=42).pack(side="left", fill="x", expand=True, ipady=4)
        def _pick_download_dest() -> None:
            picked = filedialog.askdirectory(title="Select download destination folder", parent=win)
            if picked:
                dest_var.set(str(Path(picked).expanduser().resolve()))

        _btn(row_dest, "Browse", _pick_download_dest, kind="secondary").pack(side="left", padx=(6, 0))

        row_search = tk.Frame(frame, bg=BG_CARD)
        row_search.pack(fill="x", pady=(8, 3))
        tk.Label(row_search, text="Search", bg=BG_CARD, fg=FG_MUTED, font=meta_font, width=8, anchor="w").pack(side="left")
        search_hf_entry = _entry(row_search, query_var, width=20)
        search_hf_entry.pack(side="left", fill="x", expand=True, ipady=4)

        repos_list = tk.Listbox(
            frame,
            bg=BG_ROOT,
            fg=FG_TEXT,
            selectbackground=BG_SELECT,
            selectforeground=FG_TEXT,
            relief="flat",
            height=4,
            font=meta_font,
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        repos_list.pack(fill="x", pady=(4, 8))

        files_header = tk.Frame(frame, bg=BG_CARD)
        files_header.pack(fill="x")
        files_label = tk.Label(files_header, text="GGUF files", bg=BG_CARD, fg=FG_MUTED, font=meta_font, anchor="w")
        files_label.pack(side="left")
        progress_var = tk.StringVar(value="")
        progress_label = tk.Label(files_header, textvariable=progress_var, bg=BG_CARD, fg=FG_MUTED, font=small_font, anchor="e")
        progress_label.pack(side="right")

        files_box = tk.Frame(frame, bg=BG_CARD)
        files_box.pack(fill="both", expand=True, pady=(4, 6))
        files_list = tk.Listbox(
            files_box,
            bg=BG_ROOT,
            fg=FG_TEXT,
            selectbackground=BG_SELECT,
            selectforeground=FG_TEXT,
            relief="flat",
            font=meta_font,
            selectmode="extended",
            highlightthickness=1,
            highlightbackground=BORDER,
        )
        files_scroll = ttk.Scrollbar(files_box, orient="vertical", command=files_list.yview)
        files_list.configure(yscrollcommand=files_scroll.set)
        files_list.pack(side="left", fill="both", expand=True)
        files_scroll.pack(side="right", fill="y")

        def _set_progress(text: str, kind: str = "muted") -> None:
            colors = {"muted": FG_MUTED, "info": CYAN, "ok": GREEN_SOFT, "warn": YELLOW, "error": RED}
            progress_var.set(text)
            progress_label.configure(fg=colors.get(kind, FG_MUTED))

        def _do_search() -> None:
            if search_busy[0]:
                return
            query = query_var.get().strip()
            if not query:
                _set_progress("Type a search query first.", "warn")
                return
            repos_gen[0] += 1
            request_gen = repos_gen[0]
            search_busy[0] = True
            _set_lookup_buttons()
            _set_progress("Searching Hugging Face...", "info")
            repos_list.delete(0, "end")
            repos_holder.clear()

            def _worker() -> None:
                try:
                    found = search_hf_gguf_models(query)
                except Exception as exc:
                    found = []
                    err = str(exc)
                else:
                    err = ""

                def _apply() -> None:
                    if repos_gen[0] != request_gen:
                        return
                    search_busy[0] = False
                    if state.get("download_win") is not win:
                        return
                    _set_lookup_buttons()
                    if err:
                        _set_progress(f"Search failed: {err}", "error")
                        return
                    repos_holder.extend(found)
                    for repo in found:
                        repos_list.insert("end", repo)
                    _set_progress(
                        f"{len(found)} repo(s) found. Click one, then Fetch Files." if found else "No GGUF repos found.",
                        "ok" if found else "warn",
                    )

                _ui_call(_apply)

            threading.Thread(target=_worker, daemon=True).start()

        def _clear_file_list() -> None:
            fetched_repo[0] = None
            files_holder.clear()
            files_list.delete(0, "end")
            files_label.configure(text="GGUF files")

        def _on_repo_changed(*_args: Any) -> None:
            raw = repo_var.get().strip()
            try:
                current = parse_repo_id(raw) if raw else None
            except ValueError:
                current = None
            if current != fetched_repo[0]:
                _clear_file_list()

        def _pick_repo(_event: Any = None) -> None:
            sel = repos_list.curselection()
            if sel and 0 <= sel[0] < len(repos_holder):
                repo_var.set(repos_holder[sel[0]])

        def _refresh_files() -> None:
            if fetch_busy[0]:
                return
            raw_repo = repo_var.get().strip()
            if not raw_repo:
                _set_progress("Enter a repo id first.", "warn")
                return
            try:
                repo = parse_repo_id(raw_repo)
            except ValueError as exc:
                _set_progress(str(exc), "error")
                return
            files_gen[0] += 1
            request_gen = files_gen[0]
            fetch_busy[0] = True
            _set_lookup_buttons()
            _set_progress(f"Fetching file list for {repo}...", "info")
            _clear_file_list()
            files_label.configure(text=f"GGUF files ({repo})")

            def _worker() -> None:
                try:
                    found = list_repo_gguf_files(repo)
                except Exception as exc:
                    found = []
                    err = str(exc)
                else:
                    err = ""

                def _apply() -> None:
                    if files_gen[0] != request_gen:
                        return
                    fetch_busy[0] = False
                    if state.get("download_win") is not win:
                        return
                    _set_lookup_buttons()
                    if err:
                        _set_progress(f"Could not list files: {err}", "error")
                        return
                    fetched_repo[0] = repo
                    files_holder.extend(found)
                    for f in found:
                        size = f"{f.size_gb:.2f} GB" if f.size_gb is not None else "? GB"
                        files_list.insert("end", f"{f.name}   ({size})")
                    if found:
                        files_list.selection_set(0)
                        _set_progress(f"{len(found)} GGUF file(s). Select one or more, then Download.", "ok")
                    else:
                        _set_progress("No .gguf files found in that repo.", "warn")

                _ui_call(_apply)

            threading.Thread(target=_worker, daemon=True).start()

        def _download_selected(all_files: bool = False) -> None:
            if state.get("download_running"):
                return
            if not files_holder:
                _set_progress("Fetch files first.", "warn")
                return
            raw_repo = repo_var.get().strip()
            try:
                repo = parse_repo_id(raw_repo)
            except ValueError as exc:
                _set_progress(str(exc), "error")
                return
            if fetched_repo[0] != repo:
                _set_progress("Fetch files for this repo first (the file list belongs to another repo).", "warn")
                return
            dest_text = dest_var.get().strip()
            if not dest_text:
                _set_progress("Choose a destination folder.", "warn")
                return
            dest_dir = Path(dest_text).expanduser()
            if all_files:
                chosen = list(files_holder)
            else:
                indices = list(files_list.curselection()) or [0]
                chosen = [files_holder[i] for i in indices if 0 <= i < len(files_holder)]
            if not chosen:
                _set_progress("Select at least one file.", "warn")
                return
            state["download_running"] = True
            state["cancel_download"] = False
            _sync_action_states()
            _set_download_buttons()
            _set_progress(f"Downloading {len(chosen)} file(s) to {dest_dir}...", "info")

            def _worker() -> None:
                saved: list[Path] = []
                err_text = ""
                cancelled = False
                try:
                    for idx, f in enumerate(chosen, start=1):
                        if state.get("cancel_download"):
                            raise DownloadCancelled("cancelled before start")
                        last_pct = -1
                        last_bytes = 0

                        def _progress(dl: int, total: Optional[int]) -> None:
                            nonlocal last_pct, last_bytes
                            if state.get("cancel_download"):
                                raise DownloadCancelled("cancelled during transfer")
                            if total and total > 0:
                                pct = int(dl * 100 / total)
                                if pct >= last_pct + 2 or dl == total:
                                    last_pct = pct

                                    def _upd(text: str = f"[{idx}/{len(chosen)}] {f.name}: {pct}%") -> None:
                                        if state.get("download_win") is win:
                                            _set_progress(text, "info")

                                    _ui_call(_upd)
                            elif dl - last_bytes >= 64 * 1024 * 1024:
                                last_bytes = dl
                                text = f"[{idx}/{len(chosen)}] {f.name}: {dl / (1024 ** 3):.2f} GB"

                                def _upd(text: str = text) -> None:
                                    if state.get("download_win") is win:
                                        _set_progress(text, "info")

                                _ui_call(_upd)

                        saved.append(
                            download_hf_gguf_file(
                                repo,
                                f.name,
                                dest_dir,
                                progress=_progress,
                                expected_size=f.size_bytes,
                                expected_sha256=f.sha256,
                                cancel=lambda: bool(state.get("cancel_download")),
                            )
                        )
                except DownloadCancelled:
                    cancelled = True
                except Exception as exc:
                    err_text = str(exc)
                state["download_running"] = False

                def _done() -> None:
                    state["download_running"] = False
                    state["cancel_download"] = False
                    _sync_action_states()
                    _set_download_buttons()
                    resolved_dest = str(dest_dir.expanduser().resolve())
                    if saved:
                        # Even a cancelled/partially failed batch delivered files:
                        # register the folder in memory and persist best-effort so
                        # the downloaded models appear in the next scan.
                        current_cfg = state["cfg"]
                        if resolved_dest not in current_cfg.models_dirs:
                            new_cfg = replace(
                                current_cfg,
                                models_dirs=merge_models_dirs(current_cfg.models_dirs, resolved_dest),
                                setup_complete=True,
                            )
                            state["cfg"] = new_cfg
                            try:
                                save_config(new_cfg, path=config_path)
                                _update_header_badges()
                            except OSError as exc:
                                _set_status(f"Downloaded, but could not save models folder: {exc}", "warn")
                        dest_var.set(resolved_dest)
                        if state.get("download_win") is win:
                            _start_background_scan()
                    if cancelled:
                        _set_progress(f"Download cancelled ({len(saved)} file(s) completed).", "warn")
                        _set_status("Download cancelled; partial files kept for resume.", "warn")
                        if _widget_alive(win):
                            messagebox.showinfo(
                                "Download Cancelled",
                                "Download cancelled. Partial files are kept so the next download resumes.",
                                parent=win,
                            )
                        return
                    if err_text:
                        saved_note = f" ({len(saved)} file(s) completed first)" if saved else ""
                        _set_progress(f"Download failed{saved_note}: {err_text}", "error")
                        messagebox.showerror(
                            "Download Failed",
                            f"{err_text}{saved_note}",
                            parent=win if _widget_alive(win) else root,
                        )
                        return
                    _set_progress(f"Downloaded {len(saved)} file(s) to {dest_dir}.", "ok")
                    _set_status(f"Downloaded {len(saved)} GGUF file(s) to {resolved_dest}.", "ok")

                _ui_call(_done)

            threading.Thread(target=_worker, daemon=True).start()

        actions = tk.Frame(frame, bg=BG_CARD)
        actions.pack(fill="x", pady=(4, 0))
        search_btn = _btn(actions, "Search", _do_search, kind="secondary")
        search_btn.pack(side="left")
        fetch_btn = _btn(actions, "Fetch Files", _refresh_files, kind="secondary")
        fetch_btn.pack(side="left", padx=(6, 0))
        download_sel_btn = _btn(actions, "Download Selected", lambda: _download_selected(False), kind="primary")
        download_sel_btn.pack(side="left", padx=(12, 0))
        download_all_btn = _btn(actions, "Download All", lambda: _download_selected(True), kind="secondary")
        download_all_btn.pack(side="left", padx=(6, 0))
        download_buttons.extend([download_sel_btn, download_all_btn])
        _btn(actions, "Close", _close_download, kind="quiet").pack(side="right")

        search_hf_entry.bind("<Return>", lambda _e: _do_search())
        repo_entry.bind("<Return>", lambda _e: _refresh_files())
        repos_list.bind("<<ListboxSelect>>", _pick_repo)
        repos_list.bind("<Double-1>", lambda _e: (_pick_repo(), _refresh_files()))
        repo_var.trace_add("write", _on_repo_changed)
        try:
            repo_entry.focus_set()
        except tk.TclError:
            pass

    def _open_settings_dialog() -> None:
        if state["busy"] or state["closing"] or state["link_running"]:
            return
        existing_win = state.get("settings_win")
        if existing_win is not None and _widget_alive(existing_win):
            try:
                existing_win.deiconify()
                existing_win.lift()
                existing_win.focus_set()
            except tk.TclError:
                pass
            return
        c: AppConfig = state["cfg"]
        win = tk.Toplevel(root)
        win.title("GGUF-Run Settings")
        win.configure(bg=BG_CARD)
        win.geometry(f"{int(640 * dpi)}x{int(560 * dpi)}")
        win.minsize(int(540 * dpi), int(480 * dpi))
        win.transient(root)
        state["settings_win"] = win

        initial_values: list[tuple[Any, ...]] = []

        def _settings_snapshot() -> tuple[Any, ...]:
            return (
                dirs_var.get(),
                exe_var.get(),
                dctx_var.get(),
                host_var.get(),
                port_var.get(),
                alias_var.get(),
                extra_var.get(),
                kv_var.get(),
                bool(oc_var.get()),
                bool(hf_var.get()),
            )

        def _close_settings(*, force: bool = False) -> None:
            if not force and initial_values and _settings_snapshot() != initial_values[0]:
                if not messagebox.askyesno(
                    "Discard Changes",
                    "Discard unsaved settings changes?",
                    parent=win,
                ):
                    return
            _prune_button_colors()
            state["settings_win"] = None
            try:
                win.destroy()
            except tk.TclError:
                pass

        win.protocol("WM_DELETE_WINDOW", _close_settings)
        win.bind("<Escape>", lambda _e: _close_settings())
        win.bind("<Control-s>", lambda _e: _save_and_close())

        frame = tk.Frame(win, bg=BG_CARD, padx=18, pady=16)
        frame.pack(fill="both", expand=True)
        tk.Label(frame, text="Settings", bg=BG_CARD, fg=FG_TEXT, font=(base_family, 13, "bold"), anchor="w").pack(fill="x")
        tk.Label(
            frame,
            text=f"Config: {config_path or 'default'}",
            bg=BG_CARD,
            fg=FG_DIM,
            font=small_font,
            anchor="w",
        ).pack(fill="x", pady=(2, 10))
        fields_frame = tk.Frame(frame, bg=BG_CARD)
        fields_frame.pack(fill="both", expand=True)

        dirs_var = tk.StringVar(value="; ".join(c.models_dirs))
        exe_var = tk.StringVar(value=c.llama_server_path or "")
        dctx_var = tk.StringVar(value=str(c.default_ctx))
        host_var = tk.StringVar(value=c.default_host)
        port_var = tk.StringVar(value=str(c.default_port))
        alias_var = tk.StringVar(value=c.alias)
        extra_var = tk.StringVar(
            value=" ".join(f'"{arg}"' if " " in arg else arg for arg in c.extra_server_args)
        )
        oc_var = tk.BooleanVar(value=c.sync_opencode)
        hf_var = tk.BooleanVar(value=c.hf_lookup)
        kv_var = tk.StringVar(value=c.kv_cache_type)
        initial_values.append(_settings_snapshot())

        def _row(label: str, var: tk.StringVar, browse_cmd: Any = None) -> None:
            row = tk.Frame(fields_frame, bg=BG_CARD)
            row.pack(fill="x", pady=4)
            tk.Label(row, text=label, bg=BG_CARD, fg=FG_MUTED, width=18, anchor="w", font=meta_font).pack(side="left")
            entry = tk.Entry(
                row,
                textvariable=var,
                bg=BG_INPUT,
                fg=FG_TEXT,
                insertbackground=FG_TEXT,
                relief="flat",
                font=meta_font,
                highlightthickness=1,
                highlightbackground=BORDER,
                highlightcolor=ACCENT,
            )
            entry.pack(side="left", fill="x", expand=True, ipady=4)
            if browse_cmd is not None:
                _btn(row, "...", browse_cmd, kind="secondary", padx=8, pady=2).pack(side="left", padx=(6, 0))

        _row("Models folder(s)", dirs_var, lambda: _pick_dir_into(dirs_var, win))
        _row("llama-server (auto)", exe_var, lambda: _pick_file_into(exe_var, win))
        _row("Default context", dctx_var)
        _row("Bind host", host_var)
        _row("Bind port", port_var)
        _row("Model alias", alias_var)
        _row("KV cache (f16/q8_0/q4_0)", kv_var)
        _row("Extra server args", extra_var)
        tk.Label(
            fields_frame,
            text="Separate folders with ';'. Extra args example: --parallel 2",
            bg=BG_CARD,
            fg=FG_DIM,
            font=small_font,
            anchor="w",
        ).pack(fill="x", pady=(0, 6))

        checks = tk.Frame(fields_frame, bg=BG_CARD)
        checks.pack(fill="x", pady=(4, 2))
        for text, var in (
            ("Auto-sync OpenCode / T3 Code on launch", oc_var),
            ("Look up model types on Hugging Face (cached)", hf_var),
        ):
            tk.Checkbutton(
                checks,
                text=text,
                variable=var,
                bg=BG_CARD,
                fg=FG_TEXT,
                selectcolor=BG_INPUT,
                activebackground=BG_CARD,
                activeforeground=FG_TEXT,
                highlightthickness=1,
                highlightbackground=BG_CARD,
                highlightcolor=ACCENT,
                takefocus=1,
                cursor="hand2",
                font=meta_font,
            ).pack(anchor="w", pady=1)

        def _clear_hf_cache() -> None:
            p = default_hf_cache_path()
            try:
                if p.is_file():
                    p.unlink()
                _set_status("Cleared Hugging Face cache.", "ok")
            except OSError as exc:
                messagebox.showerror("Error", str(exc), parent=win)

        def _collect_settings() -> Optional[AppConfig]:
            parsed_ctx = parse_ctx_text(dctx_var.get())
            if parsed_ctx is None:
                messagebox.showerror(
                    "Invalid Context",
                    f"Context must be 512-{MAX_CONTEXT_TOKENS} (e.g. 16384 or 32k).",
                    parent=win,
                )
                return None
            port_value = parse_port_value(port_var.get())
            if port_value is None:
                messagebox.showerror("Invalid Port", "Port must be 1-65535.", parent=win)
                return None
            host_value = normalize_bind_host(host_var.get())
            if host_value is None:
                messagebox.showerror(
                    "Invalid Host",
                    "Host must be a hostname/IPv4 or IPv6 such as ::1 (brackets are accepted).",
                    parent=win,
                )
                return None
            alias_text = alias_var.get().strip() or "local-model"
            alias_value = validate_alias(alias_text)
            if alias_value is None:
                messagebox.showerror(
                    "Invalid Alias",
                    "Model alias may only contain letters, digits, '.', '_' and '-'.",
                    parent=win,
                )
                return None
            kv_text = kv_var.get().strip() or "f16"
            kv_value = parse_kv_cache_type(kv_text)
            if kv_value is None:
                messagebox.showerror(
                    "Invalid KV Cache",
                    "KV cache type must be f16, q8_0 or q4_0 (q8_0/q4_0 reduce KV memory).",
                    parent=win,
                )
                return None
            dirs_list: list[str] = []
            for raw_dir in dirs_var.get().split(";"):
                cleaned = raw_dir.strip().strip('"')
                if not cleaned:
                    continue
                candidate = Path(cleaned).expanduser()
                if not candidate.is_dir():
                    messagebox.showerror("Invalid Models Folder", f"Folder not found:\n{candidate}", parent=win)
                    return None
                dirs_list.append(str(candidate.resolve()))
            exe_text = exe_var.get().strip().strip('"') or None
            if exe_text is not None and not Path(exe_text).expanduser().is_file():
                messagebox.showerror("Invalid llama-server", f"File not found:\n{exe_text}", parent=win)
                return None
            extra_parts, extra_err = parse_extra_args_text(extra_var.get())
            if extra_parts is None:
                messagebox.showerror("Invalid Extra Args", extra_err or "Check quoting in extra server args.", parent=win)
                return None
            reserved_flag = find_reserved_extra_arg(extra_parts)
            if reserved_flag is not None:
                messagebox.showerror(
                    "Invalid Extra Args",
                    f"'{reserved_flag}' is managed by GGUF-Run (model, ctx, gpu layers, alias, host, port, flash-attn)\n"
                    "and cannot be passed in extra server args.",
                    parent=win,
                )
                return None
            return replace(
                state["cfg"],
                models_dirs=tuple(dict.fromkeys(dirs_list)),
                llama_server_path=str(Path(exe_text).expanduser().resolve()) if exe_text else None,
                default_ctx=parsed_ctx,
                default_host=host_value,
                default_port=port_value,
                alias=alias_value,
                sync_opencode=bool(oc_var.get()),
                hf_lookup=bool(hf_var.get()),
                kv_cache_type=kv_value,
                setup_complete=bool(dirs_list),
                extra_server_args=tuple(extra_parts),
            )

        def _persist_settings() -> Optional[AppConfig]:
            new_cfg = _collect_settings()
            if new_cfg is None:
                return None
            try:
                save_config(new_cfg, path=config_path)
            except OSError as exc:
                messagebox.showerror("Save Failed", str(exc), parent=win)
                return None
            state["cfg"] = new_cfg
            ctx_var.set(format_ctx_short(new_cfg.default_ctx))
            ctx_hint_label.configure(text="")
            if initial_values:
                initial_values[0] = _settings_snapshot()
            _recompute_fits()
            return new_cfg

        def _link_from_settings() -> None:
            # Persist the dialog values first so config.json and opencode.json
            # cannot disagree after a cancelled dialog.
            new_cfg = _persist_settings()
            if new_cfg is None:
                return
            _link_opencode(
                new_cfg.default_ctx,
                parent=win,
                host_override=new_cfg.default_host,
                port_override=new_cfg.default_port,
                alias_override=new_cfg.alias,
            )

        def _save_and_close() -> None:
            new_cfg = _persist_settings()
            if new_cfg is None:
                return
            _close_settings(force=True)
            _update_header_badges()
            _start_background_scan()

        btns = tk.Frame(frame, bg=BG_CARD)
        btns.pack(fill="x", pady=(12, 0))
        _btn(btns, "Clear HF Cache", _clear_hf_cache, kind="secondary").pack(side="left")
        _btn(btns, "Link OpenCode / T3", _link_from_settings, kind="secondary").pack(side="left", padx=(6, 0))
        _btn(btns, "Save", _save_and_close, kind="primary").pack(side="right")
        _btn(btns, "Cancel", _close_settings, kind="quiet").pack(side="right", padx=(0, 6))
        tk.Label(
            frame,
            text="Esc Cancel  |  Ctrl+S Save",
            bg=BG_CARD,
            fg=FG_DIM,
            font=small_font,
            anchor="e",
        ).pack(fill="x", pady=(6, 0))

    def _pick_dir_into(var: tk.StringVar, parent: tk.Toplevel) -> None:
        picked = filedialog.askdirectory(title="Select GGUF models folder", parent=parent)
        if not picked:
            return
        resolved = str(Path(picked).expanduser().resolve())
        existing = [part.strip().strip('"') for part in var.get().split(";") if part.strip().strip('"')]
        merged = list(dict.fromkeys(existing + [resolved]))
        var.set("; ".join(merged))

    def _pick_file_into(var: tk.StringVar, parent: tk.Toplevel) -> None:
        picked = filedialog.askopenfilename(title="Select llama-server executable", parent=parent)
        if picked:
            var.set(str(Path(picked).expanduser().resolve()))

    def _debounce_search() -> None:
        aid = state.get("search_after_id")
        if aid is not None:
            try:
                root.after_cancel(aid)
            except tk.TclError:
                pass

        def _flush() -> None:
            state["search_after_id"] = None
            if _alive():
                _refresh_table()

        state["search_after_id"] = root.after(120, _flush)

    def _poll_status_tick() -> None:
        if state["closing"] or not _alive():
            return
        _refresh_server_pill()
        try:
            state["status_poll_id"] = root.after(2500, _poll_status_tick)
        except tk.TclError:
            pass

    def _focus_search(_event: Any = None) -> str:
        search_entry.focus_set()
        search_entry.select_range(0, "end")
        return "break"

    def _clear_search(_event: Any = None) -> str:
        search_var.set("")
        return "break"

    def _launch_from_search(_event: Any = None) -> str:
        aid = state.get("search_after_id")
        if aid is not None:
            try:
                root.after_cancel(aid)
            except tk.TclError:
                pass
            state["search_after_id"] = None
        # Flush any pending text-filter refresh before launching, so Enter acts
        # on the filtered list the user is looking at.
        _refresh_table()
        _launch_selected()
        return "break"

    def _on_tree_double_click(event: Any) -> None:
        try:
            row_id = tree.identify_row(event.y)
        except Exception:
            row_id = ""
        if row_id:
            _launch_selected()

    def _prune_button_colors() -> None:
        for widget in [w for w in list(button_colors) if not _widget_alive(w)]:
            button_colors.pop(widget, None)

    def _on_close() -> None:
        if state["closing"]:
            return
        warnings: list[str] = []
        if state["busy"]:
            if state.get("busy_kind") == "launch":
                warnings.append(
                    "A model launch is in progress; the llama-server it starts is detached "
                    "and may keep running after GGUF-Run quits."
                )
            else:
                warnings.append("A server operation is in progress.")
        if state.get("link_running"):
            warnings.append("An OpenCode / T3 link is in progress.")
        if state.get("download_running"):
            warnings.append("A download is in progress; partial files are kept for resume.")
        if warnings and not messagebox.askyesno(
            "Quit GGUF-Run",
            "\n".join(warnings) + "\n\nQuit anyway?",
            parent=root,
        ):
            return
        if state["busy"] and state.get("busy_kind") == "launch":
            state["cancel_launch"] = True
        if state.get("download_running"):
            state["cancel_download"] = True
        state["closing"] = True
        try:
            geom = root.winfo_geometry()
            if geom and geom != "1x1+0+0":
                new_cfg = replace(state["cfg"], window_geometry=geom)
                try:
                    save_config(new_cfg, path=config_path)
                except OSError:
                    pass
                state["cfg"] = new_cfg
        except tk.TclError:
            pass
        for key in ("status_poll_id", "search_after_id", "log_after_id", "ui_poll_id"):
            aid = state.get(key)
            if aid is not None:
                try:
                    root.after_cancel(aid)
                except tk.TclError:
                    pass
                state[key] = None
        log_win = state.get("log_window")
        state["log_window"] = None
        if log_win is not None:
            try:
                log_win.destroy()
            except tk.TclError:
                pass
        settings_win = state.get("settings_win")
        state["settings_win"] = None
        if settings_win is not None:
            try:
                settings_win.destroy()
            except tk.TclError:
                pass
        download_win = state.get("download_win")
        state["download_win"] = None
        if download_win is not None:
            try:
                download_win.destroy()
            except tk.TclError:
                pass
        _prune_button_colors()
        try:
            root.destroy()
        except tk.TclError:
            pass

    search_var.trace_add("write", lambda *_a: _debounce_search())
    ctx_entry.bind("<Return>", lambda _e: _commit_ctx())
    ctx_entry.bind("<FocusOut>", lambda _e: _commit_ctx())
    gpu_entry.bind("<Return>", lambda _e: _commit_gpu_layers())
    gpu_entry.bind("<FocusOut>", lambda _e: _commit_gpu_layers())
    tree.bind("<<TreeviewSelect>>", _on_select)
    tree.bind("<Double-1>", _on_tree_double_click)
    tree.bind("<Return>", lambda _e: _launch_selected())
    search_entry.bind("<Escape>", _clear_search)
    search_entry.bind("<Return>", _launch_from_search)
    root.bind("<Control-f>", _focus_search)
    root.bind("<F5>", lambda _e: _start_background_scan() if not state["busy"] else None)
    root.bind("<Control-r>", lambda _e: _start_background_scan() if not state["busy"] else None)
    root.protocol("WM_DELETE_WINDOW", _on_close)

    def _post_init() -> None:
        if not _alive():
            return
        # Schedule the polling loops first: even if a widget/status init step
        # raises, the UI queue and status poll must keep draining.
        try:
            state["status_poll_id"] = root.after(2500, _poll_status_tick)
        except tk.TclError:
            pass
        try:
            state["ui_poll_id"] = root.after(30, _drain_ui_queue)
        except tk.TclError:
            pass
        try:
            _update_header_badges()
            _sync_action_states()
            _refresh_server_pill()
            _start_background_scan()
            search_entry.focus_set()
        except Exception:
            logging.getLogger(__name__).exception("GUI initialization step failed")

    root.after(10, _post_init)
    root.mainloop()
    return 0
