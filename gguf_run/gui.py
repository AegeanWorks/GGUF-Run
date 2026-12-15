"""Instant-launch dark-mode native desktop GUI for GGUF-Run (stdlib tkinter/ttk)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import threading
from typing import Any, Optional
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
from gguf_run.hf_lookup import default_hf_cache_path, enrich_models_with_hf
from gguf_run.server import get_server_status, start_server, stop_server

# Dark palette aligned with GGUF-Run brand assets
BG_ROOT = "#0f111a"
BG_CARD = "#171a26"
BG_INPUT = "#212538"
BG_SELECT = "#2e244d"
FG_TEXT = "#f8fafc"
FG_MUTED = "#94a3b8"
ACCENT = "#a466f5"
ACCENT_HOVER = "#b682fa"
GREEN = "#22c55e"
YELLOW = "#eab308"
CYAN = "#38bdf8"
RED = "#f87171"
BORDER = "#2a2f45"


def format_ctx_short(tokens: Optional[int]) -> str:
    if tokens is None:
        return "-"
    if tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return str(tokens)


def parse_ctx_text(raw: str) -> Optional[int]:
    text = raw.strip().lower()
    if not text:
        return None
    mult = 1
    if text.endswith("k"):
        mult = 1024
        text = text[:-1].strip()
    if not text.isdigit():
        return None
    val = int(text) * mult
    return val if val >= 512 else None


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
    except Exception as exc:
        raise RuntimeError(f"tkinter GUI unavailable: {exc}") from exc

    cfg = load_config(path=config_path)
    if models_dirs_override:
        cfg = replace(cfg, models_dirs=tuple(str(Path(d).expanduser().resolve()) for d in models_dirs_override))
    if llama_server_override:
        cfg = replace(cfg, llama_server_path=llama_server_override)

    root = tk.Tk()
    root.title(f"GGUF-Run v{__version__}")
    root.geometry("1120x720")
    root.minsize(880, 560)
    root.configure(bg=BG_ROOT)

    # Style configuration
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure("TFrame", background=BG_ROOT)
    style.configure("Card.TFrame", background=BG_CARD)
    style.configure("TLabel", background=BG_ROOT, foreground=FG_TEXT, font=("Segoe UI", 10))
    style.configure("Card.TLabel", background=BG_CARD, foreground=FG_TEXT, font=("Segoe UI", 10))
    style.configure("Muted.TLabel", background=BG_CARD, foreground=FG_MUTED, font=("Segoe UI", 9))
    style.configure("Title.TLabel", background=BG_CARD, foreground=FG_TEXT, font=("Segoe UI", 15, "bold"))
    style.configure(
        "Treeview",
        background=BG_CARD,
        foreground=FG_TEXT,
        fieldbackground=BG_CARD,
        borderwidth=0,
        rowheight=28,
        font=("Segoe UI", 10),
    )
    style.configure(
        "Treeview.Heading",
        background=BG_INPUT,
        foreground=FG_TEXT,
        relief="flat",
        font=("Segoe UI", 9, "bold"),
    )
    style.map("Treeview", background=[("selected", BG_SELECT)], foreground=[("selected", FG_TEXT)])
    style.map("Treeview.Heading", background=[("active", BORDER)])

    state: dict[str, Any] = {
        "cfg": cfg,
        "hw": HardwareInfo(0.0, 0.0, 0.0, 0.0),
        "llama_path": None,
        "models": [],
        "rows": [],  # list[(GgufMetadata, FitEstimate)]
        "item_to_meta": {},
        "type_filter": "all",
        "sort_col": "name",
        "sort_rev": False,
        "busy": False,
        "scan_gen": 0,
    }

    def _btn(parent: tk.Widget, text: str, command: Any, *, primary: bool = False, danger: bool = False) -> tk.Button:
        bg = ACCENT if primary else ("#7f1d1d" if danger else BG_INPUT)
        active = ACCENT_HOVER if primary else ("#991b1b" if danger else BORDER)
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=FG_TEXT,
            activebackground=active,
            activeforeground=FG_TEXT,
            relief="flat",
            bd=0,
            padx=12,
            pady=6,
            cursor="hand2",
            font=("Segoe UI", 9, "bold" if primary else "normal"),
        )

    # ---------------- Header Card ----------------
    header = tk.Frame(root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=10)
    header.pack(fill="x", padx=12, pady=(12, 8))

    header_top = tk.Frame(header, bg=BG_CARD)
    header_top.pack(fill="x")

    tk.Label(header_top, text="GGUF-Run", bg=BG_CARD, fg=ACCENT, font=("Segoe UI", 16, "bold")).pack(side="left")
    tk.Label(header_top, text=f" v{__version__}", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 10)).pack(side="left", pady=(4, 0))

    server_pill = tk.Label(header_top, text="STOPPED", bg=BG_INPUT, fg=FG_MUTED, padx=10, pady=3, font=("Segoe UI", 9, "bold"))
    server_pill.pack(side="right", padx=(8, 0))

    oc_pill_btn = _btn(header_top, "OpenCode: ...", lambda: _link_opencode())
    oc_pill_btn.pack(side="right", padx=(8, 0))

    hw_var = tk.StringVar(value="Detecting RAM, GPU VRAM, and llama-server...")
    tk.Label(header, textvariable=hw_var, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9), anchor="w").pack(fill="x", pady=(6, 0))

    # ---------------- Toolbar ----------------
    toolbar = tk.Frame(root, bg=BG_ROOT)
    toolbar.pack(fill="x", padx=12, pady=(0, 8))

    tk.Label(toolbar, text="Search:", bg=BG_ROOT, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(0, 6))
    search_var = tk.StringVar()
    search_entry = tk.Entry(
        toolbar,
        textvariable=search_var,
        bg=BG_INPUT,
        fg=FG_TEXT,
        insertbackground=FG_TEXT,
        relief="flat",
        font=("Segoe UI", 10),
        width=28,
    )
    search_entry.pack(side="left", ipady=5, padx=(0, 10))

    type_buttons: dict[str, tk.Button] = {}
    type_bar = tk.Frame(toolbar, bg=BG_ROOT)
    type_bar.pack(side="left")

    def _set_type_filter(kind: str) -> None:
        state["type_filter"] = kind
        for k, b in type_buttons.items():
            b.configure(bg=ACCENT if k == kind else BG_INPUT)
        _refresh_table()

    for kind in ("all", "chat", "code", "vision", "reason", "image"):
        lbl = kind.capitalize() if kind == "all" else kind
        b = tk.Button(
            type_bar,
            text=lbl,
            command=lambda k=kind: _set_type_filter(k),
            bg=ACCENT if kind == "all" else BG_INPUT,
            fg=FG_TEXT,
            activebackground=BORDER,
            activeforeground=FG_TEXT,
            relief="flat",
            bd=0,
            padx=9,
            pady=4,
            cursor="hand2",
            font=("Segoe UI", 9),
        )
        b.pack(side="left", padx=2)
        type_buttons[kind] = b

    _btn(toolbar, "Settings", lambda: _open_settings_dialog()).pack(side="right", padx=(6, 0))
    _btn(toolbar, "Refresh", lambda: _start_background_scan()).pack(side="right", padx=(6, 0))
    _btn(toolbar, "Browse Folder", lambda: _browse_models_folder()).pack(side="right", padx=(6, 0))

    # ---------------- Model Table ----------------
    table_card = tk.Frame(root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
    table_card.pack(fill="both", expand=True, padx=12, pady=(0, 8))

    cols = ("model", "type", "quant", "size", "vram", "maxctx", "fit")
    tree = ttk.Treeview(table_card, columns=cols, show="headings", selectmode="browse")
    headings = {
        "model": ("Model", 360, "w"),
        "type": ("Type", 78, "center"),
        "quant": ("Quant", 92, "center"),
        "size": ("Size", 80, "e"),
        "vram": ("VRAM", 88, "e"),
        "maxctx": ("MaxCtx", 80, "e"),
        "fit": ("Fit", 150, "w"),
    }

    def _sort_by(col: str) -> None:
        if state["sort_col"] == col:
            state["sort_rev"] = not state["sort_rev"]
        else:
            state["sort_col"] = col
            state["sort_rev"] = False
        _refresh_table()

    for c, (label, width, anchor) in headings.items():
        tree.heading(c, text=label, command=lambda col=c: _sort_by(col))
        tree.column(c, width=width, anchor=anchor, stretch=(c == "model"))

    tree.tag_configure("fits_vram", foreground=GREEN)
    tree.tag_configure("needs_vram_freed", foreground=YELLOW)
    tree.tag_configure("partial_offload", foreground=YELLOW)
    tree.tag_configure("cpu_only", foreground=CYAN)
    tree.tag_configure("may_not_fit", foreground=RED)

    vsb = ttk.Scrollbar(table_card, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=vsb.set)
    tree.pack(side="left", fill="both", expand=True)
    vsb.pack(side="right", fill="y")

    # ---------------- Bottom Launch Dock ----------------
    dock = tk.Frame(root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=14, pady=10)
    dock.pack(fill="x", padx=12, pady=(0, 12))

    dock_top = tk.Frame(dock, bg=BG_CARD)
    dock_top.pack(fill="x")

    selected_var = tk.StringVar(value="Select a model above (or double-click to launch)")
    tk.Label(dock_top, textvariable=selected_var, bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 10, "bold"), anchor="w").pack(side="left", fill="x", expand=True)

    ctx_var = tk.StringVar(value=format_ctx_short(cfg.default_ctx))
    flash_var = tk.BooleanVar(value=False)

    tk.Label(dock_top, text="Context:", bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(8, 4))
    for preset in ("8k", "16k", "32k", "64k"):
        tk.Button(
            dock_top,
            text=preset,
            command=lambda p=preset: _set_ctx_preset(p),
            bg=BG_INPUT,
            fg=FG_TEXT,
            activebackground=BORDER,
            activeforeground=FG_TEXT,
            relief="flat",
            bd=0,
            padx=7,
            pady=3,
            cursor="hand2",
            font=("Segoe UI", 8),
        ).pack(side="left", padx=1)

    ctx_entry = tk.Entry(
        dock_top,
        textvariable=ctx_var,
        bg=BG_INPUT,
        fg=FG_TEXT,
        insertbackground=FG_TEXT,
        relief="flat",
        width=8,
        font=("Segoe UI", 10),
        justify="center",
    )
    ctx_entry.pack(side="left", ipady=4, padx=(6, 10))

    tk.Checkbutton(
        dock_top,
        text="Flash Attn",
        variable=flash_var,
        bg=BG_CARD,
        fg=FG_MUTED,
        selectcolor=BG_INPUT,
        activebackground=BG_CARD,
        activeforeground=FG_TEXT,
        font=("Segoe UI", 9),
    ).pack(side="left", padx=(0, 10))

    launch_btn = _btn(dock_top, "Launch Model", lambda: _launch_selected(), primary=True)
    launch_btn.pack(side="left", padx=(0, 6))
    stop_btn = _btn(dock_top, "Stop", lambda: _stop_running(), danger=True)
    stop_btn.pack(side="left", padx=(0, 6))
    webui_btn = _btn(dock_top, "Open Web UI", lambda: _open_web_ui())
    webui_btn.pack(side="left")

    status_var = tk.StringVar(value="Ready.")
    tk.Label(dock, textvariable=status_var, bg=BG_CARD, fg=FG_MUTED, font=("Segoe UI", 9), anchor="w").pack(fill="x", pady=(6, 0))

    # ---------------- Core UI Logic ----------------
    def _current_ctx() -> int:
        parsed = parse_ctx_text(ctx_var.get())
        return parsed if parsed is not None else state["cfg"].default_ctx

    def _set_ctx_preset(preset: str) -> None:
        ctx_var.set(preset)
        _recompute_fits()

    def _update_header_badges() -> None:
        c: AppConfig = state["cfg"]
        hw: HardwareInfo = state["hw"]
        lp: Optional[Path] = state["llama_path"]

        gpu_label = hw.gpu_name or ("GPU" if hw.total_vram_gb > 0 else "CPU mode")
        vram_str = (
            f"{hw.free_vram_gb:.1f}/{hw.total_vram_gb:.1f} GB VRAM"
            if hw.total_vram_gb > 0
            else "no GPU VRAM"
        )
        engine_str = lp.name if lp else "llama-server NOT FOUND"
        dirs_str = ", ".join(c.models_dirs) if c.models_dirs else "(no folder set)"
        hw_var.set(
            f"RAM: {hw.free_ram_gb:.1f}/{hw.total_ram_gb:.1f} GB free   |   "
            f"{gpu_label}: {vram_str}   |   Engine: {engine_str}   |   Folder: {dirs_str}"
        )

        oc = get_opencode_integration_status(alias=c.alias)
        if oc.get("installed"):
            oc_pill_btn.configure(text=f"OpenCode: {oc['provider_key']} (OK)", bg="#14532d")
        else:
            oc_pill_btn.configure(text="Link OpenCode / T3", bg=BG_INPUT)

    def _refresh_server_pill() -> None:
        c: AppConfig = state["cfg"]
        st = get_server_status(host=c.default_host, port=c.default_port)
        if st.get("running"):
            lbl = st.get("model_name") or "llama-server"
            server_pill.configure(
                text=f"RUNNING :{st['port']} ({lbl[:24]})",
                bg="#14532d",
                fg=GREEN,
            )
        else:
            server_pill.configure(text=f"STOPPED :{c.default_port}", bg=BG_INPUT, fg=FG_MUTED)

    def _recompute_fits() -> None:
        ctx = _current_ctx()
        hw: HardwareInfo = state["hw"]
        state["rows"] = [(m, estimate_fit(m, hw, context_length=ctx)) for m in state["models"]]
        _refresh_table()

    def _refresh_table() -> None:
        query = search_var.get().strip().lower()
        t_filter = state["type_filter"]
        rows: list[tuple[GgufMetadata, FitEstimate]] = state["rows"]

        name_counts: dict[str, int] = {}
        for m, _f in rows:
            k = m.display_name.lower()
            name_counts[k] = name_counts.get(k, 0) + 1

        filtered: list[tuple[GgufMetadata, FitEstimate]] = []
        for m, f in rows:
            if t_filter != "all" and (m.model_type or "chat") != t_filter:
                continue
            if query:
                if (
                    query not in m.display_name.lower()
                    and query not in m.path.name.lower()
                    and query not in (m.model_type or "").lower()
                    and query not in (m.quantization or "").lower()
                ):
                    continue
            filtered.append((m, f))

        sort_col = state["sort_col"]
        rev = state["sort_rev"]
        if sort_col == "model":
            filtered.sort(key=lambda r: r[0].display_name.lower(), reverse=rev)
        elif sort_col == "type":
            filtered.sort(key=lambda r: (r[0].model_type or "").lower(), reverse=rev)
        elif sort_col == "quant":
            filtered.sort(key=lambda r: (r[0].quantization or "").lower(), reverse=rev)
        elif sort_col == "size":
            filtered.sort(key=lambda r: r[1].weights_gb, reverse=rev)
        elif sort_col == "vram":
            filtered.sort(key=lambda r: r[1].total_gb, reverse=rev)
        elif sort_col == "maxctx":
            filtered.sort(key=lambda r: r[1].max_fit_context or 0, reverse=rev)
        elif sort_col == "fit":
            filtered.sort(key=lambda r: r[1].status, reverse=rev)

        prev_sel = _get_selected_meta()
        tree.delete(*tree.get_children())
        state["item_to_meta"].clear()

        last_path = state["cfg"].last_model
        reselect_id: Optional[str] = None
        for m, f in filtered:
            label = m.display_name
            if name_counts.get(m.display_name.lower(), 0) > 1 and m.path.parent.name:
                label = f"{label} ({m.path.parent.name})"
            if last_path and str(m.path) == last_path:
                label = f"* {label}"
            vram_text = f"{'' if f.exact_kv else '~'}{f.total_gb:.1f} GB"
            iid = tree.insert(
                "",
                "end",
                values=(
                    label,
                    m.model_type or "chat",
                    m.quantization or "-",
                    f"{f.weights_gb:.1f} GB",
                    vram_text,
                    format_ctx_short(f.max_fit_context),
                    f.status_label,
                ),
                tags=(f.status,),
            )
            state["item_to_meta"][iid] = m
            if prev_sel and m.path == prev_sel.path:
                reselect_id = iid
            elif reselect_id is None and last_path and str(m.path) == last_path:
                reselect_id = iid

        if reselect_id:
            tree.selection_set(reselect_id)
            tree.see(reselect_id)
            _on_select()

    def _get_selected_meta() -> Optional[GgufMetadata]:
        sel = tree.selection()
        if not sel:
            return None
        return state["item_to_meta"].get(sel[0])

    def _on_select(_event: Any = None) -> None:
        meta = _get_selected_meta()
        if meta is None:
            return
        fit = estimate_fit(meta, state["hw"], context_length=_current_ctx())
        selected_var.set(
            f"{meta.display_name}  [{meta.model_type} | {meta.quantization or '-'} | "
            f"est. {fit.total_gb:.1f} GB | {fit.status_label}]"
        )

    def _start_background_scan() -> None:
        state["scan_gen"] += 1
        gen = state["scan_gen"]
        c: AppConfig = state["cfg"]
        status_var.set("Scanning hardware and GGUF models...")

        def _worker() -> None:
            lp = find_llama_server(c.llama_server_path)
            hw = detect_hardware(lp)
            dirs = [Path(d) for d in c.models_dirs]
            if not dirs:
                suggested = suggest_model_dirs()
                if suggested:
                    dirs = suggested

            # Phase 1: fast local GGUF header scan (instant UI update)
            local_models = discover_gguf_models(dirs)
            # Apply already-cached HF entries with zero network calls first
            cached_models = enrich_models_with_hf(local_models, enabled=False)

            def _apply_local() -> None:
                if state["scan_gen"] != gen:
                    return
                state["llama_path"] = lp
                state["hw"] = hw
                state["models"] = cached_models
                _update_header_badges()
                _refresh_server_pill()
                _recompute_fits()
                status_var.set(f"Found {len(cached_models)} GGUF model(s).")

            root.after(0, _apply_local)

            # Phase 2: optional background HF enrichment for uncached models
            if c.hf_lookup and not no_hf and cached_models:
                enriched = enrich_models_with_hf(
                    cached_models,
                    enabled=True,
                    on_progress=lambda msg: root.after(0, lambda m=msg: status_var.set(m)),
                )

                def _apply_hf() -> None:
                    if state["scan_gen"] != gen:
                        return
                    state["models"] = enriched
                    _recompute_fits()
                    status_var.set(f"Ready -- {len(enriched)} GGUF model(s).")

                root.after(0, _apply_hf)

        threading.Thread(target=_worker, daemon=True).start()

    def _browse_models_folder() -> None:
        picked = filedialog.askdirectory(title="Select folder containing GGUF models")
        if not picked:
            return
        resolved = str(Path(picked).expanduser().resolve())
        new_cfg = replace(state["cfg"], models_dirs=(resolved,), setup_complete=True)
        save_config(new_cfg, path=config_path)
        state["cfg"] = new_cfg
        _start_background_scan()

    def _link_opencode() -> None:
        c: AppConfig = state["cfg"]
        ok, msg = install_opencode_integration(
            host=c.default_host,
            port=c.default_port,
            ctx=_current_ctx(),
            alias=c.alias,
        )
        _update_header_badges()
        status_var.set(msg)
        if ok:
            messagebox.showinfo("OpenCode / T3 Bridge", msg, parent=root)
        else:
            messagebox.showerror("OpenCode / T3 Bridge", msg, parent=root)

    def _launch_selected(_event: Any = None) -> None:
        if state["busy"]:
            return
        meta = _get_selected_meta()
        if meta is None:
            status_var.set("Select a model from the table first.")
            return
        lp: Optional[Path] = state["llama_path"]
        if lp is None:
            messagebox.showerror(
                "llama-server not found",
                "Could not find llama-server. Install llama.cpp or LM Studio, or set the binary path in Settings.",
                parent=root,
            )
            return

        ctx = _current_ctx()
        ctx_var.set(format_ctx_short(ctx))
        c: AppConfig = state["cfg"]
        fit = estimate_fit(meta, state["hw"], context_length=ctx)
        use_fa = bool(flash_var.get())

        state["busy"] = True
        launch_btn.configure(state="disabled", text="Starting...")
        status_var.set(f"Starting '{meta.display_name}' (ctx={ctx}, ngl={fit.recommended_gpu_layers})...")

        def _worker() -> None:
            try:
                stop_server(host=c.default_host, port=c.default_port, stop_all_llama_servers=False)
                handle = start_server(
                    lp,
                    meta.path,
                    meta.display_name,
                    ctx=ctx,
                    gpu_layers=fit.recommended_gpu_layers,
                    host=c.default_host,
                    port=c.default_port,
                    alias=c.alias,
                    flash_attn=use_fa,
                    wait_ready_seconds=45.0,
                )
                new_cfg = replace(c, default_ctx=ctx, last_model=str(meta.path), setup_complete=True)
                try:
                    save_config(new_cfg, path=config_path)
                except OSError:
                    pass
                sync_msg = ""
                if new_cfg.sync_opencode:
                    synced, smsg = sync_opencode_config(
                        meta.display_name,
                        ctx=ctx,
                        alias=new_cfg.alias,
                        host=new_cfg.default_host,
                        port=new_cfg.default_port,
                    )
                    if synced:
                        sync_msg = f"  |  {smsg}"

                def _done_ok() -> None:
                    state["cfg"] = new_cfg
                    state["busy"] = False
                    launch_btn.configure(state="normal", text="Launch Model")
                    _refresh_server_pill()
                    _refresh_table()
                    tag = "Ready" if handle.ready else "Loading"
                    status_var.set(
                        f"{tag}: http://{handle.host}:{handle.port}/v1  (model '{handle.alias}', PID {handle.pid}){sync_msg}"
                    )

                root.after(0, _done_ok)
            except Exception as exc:
                err_text = str(exc)

                def _done_err() -> None:
                    state["busy"] = False
                    launch_btn.configure(state="normal", text="Launch Model")
                    _refresh_server_pill()
                    status_var.set(f"Launch failed: {err_text.splitlines()[0]}")
                    messagebox.showerror("Launch Failed", err_text, parent=root)

                root.after(0, _done_err)

        threading.Thread(target=_worker, daemon=True).start()

    def _stop_running() -> None:
        c: AppConfig = state["cfg"]
        stopped = stop_server(host=c.default_host, port=c.default_port, stop_all_llama_servers=False)
        _refresh_server_pill()
        if stopped:
            status_var.set(f"Stopped llama-server (PID {', '.join(str(p) for p in stopped)}).")
        else:
            status_var.set("No tracked llama-server running.")

    def _open_web_ui() -> None:
        c: AppConfig = state["cfg"]
        webbrowser.open_new_tab(f"http://{c.default_host}:{c.default_port}")

    def _open_settings_dialog() -> None:
        c: AppConfig = state["cfg"]
        win = tk.Toplevel(root)
        win.title("GGUF-Run Settings")
        win.configure(bg=BG_CARD)
        win.geometry("560x420")
        win.transient(root)
        win.grab_set()

        frame = tk.Frame(win, bg=BG_CARD, padx=16, pady=14)
        frame.pack(fill="both", expand=True)

        dirs_var = tk.StringVar(value="; ".join(c.models_dirs))
        exe_var = tk.StringVar(value=c.llama_server_path or "")
        dctx_var = tk.StringVar(value=str(c.default_ctx))
        host_var = tk.StringVar(value=c.default_host)
        port_var = tk.StringVar(value=str(c.default_port))
        alias_var = tk.StringVar(value=c.alias)
        oc_var = tk.BooleanVar(value=c.sync_opencode)
        hf_var = tk.BooleanVar(value=c.hf_lookup)

        def _row(label: str, var: tk.StringVar, browse_cmd: Any = None) -> None:
            r = tk.Frame(frame, bg=BG_CARD)
            r.pack(fill="x", pady=4)
            tk.Label(r, text=label, bg=BG_CARD, fg=FG_MUTED, width=18, anchor="w", font=("Segoe UI", 9)).pack(side="left")
            tk.Entry(r, textvariable=var, bg=BG_INPUT, fg=FG_TEXT, insertbackground=FG_TEXT, relief="flat", font=("Segoe UI", 9)).pack(side="left", fill="x", expand=True, ipady=4)
            if browse_cmd is not None:
                _btn(r, "...", browse_cmd).pack(side="left", padx=(6, 0))

        _row("Models folder(s)", dirs_var, lambda: _pick_dir_into(dirs_var, win))
        _row("llama-server (auto)", exe_var, lambda: _pick_file_into(exe_var, win))
        _row("Default context", dctx_var)
        _row("Bind host", host_var)
        _row("Bind port", port_var)
        _row("Model alias", alias_var)

        checks = tk.Frame(frame, bg=BG_CARD)
        checks.pack(fill="x", pady=(10, 6))
        tk.Checkbutton(
            checks, text="Auto-sync OpenCode / T3 Code on launch", variable=oc_var,
            bg=BG_CARD, fg=FG_TEXT, selectcolor=BG_INPUT, activebackground=BG_CARD, activeforeground=FG_TEXT,
        ).pack(anchor="w")
        tk.Checkbutton(
            checks, text="Look up model types on Hugging Face (cached)", variable=hf_var,
            bg=BG_CARD, fg=FG_TEXT, selectcolor=BG_INPUT, activebackground=BG_CARD, activeforeground=FG_TEXT,
        ).pack(anchor="w")

        def _clear_hf_cache() -> None:
            p = default_hf_cache_path()
            try:
                if p.is_file():
                    p.unlink()
                status_var.set("Cleared Hugging Face cache.")
            except OSError as exc:
                messagebox.showerror("Error", str(exc), parent=win)

        def _save_and_close() -> None:
            parsed_ctx = parse_ctx_text(dctx_var.get())
            if parsed_ctx is None:
                messagebox.showerror("Invalid Context", "Context must be >= 512 (e.g. 16384 or 32k).", parent=win)
                return
            if not port_var.get().strip().isdigit() or not (1 <= int(port_var.get().strip()) <= 65535):
                messagebox.showerror("Invalid Port", "Port must be 1-65535.", parent=win)
                return
            dirs_list = [d.strip() for d in dirs_var.get().split(";") if d.strip()]
            new_cfg = replace(
                state["cfg"],
                models_dirs=tuple(dirs_list),
                llama_server_path=exe_var.get().strip() or None,
                default_ctx=parsed_ctx,
                default_host=host_var.get().strip() or "127.0.0.1",
                default_port=int(port_var.get().strip()),
                alias=alias_var.get().strip() or "local-model",
                sync_opencode=bool(oc_var.get()),
                hf_lookup=bool(hf_var.get()),
                setup_complete=bool(dirs_list),
            )
            save_config(new_cfg, path=config_path)
            state["cfg"] = new_cfg
            ctx_var.set(format_ctx_short(new_cfg.default_ctx))
            win.destroy()
            _start_background_scan()

        btns = tk.Frame(frame, bg=BG_CARD)
        btns.pack(fill="x", pady=(14, 0))
        _btn(btns, "Clear HF Cache", _clear_hf_cache).pack(side="left")
        _btn(btns, "Link OpenCode / T3", _link_opencode).pack(side="left", padx=(6, 0))
        _btn(btns, "Save", _save_and_close, primary=True).pack(side="right")
        _btn(btns, "Cancel", win.destroy).pack(side="right", padx=(0, 6))

    def _pick_dir_into(var: tk.StringVar, parent: tk.Toplevel) -> None:
        picked = filedialog.askdirectory(title="Select GGUF models folder", parent=parent)
        if picked:
            var.set(str(Path(picked).expanduser().resolve()))

    def _pick_file_into(var: tk.StringVar, parent: tk.Toplevel) -> None:
        picked = filedialog.askopenfilename(title="Select llama-server executable", parent=parent)
        if picked:
            var.set(str(Path(picked).expanduser().resolve()))

    # Bindings
    search_var.trace_add("write", lambda *_a: _refresh_table())
    ctx_entry.bind("<Return>", lambda _e: _recompute_fits())
    tree.bind("<<TreeviewSelect>>", _on_select)
    tree.bind("<Double-1>", _launch_selected)
    root.bind("<Control-f>", lambda _e: (search_entry.focus_set(), "break"))

    # First-run setup prompt if no models folder yet
    def _post_init() -> None:
        _update_header_badges()
        _refresh_server_pill()
        if not state["cfg"].models_dirs:
            suggested = suggest_model_dirs()
            if suggested:
                new_cfg = replace(state["cfg"], models_dirs=(str(suggested[0].resolve()),), setup_complete=True)
                save_config(new_cfg, path=config_path)
                state["cfg"] = new_cfg
            else:
                _browse_models_folder()
                return
        _start_background_scan()

    root.after(10, _post_init)
    root.mainloop()
    return 0
