"""Interactive and scriptable CLI for gguf-run."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from typing import Optional, Sequence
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
    select_repo_gguf_files,
)
from gguf_run.hf_lookup import enrich_models_with_hf
from gguf_run.server import get_server_status, start_server, stop_server
from gguf_run.settings_menu import (
    prompt_main_menu_action,
    run_first_run_setup,
    run_settings_menu,
)
from gguf_run.validation import (
    MIN_CONTEXT_TOKENS,
    format_url_host,
    is_loopback_host,
    parse_context_value,
    parse_kv_cache_type,
    parse_port_value,
    sanitize_text,
    to_int_strict,
    validate_alias,
    validate_host,
)
from gguf_run.tui import (
    bold,
    clear_screen,
    cyan,
    dim,
    green,
    paint_fit,
    paint_type,
    render_banner,
    render_box,
)


MAX_CONTEXT_TOKENS = 4 * 1024 * 1024


def format_ctx(tokens: Optional[int]) -> str:
    """Format a context size concisely (e.g., 16384 -> '16k', 131072 -> '128k')."""
    if tokens is None:
        return "-"
    if tokens % 1024 == 0:
        return f"{tokens // 1024}k"
    return str(tokens)


def _truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    if width <= 3:
        return text[:width]
    return text[: width - 3] + "..."


def _pick_folder_dialog() -> Optional[str]:
    """Open a native OS folder picker via tkinter if available."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        root.update()
        selected = filedialog.askdirectory(title="Select folder containing GGUF models")
        root.update()
        root.destroy()
        return selected or None
    except Exception:
        return None


def _save_selected_models_dir(
    cfg: AppConfig,
    chosen: Path,
    config_path: Optional[Path],
) -> AppConfig:
    """Persist the newly selected models folder and print immediate scan feedback."""
    resolved = str(chosen.resolve())
    new_cfg = replace(cfg, models_dirs=(resolved,))
    save_config(new_cfg, path=config_path)
    print(f"  Selected folder: {resolved} (scanning subfolders...)", flush=True)
    return new_cfg


def _prompt_models_dirs(cfg: AppConfig, config_path: Optional[Path]) -> AppConfig:
    """Guide the user to pick a models directory on first run or when changing paths."""
    suggestions = suggest_model_dirs()
    print("")
    print("Where are your GGUF models stored?")
    if suggestions:
        for idx, folder in enumerate(suggestions, start=1):
            print(f"  [{idx}] {folder}")
    print("  Type a folder path, pick a number above, or type 'b' to browse with a folder dialog.")

    while True:
        default_hint = " [Enter = 1]" if suggestions else ""
        try:
            answer = input(f"Models folder{default_hint}: ").strip()
        except EOFError:
            return cfg

        chosen: Optional[Path] = None
        if not answer and suggestions:
            chosen = suggestions[0]
        elif answer.lower() in ("b", "browse"):
            picked = _pick_folder_dialog()
            if picked:
                return _save_selected_models_dir(cfg, Path(picked), config_path)
            print("  No folder selected (or GUI dialog unavailable). Paste a path instead.")
            continue
        elif (selected_idx := to_int_strict(answer)) is not None and 1 <= selected_idx <= len(suggestions):
            chosen = suggestions[selected_idx - 1]
        else:
            cleaned = answer.strip('"').strip("'")
            if not cleaned:
                print("  Folder path cannot be empty.")
                continue
            candidate = Path(cleaned).expanduser()
            if candidate.is_dir():
                chosen = candidate
            else:
                print(f"  Folder not found: {candidate}")
                continue

        if chosen is not None:
            return _save_selected_models_dir(cfg, chosen, config_path)


def _hardware_summary_lines(hw: HardwareInfo, llama_path: Optional[Path]) -> list[str]:
    gpu_label = hw.gpu_name or ("GPU" if hw.total_vram_gb > 0 else "No GPU detected")
    vram_str = (
        f"{hw.free_vram_gb:.1f} / {hw.total_vram_gb:.1f} GB free"
        if hw.total_vram_gb > 0
        else "unavailable (CPU mode)"
    )
    engine_str = str(llama_path) if llama_path else "llama-server not found (install llama.cpp or pass --llama-server)"
    return [
        f"RAM     : {hw.free_ram_gb:.1f} / {hw.total_ram_gb:.1f} GB free    {gpu_label}: {vram_str}",
        f"Engine  : {engine_str}",
    ]


def _print_hardware_banner(hw: HardwareInfo, llama_path: Optional[Path]) -> None:
    print("")
    print(f"GGUF-Run v{__version__}")
    for line in _hardware_summary_lines(hw, llama_path):
        print(f"  {line}")


def format_models_table(
    rows: list[tuple[GgufMetadata, FitEstimate]],
    ctx: int,
    last_model: Optional[str] = None,
    *,
    colorize: bool = False,
) -> list[str]:
    """Format the discovered models table with exact fixed-width ASCII column alignment."""
    idx_width = max(2, len(str(len(rows))))
    num_col_w = idx_width + 2  # '[ 1]' or '[100]'
    name_counts: dict[str, int] = {}
    for meta, _fit in rows:
        key = meta.display_name.lower()
        name_counts[key] = name_counts.get(key, 0) + 1

    lines = [
        "",
        f"Discovered {len(rows)} GGUF model(s)  (estimated VRAM at ctx={ctx}):",
    ]
    header = (
        f"  {'#':<{num_col_w}} {'Model':<34} {'Type':<7} {'Quant':<8} "
        f"{'Size':>7} {'VRAM~':>7} {'MaxCtx':>7}  {'Fit'}"
    )
    lines.append(bold(header) if colorize else header)
    sep = "  " + "-" * (len(header) - 2)
    lines.append(dim(sep) if colorize else sep)

    for idx, (meta, fit) in enumerate(rows, start=1):
        marker = "*" if last_model and str(meta.path) == last_model else " "
        num_cell = f"[{idx:>{idx_width}}]"
        label = meta.display_name
        if name_counts.get(meta.display_name.lower(), 0) > 1 and meta.path.parent.name:
            label = f"{label} ({meta.path.parent.name})"
        name_cell = _truncate(label, 34)
        type_raw = _truncate(meta.model_type or "chat", 7)
        type_padded = f"{type_raw:<7}"
        type_display = paint_type(meta.model_type or "chat", type_padded) if colorize else type_padded
        quant_cell = _truncate(meta.quantization or "-", 8)
        size_cell = f"{fit.weights_gb:.1f}G"
        vram_prefix = "" if fit.exact_kv else "~"
        vram_cell = f"{vram_prefix}{fit.total_gb:.1f}G"
        max_ctx_cell = format_ctx(fit.max_fit_context)
        fit_display = paint_fit(fit.status, fit.status_label) if colorize else fit.status_label
        lines.append(
            f" {marker}{num_cell:<{num_col_w}} {name_cell:<34} {type_display} {quant_cell:<8} "
            f"{size_cell:>7} {vram_cell:>7} {max_ctx_cell:>7}  {fit_display}"
        )
    return lines


def _print_models_table(
    rows: list[tuple[GgufMetadata, FitEstimate]],
    ctx: int,
    last_model: Optional[str] = None,
    *,
    colorize: bool = False,
) -> None:
    for line in format_models_table(rows, ctx=ctx, last_model=last_model, colorize=colorize):
        print(line)


def resolve_model_choice(
    query: str,
    models: list[GgufMetadata],
) -> Optional[GgufMetadata]:
    """Resolve a 1-based index, exact path, or case-insensitive substring match."""
    cleaned = query.strip().strip('"').strip("'")
    if not cleaned:
        return None
    numeric = to_int_strict(cleaned)
    if numeric is not None and 1 <= numeric <= len(models):
        return models[numeric - 1]
    as_path = Path(cleaned).expanduser()
    if as_path.is_file():
        for meta in models:
            if meta.path == as_path.resolve():
                return meta
        from gguf_run.gguf_meta import read_gguf_metadata

        return read_gguf_metadata(as_path.resolve())
    low = cleaned.lower()
    exact = [m for m in models if m.display_name.lower() == low or m.path.stem.lower() == low]
    if len(exact) == 1:
        return exact[0]
    partial = [
        m for m in models if low in m.display_name.lower() or low in m.path.name.lower()
    ]
    if len(partial) == 1:
        return partial[0]
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gguf-run",
        description="Zero-friction CLI launcher for llama-server with GGUF auto-discovery and live VRAM fit checking.",
    )
    parser.add_argument("--version", action="version", version=f"gguf-run {__version__}")
    parser.add_argument(
        "--model",
        "-m",
        help="Model index, name substring, or direct .gguf path to launch non-interactively.",
    )
    parser.add_argument(
        "--ctx",
        "-c",
        help="Context length in tokens (e.g. 16384, 32k, 64k).",
    )
    parser.add_argument(
        "--models-dir",
        "-d",
        action="append",
        dest="models_dirs",
        help="Directory to scan for .gguf files (repeatable).",
    )
    parser.add_argument(
        "--save-dir",
        action="store_true",
        help="Save --models-dir path(s) to config for future runs.",
    )
    parser.add_argument(
        "--llama-server",
        help="Explicit path to the llama-server executable.",
    )
    parser.add_argument(
        "--gpu-layers",
        "-ngl",
        default="auto",
        help="GPU layers to offload (integer or 'auto', default: auto).",
    )
    parser.add_argument("--host", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, help="Bind port (default: 8080).")
    parser.add_argument("--alias", help="Served model alias (default: local-model).")
    parser.add_argument(
        "--kv-cache-type",
        metavar="f16|q8_0|q4_0",
        help="KV cache type passed to llama-server as --cache-type-k/-v (default: f16; q8_0 halves, q4_0 quarters KV memory).",
    )
    parser.add_argument("--config", type=Path, help="Path to config JSON file.")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List discovered GGUF models with VRAM fit estimates and exit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON (with --list or --status).",
    )
    parser.add_argument("--status", action="store_true", help="Show running llama-server status.")
    parser.add_argument("--stop", action="store_true", help="Stop the tracked llama-server.")
    parser.add_argument(
        "--stop-all",
        action="store_true",
        help="Stop all llama-server processes on this machine (implies --stop when used alone; also applies with --stop or launch).",
    )
    parser.add_argument(
        "--flash-attn",
        "-fa",
        action="store_true",
        help="Enable Flash Attention (--flash-attn on) when starting llama-server.",
    )
    parser.add_argument(
        "--server-arg",
        action="append",
        dest="server_args",
        default=[],
        help="Extra raw argument passed to llama-server (repeatable, e.g. --server-arg=--parallel --server-arg=2).",
    )
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Skip optional OpenCode / T3 Code config sync.",
    )
    parser.add_argument(
        "--no-hf",
        action="store_true",
        help="Skip online Hugging Face Hub metadata lookup (use local cache and headers only).",
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Return immediately without waiting for /health readiness.",
    )
    parser.add_argument(
        "--open-ui",
        action="store_true",
        help="Open llama-server's built-in Web UI in your browser once ready.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch the instant dark-mode native desktop GUI (falls back to CLI if unavailable).",
    )
    parser.add_argument(
        "--cli",
        action="store_true",
        help="Force terminal interactive CLI mode instead of desktop GUI.",
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run the interactive terminal model & context picker.",
    )
    parser.add_argument(
        "--settings",
        action="store_true",
        help="Open the interactive settings menu and save preferences.",
    )
    parser.add_argument(
        "--setup",
        action="store_true",
        help="Run the interactive first-time setup wizard.",
    )
    parser.add_argument(
        "--setup-opencode",
        action="store_true",
        help="Install or update the single reusable OpenCode/T3 local-model provider in opencode.json.",
    )
    parser.add_argument(
        "--opencode-config",
        metavar="PATH",
        help="Target opencode.json for --setup-opencode and client sync (default: ~/.config/opencode/opencode.json).",
    )
    parser.add_argument(
        "--no-reload",
        action="store_true",
        help="Do not run 'opencode reload' after updating opencode.json.",
    )
    parser.add_argument(
        "--download",
        metavar="REPO",
        help="Download GGUF model file(s) from a Hugging Face repo id or URL (e.g. Qwen/Qwen2.5-7B-Instruct-GGUF).",
    )
    parser.add_argument(
        "--hf-file",
        action="append",
        dest="hf_files",
        default=[],
        help="GGUF filename inside the repo to download (repeatable; default: single file or full shard set).",
    )
    parser.add_argument(
        "--dest",
        metavar="DIR",
        help="Destination folder for --download (default: first configured models folder).",
    )
    parser.add_argument(
        "--hf-search",
        metavar="QUERY",
        help="Search Hugging Face for GGUF model repos and print matching repo ids.",
    )
    return parser


def _parse_gpu_layers_arg(raw: str, recommended: int) -> int:
    if raw.strip().lower() == "auto":
        return recommended
    try:
        val = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --gpu-layers value '{raw}'. "
            "Why: expected an integer or 'auto'. Fix: pass e.g. --gpu-layers 99 or --gpu-layers auto."
        ) from exc
    if val < 0:
        raise ValueError(
            f"Invalid --gpu-layers value '{raw}'. "
            "Why: GPU layer count cannot be negative. Fix: pass 0 (CPU only), a positive integer, or 'auto'."
        )
    return val


def _format_size(size_bytes: Optional[int]) -> str:
    if size_bytes is None:
        return "?"
    return f"{size_bytes / (1024 ** 3):.2f} GB"


def _choose_hf_files(files: list[HfFile], requested: list[str], *, interactive: bool) -> Optional[list[HfFile]]:
    if requested:
        chosen: list[HfFile] = []
        by_name = {f.name.replace("\\", "/"): f for f in files}
        by_base: dict[str, list[HfFile]] = {}
        for f in files:
            by_base.setdefault(Path(f.name.replace("\\", "/")).name, []).append(f)
        for raw in requested:
            wanted = raw.replace("\\", "/")
            match = by_name.get(wanted)
            if match is None:
                candidates = by_base.get(Path(wanted).name, [])
                if len(candidates) == 1:
                    match = candidates[0]
                elif len(candidates) > 1:
                    print(f"Error: File '{sanitize_text(raw)}' is ambiguous in this repo.", file=sys.stderr)
                    for f in candidates:
                        print(f"  {sanitize_text(f.name)}", file=sys.stderr)
                    print("Fix: pass the full path inside the repo, e.g. --hf-file subdir/model.gguf.", file=sys.stderr)
                    return None
            if match is None:
                print(f"Error: File '{sanitize_text(raw)}' not found in repo.", file=sys.stderr)
                print("Available GGUF files:", file=sys.stderr)
                for f in files:
                    print(f"  {sanitize_text(f.name)} ({_format_size(f.size_bytes)})", file=sys.stderr)
                return None
            chosen.append(match)
        return list({f.name: f for f in chosen}.values())

    default = select_repo_gguf_files(files)
    if default:
        return default
    if not interactive:
        print(
            "Error: Repository contains multiple GGUF files; pass --hf-file <name> (repeatable).",
            file=sys.stderr,
        )
        print("Available GGUF files:", file=sys.stderr)
        for f in files:
            print(f"  {sanitize_text(f.name)} ({_format_size(f.size_bytes)})", file=sys.stderr)
        return None

    print("\nGGUF files in repository:")
    for idx, f in enumerate(files, start=1):
        print(f"  [{idx}] {sanitize_text(f.name)}  ({_format_size(f.size_bytes)})")
    try:
        answer = input("Select file number (or 'a' for all, Enter = 1): ").strip().lower()
    except EOFError:
        answer = ""
    if not answer:
        return [files[0]]
    if answer == "a":
        return list(files)
    selected = to_int_strict(answer)
    if selected is not None and 1 <= selected <= len(files):
        return [files[selected - 1]]
    print(f"Error: Invalid selection '{answer}'.", file=sys.stderr)
    return None


def _run_hf_download(args: argparse.Namespace, cfg: AppConfig) -> int:
    if args.hf_search is not None:
        if args.save_dir:
            print("Warning: --save-dir has no effect with --hf-search.", file=sys.stderr)
        try:
            repos = search_hf_gguf_models(args.hf_search)
        except Exception as exc:
            print(f"Error: Hugging Face search failed: {exc}", file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps({"query": args.hf_search, "repos": repos}, indent=2))
        elif repos:
            for repo in repos:
                print(sanitize_text(repo))
        else:
            print(f"No GGUF repositories found for '{sanitize_text(args.hf_search)}'.")
        return 0

    try:
        repo = parse_repo_id(args.download)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    dest_raw: Optional[str] = None
    if args.dest is not None:
        dest_raw = str(args.dest).strip()
    elif args.models_dirs:
        dest_raw = str(args.models_dirs[0]).strip()
    elif cfg.models_dirs:
        dest_raw = cfg.models_dirs[0]
    if not dest_raw:
        print(
            "Error: No destination folder for --download. "
            "Why: no models folder is configured yet. "
            "Fix: pass --dest <folder>, --models-dir <folder> --save-dir, or run --setup.",
            file=sys.stderr,
        )
        return 2
    dest_dir = Path(dest_raw).expanduser()
    print(f"Fetching file list for {repo}...", flush=True)
    try:
        files = list_repo_gguf_files(repo)
    except Exception as exc:
        print(f"Error: Could not list {repo} on Hugging Face: {exc}", file=sys.stderr)
        return 1
    if not files:
        print(f"Error: No .gguf files found in {repo}.", file=sys.stderr)
        return 1
    chosen = _choose_hf_files(files, args.hf_files, interactive=sys.stdin.isatty())
    if chosen is None:
        return 2
    is_tty = sys.stdout.isatty()
    saved_paths: list[Path] = []
    for file in chosen:
        display_name = sanitize_text(file.name)
        print(f"Downloading {display_name} ({_format_size(file.size_bytes)}) -> {dest_dir}", flush=True)
        last_pct = -1
        last_chunk = -1

        def _progress(downloaded: int, total: Optional[int]) -> None:
            nonlocal last_pct, last_chunk
            if total and total > 0:
                pct = int(downloaded * 100 / total)
                step = 5 if is_tty else 10
                if pct >= last_pct + step or downloaded == total:
                    last_pct = pct
                    if is_tty:
                        print(
                            f"\r  {pct:3d}%  {_format_size(downloaded)} / {_format_size(total)}",
                            end="",
                            flush=True,
                        )
                    else:
                        print(
                            f"  {pct:3d}%  {display_name}  {_format_size(downloaded)} / {_format_size(total)}",
                            flush=True,
                        )
            else:
                chunk_idx = downloaded // DOWNLOAD_PROGRESS_STEP
                if chunk_idx != last_chunk:
                    last_chunk = chunk_idx
                    if is_tty:
                        print(f"\r  {_format_size(downloaded)} downloaded", end="", flush=True)
                    else:
                        print(f"  {_format_size(downloaded)} downloaded ({display_name})", flush=True)

        part_hint = dest_dir / f".{file.name.replace('/', '__')}.part"
        try:
            path = download_hf_gguf_file(
                repo,
                file.name,
                dest_dir,
                progress=_progress,
                expected_size=file.size_bytes,
                expected_sha256=file.sha256,
            )
        except DownloadCancelled:
            if is_tty:
                print("")
            print(
                f"Download cancelled: {display_name}. Partial file kept at {part_hint}; rerun to resume.",
                file=sys.stderr,
            )
            return 130
        except KeyboardInterrupt:
            if is_tty:
                print("")
            print(
                f"Download cancelled: {display_name}. Partial file kept at {part_hint}; rerun to resume.",
                file=sys.stderr,
            )
            return 130
        except Exception as exc:
            if is_tty:
                print("")
            print(f"Error: Download failed for {display_name}: {exc}", file=sys.stderr)
            return 1
        if is_tty:
            print("")
        saved_paths.append(path)
        print(f"Saved: {path}", flush=True)
    print(f"Downloaded {len(saved_paths)} file(s) to {dest_dir}. Run --list to inspect fit.")
    if args.save_dir:
        saved_dirs = [
            str(Path(d).expanduser().resolve())
            for d in (args.models_dirs or [])
            if Path(d).expanduser().is_dir()
        ]
        # Persist the actual download destination too, even when it came from
        # config rather than an explicit --dest/--models-dir.
        saved_dirs.append(str(dest_dir.expanduser().resolve()))
        merged = tuple(dict.fromkeys([*cfg.models_dirs, *saved_dirs]))
        if merged != cfg.models_dirs:
            cfg = replace(cfg, models_dirs=merged)
            try:
                save_config(cfg, path=args.config)
            except OSError as exc:
                print(f"Warning: could not save models folders: {exc}", file=sys.stderr)
    return 0


DOWNLOAD_PROGRESS_STEP = 64 * 1024 * 1024


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        return _main_impl(argv)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130


def _main_impl(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.alias is not None:
        validated_alias = validate_alias(args.alias)
        if validated_alias is None:
            print(
                f"Error: Invalid --alias '{args.alias}'. "
                "Why: model aliases may only contain letters, digits, '.', '_' and '-'. "
                "Fix: pass e.g. --alias local-model.",
                file=sys.stderr,
            )
            return 2
        args.alias = validated_alias
    if args.host is not None:
        validated_host = validate_host(args.host)
        if validated_host is None:
            print(
                f"Error: Invalid --host '{args.host}'. "
                "Why: bind host must be a hostname/IPv4 or IPv6 such as 127.0.0.1, ::1 or [::1]. "
                "Fix: pass a valid host without a scheme or port.",
                file=sys.stderr,
            )
            return 2
        args.host = validated_host

    if args.kv_cache_type is not None:
        parsed_kv = parse_kv_cache_type(args.kv_cache_type)
        if parsed_kv is None:
            print(
                f"Error: Invalid --kv-cache-type '{args.kv_cache_type}'. "
                "Why: supported KV cache types are f16, q8_0 and q4_0. "
                "Fix: pass f16, q8_0 or q4_0.",
                file=sys.stderr,
            )
            return 2
        args.kv_cache_type = parsed_kv

    cfg = load_config(path=args.config)
    host = args.host or cfg.default_host
    port = args.port if args.port is not None else cfg.default_port
    kv_cache_type = args.kv_cache_type or cfg.kv_cache_type
    if not (1 <= port <= 65535):
        print(
            f"Error: Invalid --port '{port}'. "
            "Why: TCP ports must be between 1 and 65535. Fix: pass a valid port.",
            file=sys.stderr,
        )
        return 2
    alias = args.alias or cfg.alias
    ctx = cfg.default_ctx
    if args.ctx is not None:
        parsed_ctx = parse_context_value(args.ctx)
        if parsed_ctx is None:
            print(
                f"Error: Invalid --ctx '{args.ctx}'. "
                f"Why: context must be {MIN_CONTEXT_TOKENS}-{MAX_CONTEXT_TOKENS} tokens (e.g. 8192 or 16k). "
                "Fix: pass a valid integer or '<N>k'.",
                file=sys.stderr,
            )
            return 2
        ctx = parsed_ctx

    if args.models_dirs is not None and any(not str(d).strip() for d in args.models_dirs):
        print(
            "Error: Invalid --models-dir ''. Why: folder path must not be empty. Fix: pass a folder path.",
            file=sys.stderr,
        )
        return 2
    if args.opencode_config is not None and not args.opencode_config.strip():
        print(
            "Error: Invalid --opencode-config ''. Why: path must not be empty. "
            "Fix: pass the opencode.json path or omit the option.",
            file=sys.stderr,
        )
        return 2

    if any(
        str(a).split("=", 1)[0].strip().lower() in ("--api-key", "--api-key-file")
        for a in args.server_args
    ):
        print(
            "Warning: an API key is passed via --server-arg; it is visible in the process list "
            "and may appear in server logs. Prefer a key-file or restrict server access to loopback.",
            file=sys.stderr,
        )

    mode_flags = [
        ("--list", args.list),
        ("--model", args.model is not None),
        ("--status", args.status),
        ("--stop", args.stop),
        ("--settings", args.settings),
        ("--setup", args.setup),
        ("--setup-opencode", args.setup_opencode),
        ("--download", args.download is not None),
        ("--hf-search", args.hf_search is not None),
    ]
    active_modes = [name for name, present in mode_flags if present]
    if args.stop_all and not active_modes and not args.gui and not args.cli and not args.interactive:
        # `--stop-all` on its own means "stop all llama-server processes".
        args.stop = True
        active_modes = ["--stop"]
    if len(active_modes) > 1:
        print(
            f"Error: {', '.join(active_modes)} cannot be combined. "
            "Why: they select different top-level commands. "
            "Fix: run one command at a time.",
            file=sys.stderr,
        )
        return 2
    if args.download is not None and not args.download.strip():
        print(
            "Error: --download requires a repo id. Why: the value is empty. "
            "Fix: pass e.g. --download Qwen/Qwen2.5-7B-Instruct-GGUF.",
            file=sys.stderr,
        )
        return 2
    if args.hf_search is not None and not args.hf_search.strip():
        print(
            "Error: --hf-search requires a query. Why: the value is empty. "
            "Fix: pass e.g. --hf-search 'qwen2.5 gguf'.",
            file=sys.stderr,
        )
        return 2
    if args.hf_files and args.download is None:
        print(
            "Error: --hf-file requires --download. Why: it selects files inside a repo being downloaded. "
            "Fix: add --download <repo>.",
            file=sys.stderr,
        )
        return 2
    if args.dest is not None and args.download is None:
        print(
            "Error: --dest requires --download. Why: it is the destination folder for a download. "
            "Fix: add --download <repo>, or drop --dest.",
            file=sys.stderr,
        )
        return 2
    if args.dest is not None and not args.dest.strip():
        print(
            "Error: Invalid --dest ''. Why: destination folder must not be empty. Fix: pass a folder path.",
            file=sys.stderr,
        )
        return 2

    if args.download is not None or args.hf_search is not None:
        return _run_hf_download(args, cfg)

    if args.status:
        status = get_server_status(host=host, port=port)
        if args.as_json:
            print(json.dumps(status, indent=2))
        else:
            if status["running"]:
                state_word = "ready" if status["ready"] else status["health"]
                print(
                    f"Running ({state_word}): {status.get('model_name') or 'llama-server'} "
                    f"on http://{format_url_host(str(status['host']))}:{status['port']}/v1 (PID {status.get('pid')})"
                )
                if status.get("untracked"):
                    print(
                        "Warning: a service is responding on this port but the tracked llama-server PID is not verified.",
                        file=sys.stderr,
                    )
            else:
                print(f"Stopped: no llama-server responding on http://{format_url_host(host)}:{port}")
        return 0

    if args.stop:
        stopped = stop_server(host=host, port=port, stop_all_llama_servers=args.stop_all)
        if stopped:
            print(f"Stopped llama-server (PID {', '.join(str(p) for p in stopped)}).")
        elif args.stop_all:
            print("Stopped any running llama-server processes.")
        else:
            print("No tracked llama-server running (use --stop --stop-all to stop unmanaged instances).")
        return 0

    if args.save_dir and not args.models_dirs:
        print("Warning: --save-dir has no effect without --models-dir.", file=sys.stderr)

    if args.as_json and not (args.list or args.status or args.hf_search is not None):
        print(
            "Error: --json requires --list or --status. "
            "Why: only those commands produce machine-readable output. "
            "Fix: add --list or --status, or omit --json.",
            file=sys.stderr,
        )
        return 2

    if args.gui:
        if args.cli:
            print(
                "Error: --gui cannot be combined with --cli. "
                "Why: they select different front ends. "
                "Fix: run --gui alone, or pass --cli instead.",
                file=sys.stderr,
            )
            return 2
        conflicting = list(active_modes)
        conflicting.extend(
            name
            for name, flag in (
                ("--ctx", args.ctx is not None),
                ("--host", args.host is not None),
                ("--port", args.port is not None),
                ("--alias", args.alias is not None),
                ("--flash-attn", args.flash_attn),
                ("--gpu-layers", str(args.gpu_layers).strip().lower() != "auto"),
                ("--server-arg", bool(args.server_args)),
                ("--no-sync", args.no_sync),
                ("--no-wait", args.no_wait),
                ("--open-ui", args.open_ui),
                ("--interactive", args.interactive),
                ("--stop-all", args.stop_all),
                ("--save-dir", args.save_dir),
                ("--json", args.as_json),
                ("--opencode-config", args.opencode_config is not None),
                ("--no-reload", args.no_reload),
                ("--kv-cache-type", args.kv_cache_type is not None),
            )
            if flag
        )
        if conflicting:
            print(
                f"Error: --gui cannot be combined with {', '.join(conflicting)}. "
                "Why: the desktop GUI does not apply those options (use Settings for them). "
                "Fix: run --gui with only --config/--models-dir/--llama-server/--no-hf, or pass --cli to use the terminal flow.",
                file=sys.stderr,
            )
            return 2
        try:
            from gguf_run.gui import launch_gui

            return launch_gui(
                config_path=args.config,
                models_dirs_override=args.models_dirs,
                llama_server_override=args.llama_server,
                no_hf=args.no_hf,
            )
        except Exception as exc:
            if not sys.stdin.isatty():
                print(
                    f"Error: GUI unavailable ({exc}) and stdin is not a TTY, so the interactive CLI cannot prompt. "
                    "Why: --gui needs a desktop display, and the fallback needs an interactive terminal. "
                    "Fix: run with a display, or pass --cli together with --model or --list.",
                    file=sys.stderr,
                )
                return 2
            print(f"Notice: {exc}; falling back to interactive CLI.", file=sys.stderr)
            args.interactive = True

    if args.settings:
        run_settings_menu(
            cfg,
            config_path=args.config,
            browse_folder_fn=_pick_folder_dialog,
            parse_ctx_fn=parse_context_value,
        )
        return 0

    if args.setup:
        run_first_run_setup(
            cfg,
            config_path=args.config,
            browse_folder_fn=_pick_folder_dialog,
            parse_ctx_fn=parse_context_value,
        )
        return 0

    if args.setup_opencode:
        ok, msg = install_opencode_integration(
            host=host,
            port=port,
            ctx=ctx,
            alias=alias,
            config_path=Path(args.opencode_config).expanduser() if args.opencode_config else None,
            reload_client=not args.no_reload,
        )
        print(msg if ok else f"Error: {msg}", file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

    dirs = [Path(d) for d in (args.models_dirs or cfg.models_dirs)]
    for raw_dir in dirs:
        if not raw_dir.expanduser().is_dir():
            print(
                f"Warning: models folder not found and will be skipped: {raw_dir}",
                file=sys.stderr,
            )
    if args.models_dirs and args.save_dir:
        # Persist only folders that actually exist; missing ones were warned and skipped.
        existing_dirs = [d for d in dirs if d.expanduser().is_dir()]
        merged = tuple(dict.fromkeys([str(d.expanduser().resolve()) for d in existing_dirs]))
        if merged and merged != cfg.models_dirs:
            cfg = replace(cfg, models_dirs=merged)
            save_config(cfg, path=args.config)

    interactive_mode = args.cli or args.interactive or (
        not args.list and args.model is None and sys.stdin.isatty()
    )

    # First-run setup wizard when starting interactively without a completed config
    if interactive_mode and not args.models_dirs and (not cfg.setup_complete or not cfg.models_dirs):
        cfg = run_first_run_setup(
            cfg,
            config_path=args.config,
            browse_folder_fn=_pick_folder_dialog,
            parse_ctx_fn=parse_context_value,
        )
        dirs = [Path(d) for d in cfg.models_dirs]
        if args.ctx is None:
            ctx = cfg.default_ctx
    elif not dirs:
        suggested = suggest_model_dirs()
        if suggested:
            dirs = suggested

    hf_enabled = cfg.hf_lookup and not args.no_hf
    llama_path = find_llama_server(args.llama_server or cfg.llama_server_path)
    hw = detect_hardware(llama_path)

    def _scan_models(scan_dirs: list[Path], show_progress: bool) -> list[GgufMetadata]:
        if show_progress:
            print("\n  Scanning GGUF models (including subfolders)...", flush=True)
        found = discover_gguf_models(scan_dirs)
        if show_progress:
            print(f"  Found {len(found)} GGUF model(s).", flush=True)
        return enrich_models_with_hf(
            found,
            enabled=hf_enabled,
            on_progress=(lambda msg: print(f"  {msg}", flush=True)) if show_progress else None,
        )

    models: list[GgufMetadata] = []
    rows: list[tuple[GgufMetadata, FitEstimate]] = []
    selected_meta: Optional[GgufMetadata] = None
    selected_fit: Optional[FitEstimate] = None

    if args.list or args.model is not None:
        models = _scan_models(dirs, show_progress=False)
        rows = [(m, estimate_fit(m, hw, context_length=ctx, kv_cache_type=kv_cache_type)) for m in models]

    if args.list:
        if args.as_json:
            payload = {
                "hardware": {
                    "total_ram_gb": hw.total_ram_gb,
                    "free_ram_gb": hw.free_ram_gb,
                    "total_vram_gb": hw.total_vram_gb,
                    "free_vram_gb": hw.free_vram_gb,
                    "gpu_name": hw.gpu_name,
                    "unified_memory": hw.unified_memory,
                },
                "llama_server": str(llama_path) if llama_path else None,
                "ctx": ctx,
                "kv_cache_type": kv_cache_type,
                "models": [
                    {
                        "name": m.display_name,
                        "path": str(m.path),
                        "model_type": m.model_type,
                        "hf_repo": m.hf_repo,
                        "architecture": m.architecture,
                        "quantization": m.quantization,
                        "size_gb": f.weights_gb,
                        "kv_cache_gb": f.kv_cache_gb,
                        "est_vram_gb": f.total_gb,
                        "max_fit_context": f.max_fit_context,
                        "recommended_gpu_layers": f.recommended_gpu_layers,
                        "status": f.status,
                        "status_label": f.status_label,
                        "exact_kv": f.exact_kv,
                    }
                    for m, f in rows
                ],
            }
            print(json.dumps(payload, indent=2))
            return 0
        _print_hardware_banner(hw, llama_path)
        if not rows:
            print("\nNo GGUF models found. Pass --models-dir <folder> or run interactively.")
            return 0
        _print_models_table(rows, ctx=ctx, last_model=cfg.last_model)
        return 0

    if args.model is not None:
        selected_meta = resolve_model_choice(args.model, models)
        if selected_meta is None:
            print(
                f"Error: Could not match model '{args.model}'. "
                "Why: no discovered GGUF matched uniquely and path does not exist. "
                "Fix: run `gguf-run --list` to see available models or pass a full .gguf path.",
                file=sys.stderr,
            )
            return 2
        selected_fit = estimate_fit(selected_meta, hw, context_length=ctx, kv_cache_type=kv_cache_type)
    elif interactive_mode:
        menu_notice: Optional[str] = None
        while selected_meta is None:
            srv_status = get_server_status(host=host, port=port)
            oc_status = get_opencode_integration_status(
                alias=alias,
                host=host,
                port=port,
                config_path=Path(args.opencode_config).expanduser() if args.opencode_config else None,
            )
            action = prompt_main_menu_action(
                cfg,
                srv_status,
                hw_lines=_hardware_summary_lines(hw, llama_path),
                notice=menu_notice,
                opencode_status=oc_status,
            )
            menu_notice = None
            if action == "quit":
                return 0
            if action == "status":
                if srv_status["running"]:
                    state_word = "ready" if srv_status["ready"] else srv_status["health"]
                    menu_notice = (
                        f"Running ({state_word}): {srv_status.get('model_name') or 'llama-server'} "
                        f"@ http://{format_url_host(str(srv_status['host']))}:{srv_status['port']}/v1 "
                        f"(PID {srv_status.get('pid')}, log: {srv_status.get('log_path')})"
                    )
                else:
                    menu_notice = f"Stopped: no llama-server responding on http://{format_url_host(host)}:{port}"
                continue
            if action == "stop":
                stopped = stop_server(host=host, port=port, stop_all_llama_servers=args.stop_all)
                if stopped:
                    menu_notice = f"Stopped llama-server (PID {', '.join(str(p) for p in stopped)})."
                else:
                    menu_notice = "No tracked llama-server running."
                continue
            if action == "opencode":
                ok, msg = install_opencode_integration(
                    host=host,
                    port=port,
                    ctx=ctx,
                    alias=alias,
                    config_path=Path(args.opencode_config).expanduser() if args.opencode_config else None,
                    reload_client=not args.no_reload,
                )
                menu_notice = msg if ok else f"OpenCode setup failed: {msg}"
                continue
            if action == "settings":
                cfg = run_settings_menu(
                    cfg,
                    config_path=args.config,
                    browse_folder_fn=_pick_folder_dialog,
                    parse_ctx_fn=parse_context_value,
                )
                host = args.host or cfg.default_host
                port = args.port if args.port is not None else cfg.default_port
                alias = args.alias or cfg.alias
                kv_cache_type = args.kv_cache_type or cfg.kv_cache_type
                if args.ctx is None:
                    ctx = cfg.default_ctx
                hf_enabled = cfg.hf_lookup and not args.no_hf
                dirs = [Path(d) for d in (args.models_dirs or cfg.models_dirs)]
                llama_path = find_llama_server(args.llama_server or cfg.llama_server_path)
                hw = detect_hardware(llama_path)
                models = []
                rows = []
                menu_notice = "Settings updated."
                continue
            if action == "setup":
                cfg = run_first_run_setup(
                    cfg,
                    config_path=args.config,
                    browse_folder_fn=_pick_folder_dialog,
                    parse_ctx_fn=parse_context_value,
                )
                host = args.host or cfg.default_host
                port = args.port if args.port is not None else cfg.default_port
                alias = args.alias or cfg.alias
                kv_cache_type = args.kv_cache_type or cfg.kv_cache_type
                if args.ctx is None:
                    ctx = cfg.default_ctx
                hf_enabled = cfg.hf_lookup and not args.no_hf
                dirs = [Path(d) for d in (args.models_dirs or cfg.models_dirs)]
                llama_path = find_llama_server(args.llama_server or cfg.llama_server_path)
                hw = detect_hardware(llama_path)
                models = []
                rows = []
                menu_notice = "First-time setup saved."
                continue
            if action == "quick":
                if cfg.last_model and Path(cfg.last_model).is_file():
                    from gguf_run.gguf_meta import read_gguf_metadata

                    selected_meta = read_gguf_metadata(Path(cfg.last_model).resolve())
                    selected_fit = estimate_fit(selected_meta, hw, context_length=ctx, kv_cache_type=kv_cache_type)
                    break
                menu_notice = "No previous model found yet. Choose [1] to pick a model."
                continue

            # action == "launch": enter model picker (with 'm'/'0' to return to Main Menu)
            if not rows:
                models = _scan_models(dirs, show_progress=True)
                rows = [(m, estimate_fit(m, hw, context_length=ctx, kv_cache_type=kv_cache_type)) for m in models]

            picker_notice: Optional[str] = None
            filter_query = ""
            while True:
                clear_screen()
                for line in render_banner(__version__, "Select Model & Context"):
                    print(line)
                print("")
                for line in render_box("Hardware", _hardware_summary_lines(hw, llama_path)):
                    print(line)
                if picker_notice:
                    print(f"\n  {cyan('>')} {picker_notice}")
                    picker_notice = None
                if not rows:
                    print("\nNo .gguf files found in:", ", ".join(str(d) for d in dirs) or "(none)")
                    cfg = _prompt_models_dirs(cfg, args.config)
                    dirs = [Path(d) for d in cfg.models_dirs]
                    models = _scan_models(dirs, show_progress=True)
                    rows = [(m, estimate_fit(m, hw, context_length=ctx, kv_cache_type=kv_cache_type)) for m in models]
                    if not rows:
                        menu_notice = "No .gguf files found in selected folder."
                        break

                visible_rows = rows
                if filter_query:
                    fq = filter_query.lower()
                    visible_rows = [
                        (m, f)
                        for m, f in rows
                        if fq in m.display_name.lower()
                        or fq in m.path.name.lower()
                        or fq in (m.model_type or "").lower()
                        or fq in (m.quantization or "").lower()
                    ]
                    print(f"\n  Filter: '{filter_query}' ({len(visible_rows)}/{len(rows)} shown; type '/' to clear)")

                _print_models_table(visible_rows, ctx=ctx, last_model=cfg.last_model, colorize=True)
                print("")
                default_idx: Optional[int] = None
                if cfg.last_model:
                    for idx, (m, _f) in enumerate(visible_rows, start=1):
                        if str(m.path) == cfg.last_model:
                            default_idx = idx
                            break
                hint = f" [Enter = {default_idx}]" if default_idx else ""
                try:
                    choice = input(
                        f"Pick model (1-{len(visible_rows)}, /search, 'b' browse, 's' settings, 'm' menu, 'q' quit){hint}: "
                    ).strip()
                except EOFError:
                    return 0

                if choice.lower() in ("q", "quit", "exit"):
                    return 0
                if choice.lower() in ("0", "m", "menu", "back"):
                    break
                if choice.startswith("/") and not Path(choice).expanduser().is_file():
                    filter_query = choice[1:].strip()
                    continue
                if choice.lower() in ("s", "settings", "config"):
                    cfg = run_settings_menu(
                        cfg,
                        config_path=args.config,
                        browse_folder_fn=_pick_folder_dialog,
                        parse_ctx_fn=parse_context_value,
                    )
                    host = args.host or cfg.default_host
                    port = args.port if args.port is not None else cfg.default_port
                    alias = args.alias or cfg.alias
                    if args.ctx is None:
                        ctx = cfg.default_ctx
                    hf_enabled = cfg.hf_lookup and not args.no_hf
                    dirs = [Path(d) for d in (args.models_dirs or cfg.models_dirs)]
                    llama_path = find_llama_server(args.llama_server or cfg.llama_server_path)
                    hw = detect_hardware(llama_path)
                    models = _scan_models(dirs, show_progress=True)
                    rows = [(m, estimate_fit(m, hw, context_length=ctx, kv_cache_type=kv_cache_type)) for m in models]
                    continue
                if choice.lower() in ("b", "browse"):
                    picked = _pick_folder_dialog()
                    if picked:
                        cfg = _save_selected_models_dir(cfg, Path(picked), args.config)
                        dirs = [Path(d) for d in cfg.models_dirs]
                        filter_query = ""
                        models = _scan_models(dirs, show_progress=True)
                        rows = [(m, estimate_fit(m, hw, context_length=ctx, kv_cache_type=kv_cache_type)) for m in models]
                    else:
                        picker_notice = "No folder selected."
                    continue
                if choice.lower() in ("p", "path", "dir"):
                    cfg = _prompt_models_dirs(cfg, args.config)
                    dirs = [Path(d) for d in cfg.models_dirs]
                    filter_query = ""
                    models = _scan_models(dirs, show_progress=True)
                    rows = [(m, estimate_fit(m, hw, context_length=ctx, kv_cache_type=kv_cache_type)) for m in models]
                    continue
                if not choice:
                    if default_idx is not None:
                        choice = str(default_idx)
                    else:
                        picker_notice = f"Enter a model number (1-{len(visible_rows)}), '/query' to filter, or 'm' for Main Menu."
                        continue

                visible_models = [m for m, _f in visible_rows]
                selected_meta = resolve_model_choice(choice, visible_models)
                if selected_meta is None:
                    picker_notice = f"Unknown selection '{choice}'. Try 1-{len(visible_rows)}, '/query', or 'm' for Main Menu."
                    continue

                selected_fit = estimate_fit(selected_meta, hw, context_length=ctx, kv_cache_type=kv_cache_type)
                max_hint = (
                    f", max fit {format_ctx(selected_fit.max_fit_context)}"
                    if selected_fit.max_fit_context
                    else ""
                )
                try:
                    ctx_raw = input(
                        f"Context tokens [Enter = {ctx}{max_hint}, e.g. 8k, 16k, 32k, 64k]: "
                    ).strip()
                except EOFError:
                    ctx_raw = ""
                if ctx_raw:
                    parsed = parse_context_value(ctx_raw)
                    if parsed is not None:
                        ctx = parsed
                        selected_fit = estimate_fit(selected_meta, hw, context_length=ctx, kv_cache_type=kv_cache_type)
                    else:
                        print(f"  Ignoring invalid context '{ctx_raw}'; keeping {ctx}.")
                break
    else:
        print(
            "Error: No model specified in non-interactive mode. "
            "Why: stdin is not a TTY and --model was omitted. "
            "Fix: pass --model <name|path>, --list, or --interactive.",
            file=sys.stderr,
        )
        return 2

    assert selected_meta is not None and selected_fit is not None

    if llama_path is None:
        print(
            "Error: llama-server executable not found. "
            "Why: neither PATH nor LM Studio backends contained llama-server. "
            "Fix: install llama.cpp (https://github.com/ggml-org/llama.cpp/releases) or pass --llama-server <path>.",
            file=sys.stderr,
        )
        return 1

    try:
        gpu_layers = _parse_gpu_layers_arg(args.gpu_layers, selected_fit.recommended_gpu_layers)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    # Only stop an existing tracked server AFTER the user has confirmed their new choice.
    stop_server(host=host, port=port, stop_all_llama_servers=args.stop_all)

    if not is_loopback_host(host):
        print(
            f"Warning: Binding llama-server to non-loopback host '{host}' without authentication.",
            file=sys.stderr,
        )

    print(
        f"\nStarting '{selected_meta.display_name}' "
        f"(ctx={ctx}, ngl={gpu_layers}, est. {selected_fit.total_gb:.1f} GB, {selected_fit.status_label})..."
    )
    try:
        handle = start_server(
            llama_path,
            selected_meta.path,
            selected_meta.display_name,
            ctx=ctx,
            gpu_layers=gpu_layers,
            host=host,
            port=port,
            alias=alias,
            wait_ready_seconds=0.0 if args.no_wait else 45.0,
            flash_attn=args.flash_attn,
            kv_cache_type=kv_cache_type,
            extra_args=tuple(args.server_args or ()),
        )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # Persist last model & context for next click
    updated_cfg = replace(
        cfg,
        default_ctx=ctx,
        default_port=port,
        default_host=host,
        alias=alias,
        kv_cache_type=kv_cache_type,
        last_model=str(selected_meta.path),
    )
    try:
        save_config(updated_cfg, path=args.config)
    except OSError as exc:
        print(f"Warning: could not save preferences: {exc}", file=sys.stderr)

    sync_note = ""
    if cfg.sync_opencode and not args.no_sync:
        synced, msg = sync_opencode_config(
            selected_meta.display_name,
            ctx=ctx,
            alias=alias,
            host=host,
            port=port,
            config_path=Path(args.opencode_config).expanduser() if args.opencode_config else None,
            reload_client=not args.no_reload,
        )
        if synced:
            sync_note = f"  Client sync: {msg}"
        else:
            print(f"Warning: client sync skipped: {msg}", file=sys.stderr)

    if handle.models and alias not in handle.models:
        print(
            f"Warning: /v1/models lists {', '.join(handle.models)} but the requested alias is '{alias}'.",
            file=sys.stderr,
        )
    status_tag = green("Ready!") if handle.ready else "Started (still loading model)!"
    print(f"\n{status_tag}")
    print(f"  OpenAI API : http://{format_url_host(handle.host)}:{handle.port}/v1  (model: {handle.alias})")
    print(f"  Web UI     : http://{format_url_host(handle.host)}:{handle.port}")
    print(f"  PID / Log  : {handle.pid}  |  {handle.log_path}")
    if sync_note:
        print(sync_note)

    if args.open_ui:
        if handle.ready:
            webbrowser.open_new_tab(f"http://{format_url_host(handle.host)}:{handle.port}")
        else:
            print("  Web UI not opened automatically because server is still loading (--no-wait).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
