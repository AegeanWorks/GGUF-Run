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
from gguf_run.client_sync import sync_opencode_config
from gguf_run.config import AppConfig, load_config, save_config
from gguf_run.discovery import discover_gguf_models, find_llama_server, suggest_model_dirs
from gguf_run.fit import FitEstimate, estimate_fit
from gguf_run.gguf_meta import GgufMetadata
from gguf_run.hardware import HardwareInfo, detect_hardware
from gguf_run.server import get_server_status, start_server, stop_server


def parse_context_value(raw: str) -> Optional[int]:
    """Parse context token counts such as '16384', '16k', or '32K'."""
    text = raw.strip().lower()
    if not text:
        return None
    multiplier = 1
    if text.endswith("k"):
        multiplier = 1024
        text = text[:-1].strip()
    if not text.isdigit():
        return None
    value = int(text) * multiplier
    return value if value >= 512 else None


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
    return text[: max(1, width - 1)] + "…"


def _pick_folder_dialog() -> Optional[str]:
    """Open a native OS folder picker via tkinter if available."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(title="Select folder containing GGUF models")
        root.destroy()
        return selected or None
    except Exception:
        return None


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
        default_hint = f" [Enter = 1]" if suggestions else ""
        try:
            answer = input(f"Models folder{default_hint}: ").strip()
        except EOFError:
            return cfg

        chosen: Optional[Path] = None
        if not answer and suggestions:
            chosen = suggestions[0]
        elif answer.lower() == "b":
            picked = _pick_folder_dialog()
            if picked:
                chosen = Path(picked)
            else:
                print("  No folder selected (or GUI dialog unavailable). Paste a path instead.")
                continue
        elif answer.isdigit() and 1 <= int(answer) <= len(suggestions):
            chosen = suggestions[int(answer) - 1]
        else:
            cleaned = answer.strip('"').strip("'")
            candidate = Path(cleaned).expanduser()
            if candidate.is_dir():
                chosen = candidate
            else:
                print(f"  Folder not found: {candidate}")
                continue

        if chosen is not None:
            resolved = str(chosen.resolve())
            existing = list(cfg.models_dirs)
            if resolved not in existing:
                existing.insert(0, resolved)
            new_cfg = replace(cfg, models_dirs=tuple(existing))
            save_config(new_cfg, path=config_path)
            print(f"  Saved models folder: {resolved}")
            return new_cfg


def _print_hardware_banner(hw: HardwareInfo, llama_path: Optional[Path]) -> None:
    gpu_label = hw.gpu_name or ("GPU" if hw.total_vram_gb > 0 else "No GPU detected")
    vram_str = (
        f"{hw.free_vram_gb:.1f} / {hw.total_vram_gb:.1f} GB free"
        if hw.total_vram_gb > 0
        else "unavailable (CPU mode)"
    )
    print("")
    print(f"GGUF-Run v{__version__}")
    print(
        f"  RAM: {hw.free_ram_gb:.1f} / {hw.total_ram_gb:.1f} GB free    "
        f"{gpu_label}: {vram_str}"
    )
    if llama_path:
        print(f"  Engine: {llama_path}")
    else:
        print("  Engine: llama-server not found (install llama.cpp or pass --llama-server)")


def _print_models_table(
    rows: list[tuple[GgufMetadata, FitEstimate]],
    ctx: int,
    last_model: Optional[str] = None,
) -> None:
    print("")
    print(f"Discovered {len(rows)} GGUF model(s)  (estimated VRAM at ctx={ctx}):")
    header = (
        f"  {'#':<4} {'Model':<36} {'Quant':<8} {'Size':>7} "
        f"{'VRAM~':>7} {'MaxCtx':>7}  {'Fit'}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for idx, (meta, fit) in enumerate(rows, start=1):
        marker = "*" if last_model and str(meta.path) == last_model else " "
        quant = meta.quantization or "-"
        kv_mark = "" if fit.exact_kv else "~"
        print(
            f" {marker}[{idx:>2}] {_truncate(meta.display_name, 36):<36} "
            f"{_truncate(quant, 8):<8} {fit.weights_gb:>6.1f}G "
            f"{kv_mark}{fit.total_gb:>5.1f}G {format_ctx(fit.max_fit_context):>7}  {fit.status_label}"
        )


def resolve_model_choice(
    query: str,
    models: list[GgufMetadata],
) -> Optional[GgufMetadata]:
    """Resolve a 1-based index, exact path, or case-insensitive substring match."""
    cleaned = query.strip().strip('"').strip("'")
    if not cleaned:
        return None
    if cleaned.isdigit():
        idx = int(cleaned)
        if 1 <= idx <= len(models):
            return models[idx - 1]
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
    parser.add_argument("--stop", action="store_true", help="Stop the running llama-server.")
    parser.add_argument(
        "--no-sync",
        action="store_true",
        help="Skip optional OpenCode / T3 Code config sync.",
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
        "--interactive",
        "-i",
        action="store_true",
        help="Run the interactive model & context picker.",
    )
    return parser


def _parse_gpu_layers_arg(raw: str, recommended: int) -> int:
    if raw.strip().lower() == "auto":
        return recommended
    try:
        val = int(raw)
        return max(0, val)
    except ValueError as exc:
        raise ValueError(
            f"Invalid --gpu-layers value '{raw}'. "
            "Why: expected an integer or 'auto'. Fix: pass e.g. --gpu-layers 99 or --gpu-layers auto."
        ) from exc


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = load_config(path=args.config)
    host = args.host or cfg.default_host
    port = args.port or cfg.default_port
    alias = args.alias or cfg.alias

    if args.status:
        status = get_server_status(host=host, port=port)
        if args.as_json:
            print(json.dumps(status, indent=2))
        else:
            if status["running"]:
                state_word = "ready" if status["ready"] else status["health"]
                print(
                    f"Running ({state_word}): {status.get('model_name') or 'llama-server'} "
                    f"on http://{status['host']}:{status['port']}/v1 (PID {status.get('pid')})"
                )
            else:
                print(f"Stopped: no llama-server responding on http://{host}:{port}")
        return 0

    if args.stop:
        stopped = stop_server(host=host, port=port, stop_all_llama_servers=True)
        if stopped:
            print(f"Stopped llama-server (PID {', '.join(str(p) for p in stopped)}).")
        else:
            print("Stopped any running llama-server processes.")
        return 0

    ctx = cfg.default_ctx
    if args.ctx:
        parsed_ctx = parse_context_value(args.ctx)
        if parsed_ctx is None:
            print(
                f"Error: Invalid --ctx '{args.ctx}'. "
                "Why: context must be >= 512 tokens (e.g. 8192 or 16k). "
                "Fix: pass a valid integer or '<N>k'.",
                file=sys.stderr,
            )
            return 2
        ctx = parsed_ctx

    dirs = [Path(d) for d in (args.models_dirs or cfg.models_dirs)]
    if args.models_dirs and args.save_dir:
        merged = tuple(dict.fromkeys([str(Path(d).expanduser().resolve()) for d in dirs]))
        cfg = replace(cfg, models_dirs=merged)
        save_config(cfg, path=args.config)

    interactive_mode = args.interactive or (
        not args.list and not args.model and sys.stdin.isatty()
    )

    if not dirs:
        if interactive_mode:
            cfg = _prompt_models_dirs(cfg, args.config)
            dirs = [Path(d) for d in cfg.models_dirs]
        else:
            suggested = suggest_model_dirs()
            if suggested:
                dirs = suggested

    llama_path = find_llama_server(args.llama_server or cfg.llama_server_path)
    hw = detect_hardware(llama_path)
    models = discover_gguf_models(dirs)
    rows = [(m, estimate_fit(m, hw, context_length=ctx)) for m in models]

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
                "models": [
                    {
                        "name": m.display_name,
                        "path": str(m.path),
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

    selected_meta: Optional[GgufMetadata] = None
    selected_fit: Optional[FitEstimate] = None

    if args.model:
        selected_meta = resolve_model_choice(args.model, models)
        if selected_meta is None:
            print(
                f"Error: Could not match model '{args.model}'. "
                "Why: no discovered GGUF matched uniquely and path does not exist. "
                "Fix: run `gguf-run --list` to see available models or pass a full .gguf path.",
                file=sys.stderr,
            )
            return 2
        selected_fit = estimate_fit(selected_meta, hw, context_length=ctx)
    elif interactive_mode:
        while True:
            _print_hardware_banner(hw, llama_path)
            if not rows:
                print("\nNo .gguf files found in:", ", ".join(str(d) for d in dirs) or "(none)")
                cfg = _prompt_models_dirs(cfg, args.config)
                dirs = [Path(d) for d in cfg.models_dirs]
                models = discover_gguf_models(dirs)
                rows = [(m, estimate_fit(m, hw, context_length=ctx)) for m in models]
                if not rows:
                    print("Still no .gguf files found. Exiting.")
                    return 1

            _print_models_table(rows, ctx=ctx, last_model=cfg.last_model)
            print("")
            default_idx: Optional[int] = None
            if cfg.last_model:
                for idx, (m, _f) in enumerate(rows, start=1):
                    if str(m.path) == cfg.last_model:
                        default_idx = idx
                        break
            hint = f" [Enter = {default_idx}]" if default_idx else ""
            try:
                choice = input(
                    f"Pick model (1-{len(rows)}, name, 'p' to change folder, 'q' to quit){hint}: "
                ).strip()
            except EOFError:
                return 0

            if choice.lower() in ("q", "quit", "exit"):
                return 0
            if choice.lower() in ("p", "path", "dir"):
                cfg = _prompt_models_dirs(cfg, args.config)
                dirs = [Path(d) for d in cfg.models_dirs]
                models = discover_gguf_models(dirs)
                rows = [(m, estimate_fit(m, hw, context_length=ctx)) for m in models]
                continue
            if not choice and default_idx is not None:
                choice = str(default_idx)

            selected_meta = resolve_model_choice(choice, models)
            if selected_meta is None:
                print(f"  Unknown selection '{choice}'. Try a number 1-{len(rows)}.")
                continue

            selected_fit = estimate_fit(selected_meta, hw, context_length=ctx)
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
                    selected_fit = estimate_fit(selected_meta, hw, context_length=ctx)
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

    # Only stop an existing server AFTER the user has confirmed their new choice.
    stop_server(host=host, port=port, stop_all_llama_servers=True)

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
        )
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # Persist last model & context for next click
    updated_cfg = replace(
        cfg,
        default_ctx=ctx,
        default_port=port,
        default_host=host,
        alias=alias,
        last_model=str(selected_meta.path),
    )
    try:
        save_config(updated_cfg, path=args.config)
    except OSError:
        pass

    sync_note = ""
    if cfg.sync_opencode and not args.no_sync:
        synced, msg = sync_opencode_config(selected_meta.display_name, ctx=ctx, alias=alias)
        if synced:
            sync_note = f"  Client sync: {msg}"

    status_tag = "Ready!" if handle.ready else "Started (still loading model)!"
    print(f"\n{status_tag}")
    print(f"  OpenAI API : http://{handle.host}:{handle.port}/v1  (model: {handle.alias})")
    print(f"  Web UI     : http://{handle.host}:{handle.port}")
    print(f"  PID / Log  : {handle.pid}  |  {handle.log_path}")
    if sync_note:
        print(sync_note)

    if args.open_ui and handle.ready:
        webbrowser.open_new_tab(f"http://{handle.host}:{handle.port}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
