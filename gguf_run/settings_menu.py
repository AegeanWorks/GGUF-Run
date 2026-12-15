"""Interactive settings menu for gguf-run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Callable, Optional

from gguf_run.config import AppConfig, default_config_path, save_config
from gguf_run.hf_lookup import default_hf_cache_path


def _on_off(flag: bool) -> str:
    return "ON" if flag else "OFF"


def _print_settings(cfg: AppConfig, config_path: Path) -> None:
    dirs_display = ", ".join(cfg.models_dirs) if cfg.models_dirs else "(not set)"
    engine_display = cfg.llama_server_path or "auto-detect"
    print("")
    print(f"Settings  ({config_path})")
    print("  -----------------------------------------------------------------")
    print(f"  [1] Models folder(s)         : {dirs_display}")
    print(f"  [2] llama-server binary      : {engine_display}")
    print(f"  [3] Default context tokens   : {cfg.default_ctx}")
    print(f"  [4] Bind host & port         : {cfg.default_host}:{cfg.default_port}")
    print(f"  [5] Model alias              : {cfg.alias}")
    print(f"  [6] OpenCode/T3 auto-sync    : {_on_off(cfg.sync_opencode)}")
    print(f"  [7] Hugging Face metadata    : {_on_off(cfg.hf_lookup)}")
    print("  [8] Clear Hugging Face cache")
    print("  [0] Back to model list")


def run_settings_menu(
    cfg: AppConfig,
    *,
    config_path: Optional[Path] = None,
    browse_folder_fn: Optional[Callable[[], Optional[str]]] = None,
    parse_ctx_fn: Optional[Callable[[str], Optional[int]]] = None,
    hf_cache_path: Optional[Path] = None,
) -> AppConfig:
    """Display and handle the interactive settings menu, saving every change atomically."""
    eff_config_path = config_path or default_config_path()
    eff_cache_path = hf_cache_path or default_hf_cache_path()
    current = cfg

    while True:
        _print_settings(current, eff_config_path)
        try:
            choice = input("Select setting (1-8, or Enter/0 to go back): ").strip().lower()
        except EOFError:
            return current

        if choice in ("", "0", "b", "back", "q", "quit"):
            return current

        if choice == "1":
            try:
                raw = input(
                    "  Enter folder path, 'b' to browse, or '+ <path>' to add another: "
                ).strip()
            except EOFError:
                continue
            if not raw:
                continue
            if raw.lower() in ("b", "browse") and browse_folder_fn is not None:
                picked = browse_folder_fn()
                if picked:
                    resolved = str(Path(picked).expanduser().resolve())
                    current = replace(current, models_dirs=(resolved,))
                    save_config(current, path=eff_config_path)
                    print(f"  Saved models folder: {resolved}")
                else:
                    print("  No folder selected.")
                continue
            add_mode = raw.startswith("+")
            path_str = raw[1:].strip() if add_mode else raw
            candidate = Path(path_str.strip('"').strip("'")).expanduser()
            if not candidate.is_dir():
                print(f"  Folder not found: {candidate}")
                continue
            resolved = str(candidate.resolve())
            if add_mode:
                updated_dirs = tuple(dict.fromkeys([*current.models_dirs, resolved]))
            else:
                updated_dirs = (resolved,)
            current = replace(current, models_dirs=updated_dirs)
            save_config(current, path=eff_config_path)
            print(f"  Saved models folder(s): {', '.join(current.models_dirs)}")

        elif choice == "2":
            try:
                raw = input("  Path to llama-server (or 'auto' to reset): ").strip()
            except EOFError:
                continue
            if not raw:
                continue
            if raw.lower() == "auto":
                current = replace(current, llama_server_path=None)
                save_config(current, path=eff_config_path)
                print("  Reset llama-server to auto-detect.")
                continue
            candidate = Path(raw.strip('"').strip("'")).expanduser()
            if not candidate.is_file():
                print(f"  File not found: {candidate}")
                continue
            current = replace(current, llama_server_path=str(candidate.resolve()))
            save_config(current, path=eff_config_path)
            print(f"  Saved llama-server path: {current.llama_server_path}")

        elif choice == "3":
            try:
                raw = input(f"  Default context [current {current.default_ctx}, e.g. 8k, 16k, 32k]: ").strip()
            except EOFError:
                continue
            if not raw:
                continue
            parsed = parse_ctx_fn(raw) if parse_ctx_fn is not None else (int(raw) if raw.isdigit() else None)
            if parsed is None or parsed < 512:
                print(f"  Invalid context '{raw}' (must be >= 512).")
                continue
            current = replace(current, default_ctx=parsed)
            save_config(current, path=eff_config_path)
            print(f"  Saved default context: {current.default_ctx}")

        elif choice == "4":
            try:
                raw = input(
                    f"  Host:Port or Port [current {current.default_host}:{current.default_port}]: "
                ).strip()
            except EOFError:
                continue
            if not raw:
                continue
            new_host = current.default_host
            port_part = raw
            if ":" in raw:
                host_part, port_part = raw.rsplit(":", 1)
                if host_part.strip():
                    new_host = host_part.strip()
            if not port_part.isdigit() or not (1 <= int(port_part) <= 65535):
                print(f"  Invalid port '{port_part}' (expected 1-65535).")
                continue
            current = replace(current, default_host=new_host, default_port=int(port_part))
            save_config(current, path=eff_config_path)
            print(f"  Saved endpoint: {current.default_host}:{current.default_port}")

        elif choice == "5":
            try:
                raw = input(f"  Model alias [current {current.alias}]: ").strip()
            except EOFError:
                continue
            if not raw:
                continue
            current = replace(current, alias=raw)
            save_config(current, path=eff_config_path)
            print(f"  Saved model alias: {current.alias}")

        elif choice == "6":
            current = replace(current, sync_opencode=not current.sync_opencode)
            save_config(current, path=eff_config_path)
            print(f"  OpenCode/T3 auto-sync is now {_on_off(current.sync_opencode)}.")

        elif choice == "7":
            current = replace(current, hf_lookup=not current.hf_lookup)
            save_config(current, path=eff_config_path)
            print(f"  Hugging Face metadata lookup is now {_on_off(current.hf_lookup)}.")

        elif choice == "8":
            try:
                if eff_cache_path.is_file():
                    eff_cache_path.unlink()
                    print(f"  Cleared Hugging Face cache ({eff_cache_path}).")
                else:
                    print("  Hugging Face cache is already empty.")
            except OSError as exc:
                print(f"  Could not clear cache: {exc}")

        else:
            print(f"  Unknown option '{choice}'. Enter 0-8.")
