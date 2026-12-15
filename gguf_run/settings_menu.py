"""Interactive settings menu for gguf-run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from gguf_run.config import AppConfig, default_config_path, save_config
from gguf_run.discovery import find_llama_server, suggest_model_dirs
from gguf_run.hf_lookup import default_hf_cache_path


def run_first_run_setup(
    cfg: AppConfig,
    *,
    config_path: Optional[Path] = None,
    browse_folder_fn: Optional[Callable[[], Optional[str]]] = None,
    parse_ctx_fn: Optional[Callable[[str], Optional[int]]] = None,
    suggest_dirs_fn: Optional[Callable[[], list[Path]]] = None,
    find_engine_fn: Optional[Callable[[Optional[str]], Optional[Path]]] = None,
) -> AppConfig:
    """Guided 4-step first-run setup wizard (Enter accepts smart defaults at each step)."""
    eff_config_path = config_path or default_config_path()
    suggestions = (suggest_dirs_fn or suggest_model_dirs)()
    detected_engine = (find_engine_fn or find_llama_server)(cfg.llama_server_path)

    print("")
    print("=================================================================")
    print("  Welcome to GGUF-Run -- First-Time Setup")
    print("=================================================================")

    # Step 1: Models folder
    print("\n[Step 1/4] Where are your GGUF models stored? (subfolders are scanned automatically)")
    if cfg.models_dirs:
        print(f"  Current: {', '.join(cfg.models_dirs)}")
    if suggestions:
        for idx, folder in enumerate(suggestions, start=1):
            print(f"  [{idx}] {folder}")
    print("  Type a folder path, pick a number above, or type 'b' to browse.")

    chosen_dirs = cfg.models_dirs
    while True:
        if cfg.models_dirs:
            hint = " [Enter = keep current]"
        elif suggestions:
            hint = " [Enter = 1]"
        else:
            hint = ""
        try:
            ans = input(f"  Models folder{hint}: ").strip()
        except EOFError:
            return cfg

        if not ans:
            if cfg.models_dirs:
                break
            if suggestions:
                chosen_dirs = (str(suggestions[0].resolve()),)
                break
            print("  Please enter a folder path or type 'b' to browse.")
            continue
        if ans.lower() in ("b", "browse") and browse_folder_fn is not None:
            picked = browse_folder_fn()
            if picked:
                chosen_dirs = (str(Path(picked).expanduser().resolve()),)
                print(f"  Selected: {chosen_dirs[0]}")
                break
            print("  No folder selected. Paste a path instead.")
            continue
        if ans.isdigit() and 1 <= int(ans) <= len(suggestions):
            chosen_dirs = (str(suggestions[int(ans) - 1].resolve()),)
            break
        candidate = Path(ans.strip('"').strip("'")).expanduser()
        if candidate.is_dir():
            chosen_dirs = (str(candidate.resolve()),)
            break
        print(f"  Folder not found: {candidate}")

    # Step 2: llama-server binary
    print("\n[Step 2/4] llama-server engine")
    if detected_engine:
        print(f"  Auto-detected: {detected_engine}")
    else:
        print("  Not found automatically (install llama.cpp or LM Studio, or paste path below).")
    chosen_engine = cfg.llama_server_path
    try:
        eng_ans = input("  Path to llama-server [Enter = auto-detect]: ").strip()
    except EOFError:
        eng_ans = ""
    if eng_ans and eng_ans.lower() != "auto":
        cand_exe = Path(eng_ans.strip('"').strip("'")).expanduser()
        if cand_exe.is_file():
            chosen_engine = str(cand_exe.resolve())
        else:
            print(f"  File not found ({cand_exe}); keeping auto-detect.")
            chosen_engine = None
    elif eng_ans.lower() == "auto":
        chosen_engine = None

    # Step 3: Default context size
    print(f"\n[Step 3/4] Default context size (current: {cfg.default_ctx})")
    chosen_ctx = cfg.default_ctx
    try:
        ctx_ans = input(f"  Context tokens [Enter = {cfg.default_ctx}, e.g. 8k, 16k, 32k]: ").strip()
    except EOFError:
        ctx_ans = ""
    if ctx_ans:
        parsed = (
            parse_ctx_fn(ctx_ans)
            if parse_ctx_fn is not None
            else (int(ctx_ans) if ctx_ans.isdigit() else None)
        )
        if parsed is not None and parsed >= 512:
            chosen_ctx = parsed
        else:
            print(f"  Ignoring invalid context '{ctx_ans}'; keeping {chosen_ctx}.")

    # Step 4: Hugging Face metadata & client sync
    print("\n[Step 4/4] Online model info & client sync")
    chosen_hf = cfg.hf_lookup
    try:
        hf_ans = input(
            f"  Look up model types on Hugging Face (cached locally)? [Y/n] (current {'Y' if chosen_hf else 'N'}): "
        ).strip().lower()
    except EOFError:
        hf_ans = ""
    if hf_ans in ("n", "no", "off", "false"):
        chosen_hf = False
    elif hf_ans in ("y", "yes", "on", "true"):
        chosen_hf = True

    updated = replace(
        cfg,
        models_dirs=chosen_dirs,
        llama_server_path=chosen_engine,
        default_ctx=chosen_ctx,
        hf_lookup=chosen_hf,
        setup_complete=True,
    )
    save_config(updated, path=eff_config_path)
    print(f"\nSetup complete! Saved to {eff_config_path}\n", flush=True)
    return updated


def prompt_main_menu_action(
    cfg: AppConfig,
    server_status: dict[str, Any],
) -> str:
    """Display the interactive Main Menu and return the chosen action key."""
    print("")
    if server_status.get("running"):
        state_word = "ready" if server_status.get("ready") else str(server_status.get("health", "running"))
        model_label = server_status.get("model_name") or "llama-server"
        print(
            f"  Server: RUNNING ({state_word}) -- {model_label} "
            f"at http://{server_status['host']}:{server_status['port']}/v1"
        )
    else:
        print(f"  Server: stopped (port {cfg.default_port})")

    has_last = bool(cfg.last_model and Path(cfg.last_model).is_file())
    last_label = Path(cfg.last_model).stem if has_last and cfg.last_model else "(none yet)"

    print("")
    print("Main Menu")
    print("  -----------------------------------------------------------------")
    print("  [1] Launch / Switch Model  (scan GGUF models & VRAM fit)")
    if has_last:
        print(f"  [2] Quick-Launch Last      ({last_label}, ctx={cfg.default_ctx})")
    else:
        print("  [2] Quick-Launch Last      (none yet)")
    print("  [3] Server Status")
    print("  [4] Stop Running Server")
    print("  [5] Settings")
    print("  [6] First-Time Setup")
    print("  [0] Exit")

    while True:
        try:
            raw = input("Choose an option [Enter = 1]: ").strip().lower()
        except EOFError:
            return "quit"
        if raw in ("", "1", "l", "launch"):
            return "launch"
        if raw in ("2", "r", "last", "quick"):
            return "quick"
        if raw in ("3", "status"):
            return "status"
        if raw in ("4", "stop"):
            return "stop"
        if raw in ("5", "s", "settings"):
            return "settings"
        if raw in ("6", "setup"):
            return "setup"
        if raw in ("0", "q", "quit", "exit"):
            return "quit"
        print(f"  Unknown option '{raw}'. Enter 0-6.")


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
