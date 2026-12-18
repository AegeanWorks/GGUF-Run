"""Interactive first-run setup wizard, main menu, and settings menu for gguf-run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

from gguf_run import __version__
from gguf_run.client_sync import get_opencode_integration_status, install_opencode_integration
from gguf_run.config import AppConfig, default_config_path, save_config
from gguf_run.discovery import find_llama_server, suggest_model_dirs
from gguf_run.hf_lookup import default_hf_cache_path
from gguf_run.tui import (
    bold,
    clear_screen,
    cyan,
    dim,
    green,
    render_banner,
    render_box,
    yellow,
)
from gguf_run.validation import (
    MAX_CONTEXT_TOKENS,
    MIN_CONTEXT_TOKENS,
    format_url_host,
    parse_host_port_input,
    parse_kv_cache_type,
    to_int_strict,
    validate_alias,
)

OC_CONFIG_ERROR_STATUSES = ("invalid_json", "invalid_config", "unsupported_schema", "read_error")


def _on_off(flag: bool) -> str:
    return green("ON") if flag else dim("OFF")


def _save_with_notice(
    candidate: AppConfig,
    path: Path,
    current: AppConfig,
    ok_notice: str,
) -> tuple[AppConfig, str]:
    """Persist `candidate`; on OSError keep `current` and report the failure."""
    try:
        save_config(candidate, path=path)
    except OSError as exc:
        return current, f"Could not save settings: {exc}"
    return candidate, ok_notice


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

    clear_screen()
    for line in render_banner(__version__, "First-Time Setup Wizard"):
        print(line)
    print("")

    # Step 1: Models folder
    step1_lines = [
        "Where are your GGUF models stored? (subfolders are scanned automatically)",
    ]
    if cfg.models_dirs:
        step1_lines.append(f"Current: {', '.join(cfg.models_dirs)}")
    if suggestions:
        for idx, folder in enumerate(suggestions, start=1):
            step1_lines.append(f"  [{idx}] {folder}")
    step1_lines.append("Type a folder path, pick a number, or type 'b' to browse.")
    for line in render_box("Step 1/4 -- Models Folder", step1_lines):
        print(line)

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
        selected_idx = to_int_strict(ans)
        if selected_idx is not None and 1 <= selected_idx <= len(suggestions):
            chosen_dirs = (str(suggestions[selected_idx - 1].resolve()),)
            break
        cleaned_path = ans.strip('"').strip("'")
        if not cleaned_path:
            print("  Folder path cannot be empty.")
            continue
        candidate = Path(cleaned_path).expanduser()
        if candidate.is_dir():
            chosen_dirs = (str(candidate.resolve()),)
            break
        print(f"  Folder not found: {candidate}")

    # Step 2: llama-server binary
    print("")
    step2_lines = [
        f"Auto-detected: {detected_engine}"
        if detected_engine
        else "Not found automatically (install llama.cpp or LM Studio, or paste path below)."
    ]
    for line in render_box("Step 2/4 -- llama-server Engine", step2_lines):
        print(line)
    chosen_engine = cfg.llama_server_path
    engine_hint = "[Enter = keep current]" if cfg.llama_server_path else "[Enter = auto-detect]"
    try:
        eng_ans = input(f"  Path to llama-server {engine_hint}: ").strip()
    except EOFError:
        return cfg
    if eng_ans and eng_ans.lower() != "auto":
        cand_exe = Path(eng_ans.strip('"').strip("'")).expanduser()
        if cand_exe.is_file():
            chosen_engine = str(cand_exe.resolve())
        elif cfg.llama_server_path:
            print(f"  File not found ({cand_exe}); keeping current path: {cfg.llama_server_path}.")
        else:
            print(f"  File not found ({cand_exe}); keeping auto-detect.")
            chosen_engine = None
    elif eng_ans.lower() == "auto":
        chosen_engine = None

    # Step 3: Default context size
    print("")
    for line in render_box(
        "Step 3/4 -- Default Context",
        [f"Current default: {cfg.default_ctx} tokens (supports shorthand like 8k, 16k, 32k, 64k)."],
    ):
        print(line)
    chosen_ctx = cfg.default_ctx
    try:
        ctx_ans = input(f"  Context tokens [Enter = {cfg.default_ctx}]: ").strip()
    except EOFError:
        return cfg
    if ctx_ans:
        parsed = (
            parse_ctx_fn(ctx_ans)
            if parse_ctx_fn is not None
            else to_int_strict(ctx_ans)
        )
        if parsed is not None and MIN_CONTEXT_TOKENS <= parsed <= MAX_CONTEXT_TOKENS:
            chosen_ctx = parsed
        else:
            print(f"  Ignoring invalid context '{ctx_ans}'; keeping {chosen_ctx}.")

    # Step 4: Hugging Face metadata & OpenCode / T3 integration
    print("")
    for line in render_box(
        "Step 4/4 -- Hugging Face Info & OpenCode / T3 Integration",
        [
            "Hugging Face lookup enriches model types (chat/code/vision/reason) and caches locally.",
            "OpenCode integration adds one reusable 'local-model' entry so every loaded GGUF works in T3 Code.",
        ],
    ):
        print(line)
    chosen_hf = cfg.hf_lookup
    try:
        hf_ans = input(
            f"  Enable Hugging Face model-type lookup? [Y/n] (current {'Y' if chosen_hf else 'N'}): "
        ).strip().lower()
    except EOFError:
        return cfg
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
    try:
        save_config(updated, path=eff_config_path)
    except OSError as exc:
        print(f"  Warning: could not save config ({exc}); using these settings for this session only.")
    return updated


def prompt_main_menu_action(
    cfg: AppConfig,
    server_status: dict[str, Any],
    *,
    hw_lines: Optional[list[str]] = None,
    notice: Optional[str] = None,
    opencode_status: Optional[dict[str, Any]] = None,
) -> str:
    """Clear screen, render the boxed ASCII Main Menu, and return the chosen action key."""
    clear_screen()
    for line in render_banner(__version__):
        print(line)
    print("")

    status_lines: list[str] = []
    if hw_lines:
        status_lines.extend(hw_lines)

    if server_status.get("running"):
        state_word = "ready" if server_status.get("ready") else str(server_status.get("health", "running"))
        model_label = server_status.get("model_name") or "llama-server"
        status_lines.append(
            f"Server  : {green('RUNNING')} ({state_word}) -- {bold(model_label)} "
            f"@ http://{format_url_host(str(server_status['host']))}:{server_status['port']}/v1"
        )
    else:
        status_lines.append(f"Server  : {dim('STOPPED')} (port {cfg.default_port})")

    oc = (
        opencode_status
        if opencode_status is not None
        else get_opencode_integration_status(
            alias=cfg.alias, host=cfg.default_host, port=cfg.default_port
        )
    )
    oc_config_error = oc.get("status") in OC_CONFIG_ERROR_STATUSES
    if oc.get("installed"):
        if oc.get("endpoint_mismatch"):
            status_lines.append(
                f"OpenCode: {yellow('ENDPOINT MISMATCH')} (provider '{oc['provider_key']}' has "
                f"{oc.get('base_url') or 'no baseURL'}, expected {oc.get('expected_base_url')}; press [6] to re-link)"
            )
        else:
            status_lines.append(
                f"OpenCode: {green('CONNECTED')} (provider '{oc['provider_key']}' -> model '{cfg.alias}')"
            )
        if oc.get("duplicate_matches"):
            status_lines.append(
                f"OpenCode: {yellow('duplicate alias')} '{cfg.alias}' exists in multiple providers; sync updates all"
            )
    elif oc_config_error:
        status_lines.append(
            f"OpenCode: {yellow('CONFIG ERROR')} ({oc.get('error') or oc.get('status')})"
        )
    else:
        status_lines.append(
            f"OpenCode: {yellow('NOT LINKED')} (press [6] to enable 1-click local models in T3 Code)"
        )

    from gguf_run.tui import visible_len

    box_width = max(
        76,
        *(visible_len(line) + 2 for line in status_lines),
        *(visible_len(line) + 2 for line in [
            f"  {bold('[1]')} Launch / Switch Model    {dim('(scan GGUF models & VRAM fit)')}",
            f"  {bold('[5]')} Settings                 {dim('(folders, engine, ctx, port, toggles)')}",
        ]),
    )
    for line in render_box("System & Status", status_lines, min_width=box_width):
        print(line)

    if notice:
        print(f"\n  {cyan('>')} {notice}")

    has_last = bool(cfg.last_model and Path(cfg.last_model).is_file())
    last_label = Path(cfg.last_model).stem if has_last and cfg.last_model else "none yet"
    if oc.get("installed"):
        oc_action_hint = "endpoint mismatch -- re-link" if oc.get("endpoint_mismatch") else "connected -- update/sync"
    elif oc_config_error:
        oc_action_hint = "fix opencode.json schema/JSON"
    else:
        oc_action_hint = "1-click setup for T3 Code"

    menu_lines = [
        f"  {bold('[1]')} Launch / Switch Model    {dim('(scan GGUF models & VRAM fit)')}",
        f"  {bold('[2]')} Quick-Launch Last        {dim(f'({last_label}, ctx={cfg.default_ctx})')}",
        f"  {bold('[3]')} Server Status            {dim('(check /health, PID & log)')}",
        f"  {bold('[4]')} Stop Running Server      {dim('(stop tracked llama-server)')}",
        f"  {bold('[5]')} Settings                 {dim('(folders, engine, ctx, port, toggles)')}",
        f"  {bold('[6]')} OpenCode / T3 Bridge     {dim(f'({oc_action_hint})')}",
        f"  {bold('[7]')} First-Time Setup         {dim('(re-run 4-step wizard)')}",
        f"  {bold('[0]')} Exit",
    ]
    print("")
    for line in render_box("Main Menu", menu_lines, min_width=box_width):
        print(line)

    while True:
        try:
            raw = input("\nChoose an option [Enter = 1]: ").strip().lower()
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
        if raw in ("6", "o", "opencode", "t3"):
            return "opencode"
        if raw in ("7", "setup"):
            return "setup"
        if raw in ("0", "q", "quit", "exit"):
            return "quit"
        print(f"  Unknown option '{raw}'. Enter 0-7.")


def _print_settings(cfg: AppConfig, config_path: Path, notice: Optional[str] = None) -> None:
    clear_screen()
    for line in render_banner(__version__, "Settings"):
        print(line)
    print("")

    dirs_display = ", ".join(cfg.models_dirs) if cfg.models_dirs else "(not set)"
    engine_display = cfg.llama_server_path or "auto-detect"
    oc = get_opencode_integration_status(
        alias=cfg.alias, host=cfg.default_host, port=cfg.default_port
    )
    if oc.get("installed"):
        if oc.get("endpoint_mismatch"):
            oc_display = (
                f"{yellow('CONNECTED (endpoint mismatch)')} ({oc['provider_key']}; "
                f"has {oc.get('base_url') or 'none'}, expected {oc.get('expected_base_url')})"
            )
        else:
            oc_display = f"{green('CONNECTED')} ({oc['provider_key']})"
        if oc.get("duplicate_matches"):
            oc_display += f" {yellow('(duplicate alias entries)')}"
    elif oc.get("status") in OC_CONFIG_ERROR_STATUSES:
        oc_display = yellow("config error")
    else:
        oc_display = yellow("not linked")

    lines = [
        f"Config file: {dim(str(config_path))}",
        "",
        f"  {bold('[1]')} Models folder(s)         : {dirs_display}",
        f"  {bold('[2]')} llama-server binary      : {engine_display}",
        f"  {bold('[3]')} Default context tokens   : {cfg.default_ctx}",
        f"  {bold('[4]')} Bind host & port         : {cfg.default_host}:{cfg.default_port}",
        f"  {bold('[5]')} Model alias              : {cfg.alias}",
        f"  {bold('[6]')} OpenCode/T3 auto-sync    : {_on_off(cfg.sync_opencode)}",
        f"  {bold('[7]')} Hugging Face metadata    : {_on_off(cfg.hf_lookup)}",
        f"  {bold('[8]')} Clear Hugging Face cache",
        f"  {bold('[9]')} OpenCode / T3 bridge     : {oc_display}",
        f"  {bold('[10]')} KV cache type            : {cfg.kv_cache_type}",
        f"  {bold('[0]')} Back",
    ]
    for line in render_box("Settings", lines):
        print(line)
    if notice:
        print(f"\n  {cyan('>')} {notice}")


def run_settings_menu(
    cfg: AppConfig,
    *,
    config_path: Optional[Path] = None,
    browse_folder_fn: Optional[Callable[[], Optional[str]]] = None,
    parse_ctx_fn: Optional[Callable[[str], Optional[int]]] = None,
    hf_cache_path: Optional[Path] = None,
) -> AppConfig:
    """Display and handle the interactive settings menu in-place, saving every change atomically."""
    eff_config_path = config_path or default_config_path()
    eff_cache_path = hf_cache_path or default_hf_cache_path()
    current = cfg
    notice: Optional[str] = None

    while True:
        _print_settings(current, eff_config_path, notice=notice)
        notice = None
        try:
            choice = input("\nSelect setting (1-10, or Enter/0 to go back): ").strip().lower()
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
                notice = "Unchanged."
                continue
            if raw.lower() in ("b", "browse") and browse_folder_fn is not None:
                picked = browse_folder_fn()
                if picked:
                    resolved = str(Path(picked).expanduser().resolve())
                    candidate = replace(current, models_dirs=(resolved,))
                    current, notice = _save_with_notice(
                        candidate, eff_config_path, current, f"Saved models folder: {resolved}"
                    )
                else:
                    notice = "No folder selected."
                continue
            add_mode = raw.startswith("+")
            path_str = raw[1:].strip() if add_mode else raw
            cleaned_path = path_str.strip('"').strip("'")
            if not cleaned_path:
                notice = "Folder path cannot be empty."
                continue
            candidate = Path(cleaned_path).expanduser()
            if not candidate.is_dir():
                notice = f"Folder not found: {candidate}"
                continue
            resolved = str(candidate.resolve())
            if add_mode:
                updated_dirs = tuple(dict.fromkeys([*current.models_dirs, resolved]))
            else:
                updated_dirs = (resolved,)
            candidate_cfg = replace(current, models_dirs=updated_dirs)
            current, notice = _save_with_notice(
                candidate_cfg,
                eff_config_path,
                current,
                f"Saved models folder(s): {', '.join(candidate_cfg.models_dirs)}",
            )

        elif choice == "2":
            try:
                raw = input("  Path to llama-server (or 'auto' to reset): ").strip()
            except EOFError:
                continue
            if not raw:
                notice = "Unchanged."
                continue
            if raw.lower() == "auto":
                candidate_cfg = replace(current, llama_server_path=None)
                current, notice = _save_with_notice(
                    candidate_cfg, eff_config_path, current, "Reset llama-server to auto-detect."
                )
                continue
            candidate = Path(raw.strip('"').strip("'")).expanduser()
            if not candidate.is_file():
                notice = f"File not found: {candidate}"
                continue
            candidate_cfg = replace(current, llama_server_path=str(candidate.resolve()))
            current, notice = _save_with_notice(
                candidate_cfg,
                eff_config_path,
                current,
                f"Saved llama-server path: {candidate_cfg.llama_server_path}",
            )

        elif choice == "3":
            try:
                raw = input(f"  Default context [current {current.default_ctx}, e.g. 8k, 16k, 32k]: ").strip()
            except EOFError:
                continue
            if not raw:
                notice = "Unchanged."
                continue
            parsed = parse_ctx_fn(raw) if parse_ctx_fn is not None else to_int_strict(raw)
            if parsed is None or not MIN_CONTEXT_TOKENS <= parsed <= MAX_CONTEXT_TOKENS:
                notice = f"Invalid context '{raw}' (must be {MIN_CONTEXT_TOKENS}-{MAX_CONTEXT_TOKENS})."
                continue
            candidate_cfg = replace(current, default_ctx=parsed)
            current, notice = _save_with_notice(
                candidate_cfg,
                eff_config_path,
                current,
                f"Saved default context: {candidate_cfg.default_ctx}",
            )

        elif choice == "4":
            try:
                raw = input(
                    f"  Host[:port], Port, or bare IPv6 [current {current.default_host}:{current.default_port}]: "
                ).strip()
            except EOFError:
                continue
            if not raw:
                notice = "Unchanged."
                continue
            new_host, new_port, err = parse_host_port_input(
                raw, current_host=current.default_host, current_port=current.default_port
            )
            if err is not None or new_host is None or new_port is None:
                notice = err or "Invalid endpoint."
                continue
            candidate_cfg = replace(current, default_host=new_host, default_port=new_port)
            current, notice = _save_with_notice(
                candidate_cfg,
                eff_config_path,
                current,
                f"Saved endpoint: {candidate_cfg.default_host}:{candidate_cfg.default_port}",
            )

        elif choice == "5":
            try:
                raw = input(f"  Model alias (letters, digits, . _ -) [current {current.alias}]: ").strip()
            except EOFError:
                continue
            if not raw:
                notice = "Unchanged."
                continue
            validated_alias = validate_alias(raw)
            if validated_alias is None:
                notice = (
                    f"Invalid model alias '{raw}' (use letters, digits, '.', '_' or '-')."
                )
                continue
            old_alias = current.alias
            candidate_cfg = replace(current, alias=validated_alias)
            current, notice = _save_with_notice(
                candidate_cfg, eff_config_path, current, f"Saved model alias: {candidate_cfg.alias}"
            )
            if current.alias == validated_alias and validated_alias != old_alias and current.sync_opencode:
                status = get_opencode_integration_status(alias=old_alias)
                if status.get("installed"):
                    try:
                        ok, msg = install_opencode_integration(
                            host=current.default_host,
                            port=current.default_port,
                            ctx=current.default_ctx,
                            alias=validated_alias,
                            previous_alias=old_alias,
                        )
                    except Exception as exc:
                        ok, msg = False, str(exc)
                    sync_text = msg if ok else f"OpenCode sync failed: {msg}"
                    notice = f"{notice}; {sync_text}"

        elif choice == "6":
            candidate_cfg = replace(current, sync_opencode=not current.sync_opencode)
            current, notice = _save_with_notice(
                candidate_cfg,
                eff_config_path,
                current,
                f"OpenCode/T3 auto-sync is now {'ON' if candidate_cfg.sync_opencode else 'OFF'}.",
            )

        elif choice == "7":
            candidate_cfg = replace(current, hf_lookup=not current.hf_lookup)
            current, notice = _save_with_notice(
                candidate_cfg,
                eff_config_path,
                current,
                f"Hugging Face metadata lookup is now {'ON' if candidate_cfg.hf_lookup else 'OFF'}.",
            )

        elif choice == "8":
            try:
                if eff_cache_path.is_file():
                    eff_cache_path.unlink()
                    notice = f"Cleared Hugging Face cache ({eff_cache_path})."
                else:
                    notice = "Hugging Face cache is already empty."
            except OSError as exc:
                notice = f"Could not clear cache: {exc}"

        elif choice == "9":
            try:
                _ok, msg = install_opencode_integration(
                    host=current.default_host,
                    port=current.default_port,
                    ctx=current.default_ctx,
                    alias=current.alias,
                )
            except Exception as exc:
                msg = f"OpenCode / T3 link failed: {exc}"
            notice = msg

        elif choice == "10":
            try:
                raw = input(
                    f"  KV cache type f16|q8_0|q4_0 [current {current.kv_cache_type}]: "
                ).strip()
            except EOFError:
                continue
            if not raw:
                notice = "Unchanged."
                continue
            parsed_kv = parse_kv_cache_type(raw)
            if parsed_kv is None:
                notice = f"Invalid KV cache type '{raw}' (use f16, q8_0 or q4_0)."
                continue
            candidate_cfg = replace(current, kv_cache_type=parsed_kv)
            current, notice = _save_with_notice(
                candidate_cfg,
                eff_config_path,
                current,
                f"Saved KV cache type: {candidate_cfg.kv_cache_type} (q8_0/q4_0 reduces KV memory).",
            )

        else:
            notice = f"Unknown option '{choice}'. Enter 0-10."
