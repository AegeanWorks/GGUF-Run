# Codebase Map & Symbol Catalog 🗺️

> **AUTO-GENERATED & VERIFIED BY `aikit update-kb`**
> This document catalogues source modules, types, and exported functions. See Map Coverage for any stack it does not index.

---

## 📊 Codebase Metrics
- **Total Python Modules**: `28`
- **Total Classes**: `31`
- **Total Top-Level Functions**: `190`
- **Total Class Methods**: `260`
- **Total Source Lines**: `15250`

## 🧭 Map Coverage
- **Indexed**: python (`28` module(s))
- **Not indexed by this map**: none (all source languages are indexed)

---

## 📦 Modules & Exported Symbols

### [`demo.py`](demo.py)
> *Headless scripted drive: prints WORLD-DELTA lines, no input, exits 0.*

**Size**: `44` lines

**Functions:**
- `def _usage()`
- `def _parse_args(argv)`

---

### [`gguf_run/__init__.py`](gguf_run/__init__.py)
> *GGUF-Run: Zero-friction CLI launcher for llama-server with live VRAM fit checking.*

**Size**: `3` lines

---

### [`gguf_run/__main__.py`](gguf_run/__main__.py)
> *Module entry point for `python -m gguf_run`.*

**Size**: `6` lines

---

### [`gguf_run/cli.py`](gguf_run/cli.py)
> *Interactive and scriptable CLI for gguf-run.*

**Size**: `1416` lines

**Functions:**
- `def format_ctx(tokens)` - *Format a context size concisely (e.g., 16384 -> '16k', 131072 -> '128k').*
- `def _truncate(text, width)`
- `def _pick_folder_dialog()` - *Open a native OS folder picker via tkinter if available.*
- `def _save_selected_models_dir(cfg, chosen, config_path)` - *Persist the newly selected models folder and print immediate scan feedback.*
- `def _prompt_models_dirs(cfg, config_path)` - *Guide the user to pick a models directory on first run or when changing paths.*
- `def _hardware_summary_lines(hw, llama_path)`
- `def _print_hardware_banner(hw, llama_path)`
- `def format_models_table(rows, ctx, last_model, *, colorize)` - *Format the discovered models table with exact fixed-width ASCII column alignment.*
- `def _print_models_table(rows, ctx, last_model, *, colorize)`
- `def resolve_model_choice(query, models)` - *Resolve a 1-based index, exact path, or case-insensitive substring match.*
- `def build_parser()`
- `def _parse_gpu_layers_arg(raw, recommended)`
- `def _format_size(size_bytes)`
- `def _choose_hf_files(files, requested, *, interactive)`
- `def _run_hf_download(args, cfg)`
- `def main(argv)`
- `def _main_impl(argv)`

---

### [`gguf_run/client_sync.py`](gguf_run/client_sync.py)
> *Optional auto-detected and one-click client config sync (OpenCode / T3 Code).*

**Size**: `594` lines

**Functions:**
- `def default_opencode_config_path()`
- `def _strip_jsonc(text)` - *Remove // and /* */ comments and trailing commas outside JSON strings.*
- `def _load_config_text(target)` - *Load JSON/JSONC object config plus rewrite metadata.*
- `def _read_json_config(target)` - *Load JSON or JSONC object config; returns (cfg, status, error_message).*
- `def _invalidate_status_cache(target)`
- `def _provider_containers(cfg)`
- `def _provider_options(prov_val)`
- `def _find_alias_providers(cfg, alias)`
- `def _compute_opencode_status(target, alias)`
- `def get_opencode_integration_status(alias, config_path, *, host, port)` - *Inspect whether OpenCode has a reusable local-model provider configured.*
- `def _reload_opencode_client_detail()` - *Run `opencode reload`; returns (reloaded, code, detail).*
- `def _reload_suffix(reloaded, code, detail)`
- `def _prune_alias(cfg, old_alias, new_alias, managed_keys)` - *Drop a renamed alias entry from gguf-run-managed provider blocks only.*
- `def _rewrite_note(target, meta)`
- `def _update_alias_entry(prov_val, entry, *, alias, base_url, ctx, model_name, set_base_url, schema_container)`
- `def _backup_config(target)`
- `def install_opencode_integration(*, host, port, ctx, alias, model_name, provider_key, config_path, reload_client, previous_alias)` - *Install or update a single reusable OpenCode/T3 local provider entry.*
- `def sync_opencode_config(model_name, ctx, alias, *, host, port, config_path, reload_client)` - *Update OpenCode's reusable local model entry (UTF-8, no BOM) if present.*

---

### [`gguf_run/config.py`](gguf_run/config.py)
> *Atomic configuration persistence for gguf-run.*

**Size**: `344` lines

**Classes:**
- `class ConfigVersionError` - *Raised when saving would overwrite a config from a newer gguf-run version.*
- `class AppConfig` - *Persisted user preferences for gguf-run.*
  - Method `.to_dict()`
  - Method `.from_dict(raw)`

**Functions:**
- `def _warn(message)`
- `def default_config_dir()` - *Return the default user config directory for gguf-run.*
- `def default_config_path()` - *Return the default config.json path.*
- `def write_json_atomic(path, payload)` - *Atomically write JSON as UTF-8 (no BOM) with fsync and bounded replace retries.*
- `def _quarantine_corrupt(target)` - *Keep a copy of an unparseable config so the next save cannot erase it.*
- `def load_config(path)` - *Load config from disk, returning defaults if missing or unreadable.*
- `def _migrate_config(raw, from_version)` - *Apply registered migration steps from `from_version` to the current format.*
- `def _existing_format_version(target)`
- `def save_config(cfg, path)` - *Save config atomically (with a `.bak` copy) and return the written path.*

---

### [`gguf_run/discovery.py`](gguf_run/discovery.py)
> *Auto-discovery for llama-server binaries and local GGUF model files.*

**Size**: `283` lines

**Functions:**
- `def _binary_name()`
- `def _backend_priority(path)` - *Rank GPU-accelerated llama-server builds above CPU-only builds, then newest version.*
- `def find_llama_server(configured_path)` - *Locate the best available llama-server executable on this machine.*
- `def is_runnable_gguf(path)` - *Return True if path is a primary runnable GGUF model (not mmproj or incomplete/secondary shard).*
- `def _iter_gguf_files(directory, max_files, max_entries)` - *Walk directory and all subfolders (following symlinks safely) for .gguf files.*
- `def clear_metadata_cache()`
- `def _fallback_metadata(path)` - *Best-effort metadata for a file that could not be read (permission, TOCTOU).*
- `def _read_metadata_cached(path)`
- `def discover_gguf_models(directories)` - *Recursively discover runnable GGUF models across directories and subfolders.*
- `def suggest_model_dirs()` - *Return existing common directories on this machine that contain GGUF files.*

---

### [`gguf_run/fit.py`](gguf_run/fit.py)
> *VRAM and RAM fit estimation for GGUF models using exact KV-cache math.*

**Size**: `213` lines

**Classes:**
- `class FitEstimate` - *Memory footprint and hardware fit verdict for a GGUF model at a target context.*

**Functions:**
- `def kv_bytes_per_elem_for(kv_cache_type)` - *Bytes per KV cache element for f16, q8_0 or q4_0 (unknown -> f16).*
- `def estimate_kv_cache_gb(meta, context_length, kv_bytes_per_elem, kv_cache_type)` - *Estimate KV cache footprint in GB.*
- `def _max_context_for_budget(meta, budget_gb, kv_bytes_per_elem, kv_cache_type)` - *Compute the largest power-of-two/standard context that fits in budget_gb.*
- `def estimate_fit(meta, hw, context_length, kv_bytes_per_elem, kv_cache_type)` - *Evaluate whether a GGUF model fits on the detected hardware at context_length.*

---

### [`gguf_run/gguf_meta.py`](gguf_run/gguf_meta.py)
> *Pure-Python GGUF v2/v3 header reader for fast, offline model metadata extraction.*

**Size**: `694` lines

**Classes:**
- `class _MemoryCursor` - *Minimal read-only file-like cursor over an in-memory header buffer.*
  - Method `.__init__(data)`
  - Method `.read(size)`
  - Method `.tell()`
  - Method `.seek(offset, whence)`
  - Method `.replace_data(data)` - *Swap in a (possibly larger) buffer, keeping the cursor position.*
  - Method `.skip_string_array(count, budget)` - *Advance past `count` length-prefixed strings in one tight loop.*
- `class GgufMetadata` - *Extracted GGUF model metadata used for display and KV-cache VRAM sizing.*
  - Property `.file_size_gb`
  - Property `.effective_head_dim_k`
  - Property `.effective_head_dim_v`
- `class _HeaderBudget` - *Aggregate limits for one GGUF header scan.*
  - Method `.__init__()`
  - Method `.skip(count)`
  - Method `.keep(count)`
  - Method `.element()`
- `class _HeaderParser` - *Resumable in-memory GGUF KV header parser.*
  - Method `.__init__()`
  - Method `.feed(buffer)`

**Functions:**
- `def extract_hf_repo_id(url)` - *Extract 'owner/repo' from a Hugging Face URL if present.*
- `def classify_model_type(name, architecture, filename, pipeline_tag, tags)` - *Classify a GGUF model into a concise role: chat, code, vision, reason, embed, image, audio.*
- `def _read_exact(stream, size)`
- `def _read_u64(stream)`
- `def _read_u32(stream)`
- `def _bounded_seek(stream, offset, end)` - *Seek forward `offset` bytes, refusing to pass `end` (the file size).*
- `def _read_string(stream, *, keep, budget, max_length, end)`
- `def _skip_value(stream, value_type, _depth, budget, end)`
- `def _read_value(stream, value_type, budget, end)`
- `def _is_wanted_key(key)`
- `def _infer_quant_from_filename(path)`
- `def _as_int(value)`
- `def _scan_kv_header(buffer)` - *One-shot parse of a header buffer (kept for callers/tests).*
- `def read_gguf_metadata(path)` - *Read GGUF header metadata with safe fallback to filename/size heuristics.*

---

### [`gguf_run/gui.py`](gguf_run/gui.py)
> *Instant-launch dark-mode native desktop GUI for GGUF-Run (stdlib tkinter/ttk).*

**Size**: `2893` lines

**Classes:**
- `class UiQueue` - *Thread-safe callback queue drained on the Tk main thread.*
  - Method `.__init__()`
  - Method `.post(fn)`
  - Method `.drain(call, max_callbacks)`
- `class ModelRow`

**Functions:**
- `def format_ctx_short(tokens)`
- `def parse_ctx_text(raw)`
- `def merge_models_dirs(existing, new_dir)` - *Append a folder to the configured list, preserving order and deduplicating.*
- `def clamp_geometry(geometry, screen_w, screen_h)` - *Keep a restored window geometry on screen (clamp size, pull off-screen origins).*
- `def resolve_download_dirs(existing, dest)` - *Add a download destination to the configured model folders if missing.*
- `def resolve_ctx_text(raw, default_ctx)`
- `def parse_gpu_layers_text(raw)`
- `def parse_extra_args_text(raw)`
- `def _pending_fit(meta)`
- `def build_model_rows(rows, *, query, type_filter, sort_col, sort_rev, last_model)` - *Filter, sort, and label model rows without any Tk dependency.*
- `def read_log_tail(path, max_lines, max_bytes)`
- `def _enable_dpi_awareness()`
- `def launch_gui(*, config_path, models_dirs_override, llama_server_override, no_hf)` - *Launch the native desktop GUI. Returns exit code (0 on clean close).*

---

### [`gguf_run/hardware.py`](gguf_run/hardware.py)
> *Cross-platform system RAM and GPU VRAM hardware detection.*

**Size**: `337` lines

**Classes:**
- `class HardwareInfo` - *Snapshot of host memory and GPU VRAM available for local inference.*

**Functions:**
- `def _clear_hardware_cache()`
- `def _to_gb(value, unit)`
- `def parse_llama_list_devices(output)` - *Parse `llama-server --list-devices` output and return the largest GPU.*
- `def _run_capture(argv, timeout)`
- `def _detect_ram_windows()` - *Read total and available physical RAM via Win32 GlobalMemoryStatusEx (<0.1ms).*
- `def _detect_ram_linux()`
- `def _detect_ram_macos()`
- `def _detect_vram_nvidia_smi()`
- `def _detect_vram_rocm_smi()` - *Fallback GPU VRAM probe for AMD ROCm hosts via rocm-smi.*
- `def _parse_system_profiler_vram(output)` - *Parse `system_profiler SPDisplaysDataType` VRAM lines, keeping the largest GPU.*
- `def _detect_vram_macos_displays()` - *Best-effort VRAM probe for Intel/discrete GPUs on macOS via system_profiler.*
- `def detect_hardware(llama_server_path, *, force_refresh)` - *Detect hardware once per process for ~60 s; rescans reuse the snapshot.*
- `def _detect_hardware_uncached(llama_server_path, sys_name)` - *Detect system RAM and GPU VRAM using the best available local probe.*

---

### [`gguf_run/hf_download.py`](gguf_run/hf_download.py)
> *Hugging Face Hub GGUF search and streaming download support.*

**Size**: `751` lines

**Classes:**
- `class DownloadCancelled` - *Raised when a download is cancelled; the .part file is kept for resume.*
- `class _RestartTransfer` - *Internal signal to discard a stale .part and retry once from byte zero.*
- `class HfFile` - *One GGUF file inside a Hugging Face repository.*
  - Property `.size_gb`
- `class _HfHttpsRedirectHandler` - *Allow https redirects only to huggingface.co and its CDN subdomains.*
  - Method `.redirect_request(req, fp, code, msg, headers, newurl)`

**Functions:**
- `def parse_repo_id(value)` - *Accept 'owner/repo', 'hf.co/owner/repo' or a huggingface.co model URL.*
- `def _validate_filename(filename)`
- `def _parse_content_range(value)`
- `def _sidecar_path(part_path)`
- `def _read_sidecar(path)`
- `def _discard_part(part_path, sidecar)`
- `def _verify_hash(part_path, expected_sha256)` - *Return an error message when the part file is invalid, else None.*
- `def _http_open(url, timeout, headers)`
- `def search_hf_gguf_models(query, *, limit, timeout)` - *Search Hugging Face for GGUF model repositories matching query.*
- `def list_repo_gguf_files(repo_id, *, timeout)` - *Return all .gguf files in a Hugging Face repo with optional sizes and LFS hashes.*
- `def _ensure_part_safe(part_path)` - *Reject symlinks, hard links and non-regular files at the `.part` path.*
- `def _open_part_for_write(part_path, *, append)`
- `def _lock_owner_pid(lock_path)`
- `def _pid_is_running(pid)`
- `def _download_lock(final_path)` - *Serialize downloads of the same target across processes with an exclusive lock file.*
- `def download_hf_gguf_file(repo_id, filename, dest_dir, *, progress, timeout, resume, expected_size, expected_sha256, cancel)` - *Download one GGUF file from Hugging Face to dest_dir atomically.*
- `def _download_hf_gguf_file_locked(repo_id, filename, dest_dir, *, progress, timeout, resume, expected_size, expected_sha256, cancel, heartbeat)`
- `def select_repo_gguf_files(files)` - *Return the unambiguous default set: the single GGUF or a complete shard set.*

---

### [`gguf_run/hf_lookup.py`](gguf_run/hf_lookup.py)
> *Cached, offline-safe Hugging Face Hub metadata lookup for GGUF models.*

**Size**: `342` lines

**Classes:**
- `class HfModelInfo` - *Cached metadata fetched from the Hugging Face Hub API.*
- `class _SameHostHttpsRedirectHandler` - *Allow redirects only within https://huggingface.co/.*
  - Method `.redirect_request(req, fp, code, msg, headers, newurl)`
- `class FetchError` - *Transient Hugging Face lookup failure (network, 5xx/429, malformed reply).*

**Functions:**
- `def default_hf_cache_path()`
- `def _load_cache(cache_path)`
- `def _trim_cache(cache)` - *Keep the newest entries within the entry-count and serialized-size caps.*
- `def _clean_search_query(meta)` - *Build a concise HF search query from a model name, skipping random hashes.*
- `def _http_get_json(url, timeout)`
- `def _is_relevant_search_hit(query, record)` - *Require meaningful token overlap between query and repo_id to prevent cache poisoning.*
- `def _info_from_hf_record(record, meta)`
- `def fetch_hf_model_info(meta, *, timeout)` - *Query Hugging Face Hub API for a GGUF model (direct repo_id with search fallback).*
- `def _cache_key(meta)`
- `def enrich_models_with_hf(models, *, enabled, cache_path, timeout, max_lookups, on_progress)` - *Enrich discovered GGUF models with cached Hugging Face Hub metadata.*

---

### [`gguf_run/server.py`](gguf_run/server.py)
> *Detached llama-server process management, port probing, and /health readiness.*

**Size**: `728` lines

**Classes:**
- `class ServerHandle` - *Running llama-server metadata.*
- `class _NoRedirectHandler` - *Never follow a /health redirect: a squatter on the port must not steer the probe.*
  - Method `.redirect_request(req, fp, code, msg, headers, newurl)`

**Functions:**
- `def find_reserved_extra_arg(extra_args)` - *Return the first extra arg that collides with a managed launcher flag.*
- `def default_state_path()`
- `def default_log_path()`
- `def _url_host(host)`
- `def is_port_in_use(host, port)` - *Return True if a TCP listener is accepting connections on host:port.*
- `def _no_proxy_opener()`
- `def check_health(host, port, timeout)` - *Query llama-server /health endpoint.*
- `def list_server_models(host, port, timeout)` - *Best-effort GET /v1/models returning served model ids; empty on any failure.*
- `def _load_state(state_path)`
- `def _windows_pid_running_ctypes(pid, *, require_llama_server)` - *Fast Windows liveness/identity probe via kernel32.*
- `def _windows_pid_running_tasklist(pid, *, require_llama_server)` - *Fallback Windows PID probe using `tasklist` CSV output.*
- `def _is_pid_running(pid, *, require_llama_server)`
- `def _terminate_pid(pid, *, require_llama_server)` - *Terminate `pid` after re-verifying its identity; returns True when signaled.*
- `def _wait_pid_exit(pid, timeout, *, require_llama_server)`
- `def _force_kill_pid(pid)` - *SIGKILL `pid` only after re-verifying it is still the tracked llama-server.*
- `def stop_server(host, port, state_path, stop_all_llama_servers)` - *Stop the tracked llama-server (and optionally any stray llama-server processes).*
- `def get_server_status(host, port, state_path, *, health_timeout)` - *Return a status dictionary for the currently running llama-server.*
- `def _redact_sensitive(text)`
- `def _open_server_log(log_path)` - *Open the server log for writing; mode 0600 on POSIX, default on Windows.*
- `def _tail_log(log_path, max_lines, max_bytes)`
- `def start_server(llama_server_path, model_path, model_name, *, ctx, gpu_layers, host, port, alias, log_path, state_path, wait_ready_seconds, flash_attn, kv_cache_type, extra_args)` - *Launch llama-server detached and wait for /health readiness.*

---

### [`gguf_run/settings_menu.py`](gguf_run/settings_menu.py)
> *Interactive first-run setup wizard, main menu, and settings menu for gguf-run.*

**Size**: `623` lines

**Functions:**
- `def _on_off(flag)`
- `def _save_with_notice(candidate, path, current, ok_notice)` - *Persist `candidate`; on OSError keep `current` and report the failure.*
- `def run_first_run_setup(cfg, *, config_path, browse_folder_fn, parse_ctx_fn, suggest_dirs_fn, find_engine_fn)` - *Guided 4-step first-run setup wizard (Enter accepts smart defaults at each step).*
- `def prompt_main_menu_action(cfg, server_status, *, hw_lines, notice, opencode_status)` - *Clear screen, render the boxed ASCII Main Menu, and return the chosen action key.*
- `def _print_settings(cfg, config_path, notice)`
- `def run_settings_menu(cfg, *, config_path, browse_folder_fn, parse_ctx_fn, hf_cache_path)` - *Display and handle the interactive settings menu in-place, saving every change atomically.*

---

### [`gguf_run/tui.py`](gguf_run/tui.py)
> *Zero-dependency terminal UI helpers: ASCII art banner, ANSI styling, and in-place redraw.*

**Size**: `184` lines

**Functions:**
- `def reset_vt_cache()` - *Reset the cached Windows VT capability probe.*
- `def _enable_windows_vt()`
- `def is_tty()`
- `def colors_enabled()`
- `def clear_screen()` - *Clear the terminal buffer and move cursor home when running in an interactive TTY.*
- `def visible_len(text)`
- `def _style(text, code)`
- `def bold(text)`
- `def dim(text)`
- `def cyan(text)`
- `def magenta(text)`
- `def green(text)`
- `def yellow(text)`
- `def red(text)`
- `def paint_fit(status, label)`
- `def paint_type(model_type, padded)`
- `def render_banner(version, subtitle)` - *Return the ASCII logo lines with version and subtitle.*
- `def _sanitize_styled(line)` - *Strip terminal control characters while keeping our own SGR styling.*
- `def render_box(title, body_lines, *, min_width)` - *Render a clean ASCII framed box that aligns even with ANSI color codes.*

---

### [`gguf_run/validation.py`](gguf_run/validation.py)
> *Shared validation and parsing helpers for hosts, ports, context and aliases.*

**Size**: `189` lines

**Functions:**
- `def parse_kv_cache_type(raw)` - *Normalize a KV cache type name: f16 (default), q8_0, q4_0 (q8/q4 accepted).*
- `def normalize_kv_cache_type(raw, *, default)` - *Validate a stored KV cache type; invalid values fall back to `default`.*
- `def sanitize_text(text)` - *Replace terminal control characters (except tab/newline) with '?'.*
- `def to_int_strict(text)` - *Parse a non-negative ASCII integer; superscripts and other Unicode digits fail.*
- `def validate_host(raw)` - *Validate a bind host and return it without IPv6 brackets, or None if invalid.*
- `def normalize_bind_host(raw, *, default)` - *Validate a stored/entered bind host; empty input falls back to `default`.*
- `def format_url_host(host)` - *Bracket bare IPv6 addresses for use in URLs (http://[::1]:8080/v1).*
- `def is_loopback_host(host)` - *True for localhost, 127.0.0.0/8 and ::1 (bracketed IPv6 accepted).*
- `def parse_context_value(raw)` - *Parse context token counts such as '16384', '16k', or '32K' within 512..4M.*
- `def parse_port_value(raw)` - *Parse a TCP port in 1..65535 using strict ASCII digits.*
- `def validate_alias(raw)` - *Validate a provider model alias: letters, digits, dot, underscore, hyphen.*
- `def parse_host_port_input(raw, *, current_host, current_port)` - *Parse a settings-menu endpoint entry.*

---

### [`inventory.py`](inventory.py)
> *Project-owned UI inventory: one `kind|name|locator` line per control.*

**Size**: `6` lines

---

### [`tests/test_cli.py`](tests/test_cli.py)
> *Unit and CLI integration tests for gguf_run.cli.*

**Size**: `765` lines

**Classes:**
- `class TestCli`
  - Method `.setUp()`
  - Method `.test_parse_and_format_context()`
  - Method `.test_list_json_output()`
  - Method `.test_resolve_model_choice()`
  - Method `.test_table_columns_align_across_exact_and_estimated_vram()`
  - Method `.test_browse_option_auto_continues_immediately()`
  - Method `.test_gui_helper_ctx_parsing()`
  - Method `.test_setup_opencode_uses_explicit_ctx_flag()`
  - Method `.test_gui_conflict_and_tclerror_fallback()`
  - Method `.test_prompt_models_dirs_eof_keeps_config()`
  - Method `.test_cli_mode_and_gui_flag_conflicts()`
  - Method `.test_parse_gpu_layers_rejects_negative()`
  - Method `.test_cli_flag_forces_interactive_mode_without_tty()`
  - Method `.test_cli_launch_catches_value_error_from_server()`
  - Method `.test_cli_host_and_alias_validation_and_normalization()`
  - Method `.test_cli_save_dir_skips_missing_models_dirs()`
  - Method `.test_cli_context_parse_rejects_unicode_digits()`
  - Method `._launch_fixture()`
  - Method `._run_launch(*, ready, extra)`
  - Method `.test_cli_launch_success_persists_syncs_and_warns_nonloopback()`
  - Method `.test_cli_launch_not_ready_no_wait_skips_open_ui()`
  - Method `.test_cli_status_stop_settings_and_setup_dispatch()`
  - Method `.test_cli_interactive_menu_status_stop_opencode_quit()`
  - Method `.test_cli_interactive_picker_eof_and_quit()`
  - Method `.test_cli_version_and_flag_errors()`
  - Method `.test_cli_stop_all_alone_stops_servers()`
  - Method `.test_cli_setup_opencode_wires_config_and_no_reload()`
  - Method `.test_cli_launch_passes_opencode_config_and_reload_flag()`
  - Method `.test_cli_secret_server_arg_warns()`
  - Method `.test_cli_kv_cache_type_validation_list_json_and_launch()`
  - Method `.test_cli_launch_warns_when_models_probe_misses_alias()`

---

### [`tests/test_discovery_config_sync.py`](tests/test_discovery_config_sync.py)
> *Unit tests for GGUF discovery, atomic config persistence, and OpenCode sync.*

**Size**: `1003` lines

**Classes:**
- `class TestDiscoveryConfigSync`
  - Method `.setUp()`
  - Method `.test_discovery_skips_mmproj_and_secondary_shards()`
  - Method `.test_discovery_walks_nested_subfolders_case_insensitively()`
  - Method `.test_config_roundtrip_utf8_no_bom()`
  - Method `.test_opencode_sync_updates_alias_without_bom()`
  - Method `.test_install_opencode_integration_creates_and_preserves_providers()`
  - Method `.test_config_extra_fields_roundtrip_and_validation()`
  - Method `.test_opencode_sync_supports_jsonc_and_singular_provider_schema()`
  - Method `.test_opencode_status_reports_invalid_json_and_unsupported_schema()`
  - Method `.test_opencode_sync_updates_duplicate_aliases_and_skips_noop_writes()`
  - Method `.test_opencode_reload_failure_is_reported_in_message()`
  - Method `.test_discovery_survives_unreadable_metadata()`
  - Method `.test_install_into_existing_config_without_providers_block()`
  - Method `.test_install_and_status_handle_blank_and_non_utf8_files()`
  - Method `.test_jsonc_rewrite_is_disclosed_with_backup()`
  - Method `.test_ipv6_hosts_are_bracketed_and_endpoint_mismatch_reported()`
  - Method `.test_install_can_prune_previous_alias()`
  - Method `.test_config_quarantine_bak_format_version_and_validation()`
  - Method `.test_find_llama_server_preference_and_ranking()`
  - Method `.test_suggest_model_dirs_recursive_vs_downloads_top_level()`
  - Method `.test_discovery_threadpool_and_metadata_cache()`
  - Method `.test_metadata_cache_evicts_oldest_quarter_not_all()`
  - Method `.test_suggest_model_dirs_walk_is_bounded_by_entries()`
  - Method `.test_strip_jsonc_block_comments_and_escaped_quotes()`
  - Method `.test_sync_opencode_config_error_matrix_and_write_failure()`
  - Method `.test_install_existing_provider_without_models_settings_and_noop()`
  - Method `.test_install_into_bom_config_discloses_bom_removal()`
  - Method `.test_reload_detail_and_suffix_matrix()`
  - Method `.test_opencode_status_nonobject_root_and_cache_eviction()`
  - Method `.test_config_quarantines_bad_utf8_and_nonobject_and_malformed_version()`
  - Method `.test_config_env_overrides_and_atomic_replace_failure_cleanup()`
  - Method `.test_config_from_dict_validation_matrix()`
  - Method `.test_cwd_bin_is_not_auto_discovered()`
  - Method `.test_prune_alias_leaves_unrelated_providers_untouched()`
  - Method `.test_oversized_config_and_opencode_config_are_refused()`
  - Method `.test_kv_cache_type_roundtrip_and_migration_hook()`

---

### [`tests/test_fit_and_hardware.py`](tests/test_fit_and_hardware.py)
> *Unit tests for VRAM/RAM fit estimation and hardware parsing.*

**Size**: `378` lines

**Classes:**
- `class TestFitAndHardware`
  - Method `.setUp()`
  - Method `._sample_meta(size_gb, sliding_window)`
  - Method `.test_exact_kv_cache_math_and_sliding_window()`
  - Method `.test_fit_verdicts()`
  - Method `.test_unknown_layers_do_not_claim_partial_offload_with_ngl_zero()`
  - Method `.test_parse_llama_list_devices()`
  - Method `.test_parse_llama_list_devices_fallback_units()`
  - Method `.test_detect_vram_nvidia_and_rocm_parsers()`
  - Method `.test_detect_hardware_fallback_chain()`
  - Method `.test_detect_hardware_apple_unified_memory()`
  - Method `.test_detect_ram_macos_vm_stat_math()`
  - Method `.test_fit_exact_values_and_clamps()`
  - Method `.test_kv_cache_type_scales_estimate_and_fit()`
  - Method `.test_parse_system_profiler_vram_and_macos_fallback()`
  - Method `.test_detect_hardware_caches_snapshot_within_ttl()`

---

### [`tests/test_gguf_meta.py`](tests/test_gguf_meta.py)
> *Unit tests for the pure-Python GGUF v2/v3 header reader.*

**Size**: `442` lines

**Classes:**
- `class TestGgufMeta`
  - Method `.setUp()`
  - Method `.test_parses_v3_header_and_skips_arrays()`
  - Method `.test_large_tokenizer_array_before_model_keys_keeps_metadata()`
  - Method `.test_truncated_kv_salvages_parsed_metadata()`
  - Method `.test_falls_back_cleanly_on_non_gguf_file()`
  - Method `.test_oversized_kept_string_stays_stream_aligned()`
  - Method `.test_v2_header_parses_and_v1_falls_back()`
  - Method `.test_repo_url_extraction_and_mis_typed_integers()`
  - Method `.test_classify_architecture_and_pipeline_matrix()`
  - Method `.test_parser_limit_helpers()`
  - Method `.test_header_budgets_stop_crafted_files_quickly()`
  - Method `.test_display_name_and_fallback_are_sanitized()`
  - Method `.test_extract_hf_repo_id_rejects_dot_segments()`
  - Method `.test_header_larger_than_first_buffer_step_grows_buffer()`
  - Method `.test_truncated_or_malformed_preamble_is_not_header_parsed()`
  - Method `.test_header_parser_resumes_across_feeds_without_double_budget()`
  - Method `.test_header_parser_stops_on_malformed_value()`
  - Method `.test_short_header_read_returns_unparsed_fallback()`
  - Method `.test_memory_cursor_semantics_and_budget()`

**Functions:**
- `def _pack_gguf_str(text)`
- `def build_synthetic_gguf(kv_items, pad_bytes)` - *Build a valid minimal GGUF v3 binary payload for testing.*

---

### [`tests/test_gui_tui.py`](tests/test_gui_tui.py)
> *Headless unit tests for GUI pure logic and TUI rendering/color helpers.*

**Size**: `420` lines

**Classes:**
- `class TestGuiPureLogic`
  - Method `.test_ui_queue_preserves_order_and_continues_after_error()`
  - Method `.test_ctx_parsing_resolve_and_format()`
  - Method `.test_ui_queue_respects_max_callbacks_per_tick()`
  - Method `.test_merge_models_dirs_preserves_order_and_dedupes()`
  - Method `.test_resolve_download_dirs_adds_resolved_destination()`
  - Method `.test_normalize_bind_host_accepts_hostnames_and_ipv6()`
  - Method `.test_clamp_geometry_keeps_saved_window_on_screen()`
  - Method `.test_build_model_rows_filter_sort_and_labels()`
  - Method `.test_parse_gpu_layers_and_extra_args()`
  - Method `.test_read_log_tail()`
- `class TestTuiHelpers`
  - Method `.setUp()`
  - Method `.tearDown()`
  - Method `.test_visible_len_strips_ansi()`
  - Method `.test_render_box_aligns_with_ansi_colored_content()`
  - Method `.test_paint_fit_and_type_mapping()`
  - Method `.test_colors_enabled_respects_tty_no_color_and_windows_vt()`
  - Method `.test_enable_windows_vt_sets_flag_on_success_and_failure()`
  - Method `.test_clear_screen_is_safe_headless_and_swallows_windows_errors()`
  - Method `.test_launch_gui_import_error_is_wrapped()`
  - Method `.test_launch_gui_no_display_is_wrapped()`
  - Method `.test_launch_gui_constructs_window_without_display_errors()`
  - Method `.test_render_box_strips_escape_injection_but_keeps_our_styling()`

**Functions:**
- `def _meta(path, name, *, model_type, quant, size_gb)`
- `def _fit(gb, *, status, max_ctx, exact)`

---

### [`tests/test_hf_download.py`](tests/test_hf_download.py)
> *Unit tests for Hugging Face GGUF search and download helpers.*

**Size**: `796` lines

**Classes:**
- `class _FakeResponse`
  - Method `.__init__(payload, *, status, headers)`
  - Method `.read(size)`
  - Method `.__enter__()`
  - Method `.__exit__(*_exc)`
- `class TestHfDownload`
  - Method `.setUp()`
  - Method `.test_parse_repo_id_accepts_id_and_url()`
  - Method `.test_list_repo_files_filters_gguf_and_sizes()`
  - Method `.test_download_writes_atomically_and_rejects_unsafe_names()`
  - Method `.test_select_repo_files_handles_single_and_shards()`
  - Method `.test_cli_hf_search_and_download()`
  - Method `.test_cli_download_requires_destination()`
  - Method `.test_parse_repo_id_variants_and_errors()`
  - Method `.test_validate_filename_rejects_windows_unsafe_names()`
  - Method `.test_list_repo_reads_lfs_hash_and_size()`
  - Method `.test_select_repo_files_rejects_incomplete_or_ambiguous_shards()`
  - Method `.test_resume_uses_matching_content_range_and_hash()`
  - Method `.test_stale_part_from_other_file_or_size_is_discarded()`
  - Method `.test_416_restarts_from_zero_once()`
  - Method `.test_non_gguf_body_and_sha_mismatch_are_rejected()`
  - Method `.test_incomplete_download_keeps_part_for_resume()`
  - Method `.test_cancel_callback_keeps_part_and_raises_cancelled()`
  - Method `.test_cli_download_interprets_http_errors_with_hints()`
  - Method `.test_cli_download_save_dir_persists_models_dir_and_dest()`
  - Method `.test_cli_download_flag_validation()`
  - Method `.test_choose_hf_files_rejects_ambiguous_basenames()`
  - Method `.test_redirect_handler_allows_hf_cdn_and_blocks_others()`
  - Method `.test_search_hf_gguf_models_parsing_and_cap()`
  - Method `.test_complete_part_finalizes_without_network()`
  - Method `.test_resume_range_mismatch_restarts_once_then_fails()`
  - Method `.test_download_http_error_matrix_and_progress()`
  - Method `.test_zero_byte_and_unexpected_status_are_rejected()`
  - Method `.test_parse_content_range_edges()`
  - Method `.test_hf_co_redirect_allowed_and_superscript_device_rejected()`
  - Method `.test_part_symlink_hardlink_and_lock_are_rejected()`
  - Method `.test_resume_prefix_is_hashed_only_after_206()`
  - Method `.test_download_lock_pid_heartbeat_and_stale_handling()`
  - Method `.test_sidecar_oversized_is_treated_as_missing()`
  - Method `.test_cli_download_cancelled_and_nontty_progress()`
  - Method `.test_cli_download_save_dir_persists_implicit_config_dest()`

---

### [`tests/test_hf_lookup.py`](tests/test_hf_lookup.py)
> *Unit tests for model type classification and cached Hugging Face lookup.*

**Size**: `403` lines

**Classes:**
- `class TestHfLookupAndModelTypes`
  - Method `.setUp()`
  - Method `.test_extract_hf_repo_id()`
  - Method `.test_classify_model_type_from_headers_and_hf_pipeline()`
  - Method `.test_enrich_models_uses_and_persists_cache()`
  - Method `.test_enrich_models_caches_misses_to_avoid_repeat_network_stalls()`
  - Method `.test_transient_fetch_errors_are_not_cached()`
  - Method `.test_http_get_json_distinguishes_404_from_transient_errors()`
  - Method `.test_fetch_model_info_propagates_transient_error()`
  - Method `.test_http_get_json_success_oversized_bad_json_and_non_hf_url()`
  - Method `.test_fetch_search_fallback_skips_irrelevant_hits()`
  - Method `.test_enrich_caps_lookups_retries_generic_errors_and_applies_cache_when_disabled()`
  - Method `.test_corrupt_cache_file_is_ignored()`
  - Method `.test_enrich_returns_within_bounded_wall_time_on_stalled_lookup()`
  - Method `.test_oversized_cache_file_is_ignored()`
  - Method `.test_completed_lookup_is_cached_when_another_lookup_stalls()`
  - Method `.test_cache_write_trims_oldest_entries_and_size()`

---

### [`tests/test_server.py`](tests/test_server.py)
> *Mocked unit tests for gguf_run.server lifecycle, PID checks, and health probing.*

**Size**: `671` lines

**Classes:**
- `class TestServerLifecycle`
  - Method `.setUp()`
  - Method `.test_is_pid_running_windows_exact_csv_match()`
  - Method `.test_is_pid_running_windows_prefers_ctypes_probe()`
  - Method `.test_windows_ctypes_pid_probe_live_current_process()`
  - Method `.test_check_health_variants()`
  - Method `.test_start_server_validates_inputs_and_passes_extra_args()`
  - Method `.test_find_reserved_extra_arg_flags_managed_options()`
  - Method `.test_start_server_early_exit_cleans_state_and_raises_with_tail()`
  - Method `.test_get_server_status_rejects_bool_port_and_tail_log_seeks()`
  - Method `.test_stop_server_only_kills_verified_tracked_pid_by_default()`
  - Method `.test_force_kill_rechecks_process_identity()`
  - Method `.test_wait_pid_exit_verifies_identity_by_default()`
  - Method `.test_reserved_flags_include_short_port_alias()`
  - Method `.test_start_server_rejects_negative_wait_ready_seconds()`
  - Method `.test_is_port_in_use_probes_every_resolved_address()`
  - Method `.test_stop_server_posix_escalates_and_keeps_state_when_unconfirmed()`
  - Method `.test_stop_all_uses_platform_commands()`
  - Method `.test_is_pid_running_posix_ps_fallback()`
  - Method `.test_check_health_http_status_and_ipv6_url()`
  - Method `.test_start_server_payload_argv_wait_zero_and_write_failure()`
  - Method `.test_get_server_status_ready_loading_untracked_matrix()`
  - Method `.test_check_health_blocks_redirects()`
  - Method `.test_tail_log_redacts_secrets_and_control_chars()`
  - Method `.test_terminate_pid_rechecks_identity_before_signaling()`
  - Method `.test_start_server_kv_cache_type_flags_and_models_probe()`
  - Method `.test_list_server_models_parses_and_degrades()`

---

### [`tests/test_settings_menu.py`](tests/test_settings_menu.py)
> *Unit tests for the interactive settings menu.*

**Size**: `591` lines

**Classes:**
- `class TestSettingsMenu`
  - Method `.setUp()`
  - Method `.test_settings_menu_updates_and_persists_all_options()`
  - Method `.test_first_run_setup_wizard_completes_and_saves()`
  - Method `.test_first_run_setup_eof_does_not_mark_complete()`
  - Method `.test_settings_menu_accepts_bare_ipv6_and_ignores_empty_folder()`
  - Method `.test_settings_menu_rejects_invalid_alias_host_port_and_empty_notice()`
  - Method `.test_settings_menu_eof_at_subprompt_keeps_running()`
  - Method `.test_settings_menu_alias_change_syncs_opencode_and_prunes_old()`
  - Method `.test_settings_display_surfaces_endpoint_mismatch_and_duplicates()`
  - Method `.test_main_menu_surfaces_read_error_status()`
  - Method `.test_parse_context_upper_bound()`
  - Method `.test_main_menu_action_mapping()`
  - Method `.test_settings_menu_save_failure_keeps_previous_value()`
  - Method `.test_first_run_setup_save_failure_still_returns_in_memory_config()`
  - Method `.test_first_run_setup_engine_prompt_matches_keep_current_behavior()`
  - Method `.test_settings_menu_link_exception_is_reported_as_notice()`
  - Method `.test_first_run_eof_at_steps_two_three_and_four_keeps_config()`
  - Method `.test_first_run_suggestions_select_and_invalid_inputs_retry()`
  - Method `.test_first_run_invalid_engine_path_keeps_auto_or_current()`
  - Method `.test_settings_menu_typed_folder_add_auto_engine_and_cache_notice()`
  - Method `.test_settings_menu_eof_at_subprompts_and_main_prompt()`
  - Method `.test_settings_menu_cache_unlink_failure_is_reported()`
  - Method `.test_main_menu_status_stop_mapping_running_and_eof()`
  - Method `.test_settings_menu_kv_cache_type_option()`

---

### [`tests/test_validation.py`](tests/test_validation.py)
> *Unit tests for shared validation helpers.*

**Size**: `131` lines

**Classes:**
- `class TestValidation`
  - Method `.test_validate_host_matrix()`
  - Method `.test_parse_context_bounds_and_unicode_digits()`
  - Method `.test_to_int_strict_and_port()`
  - Method `.test_alias_and_url_helpers()`
  - Method `.test_loopback_host_matrix()`
  - Method `.test_sanitize_text_replaces_controls_but_keeps_tab_newline()`
  - Method `.test_kv_cache_type_aliases_and_defaults()`
  - Method `.test_parse_host_port_input_matrix()`

---
