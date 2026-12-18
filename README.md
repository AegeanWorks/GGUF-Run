# GGUF-Run

<!-- aegean:media:start -->
<p align="center"><img src="assets/social-preview.svg" alt="GGUF-Run social preview" width="100%"></p>
<p align="center"><a href="LICENSE"><img src="https://img.shields.io/badge/license-AL--1.1-2f9e44" alt="License"></a> <a href="https://github.com/AegeanWorks/AIKit"><img src="https://img.shields.io/badge/AIKit-integrated-6f42c1" alt="AIKit Integrated"></a></p>
<!-- aegean:media:end -->


Zero-friction launcher for `llama-server` with a fast native dark-mode desktop GUI (plus terminal CLI) that auto-discovers GGUF models and checks live VRAM fit. Double-click, pick a model, enter context, and launch.

> **Archived**: No longer maintained; retired after its maintenance and audit work completed. (archived 2026-12-18). This project is read-only; its GitHub repository is archived.

## ⚡ 30-Second Cold-Start Quick Reference

- **Runtime Prerequisites**: Python 3.9 or newer (standard library only, zero `pip` dependencies) and a `llama-server` binary (on `PATH`, or installed via LM Studio / [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases)).
- **Quick Launch (Native Desktop GUI)**:
  - **Windows**: Double-click `start.bat` (opens the instant dark-mode GUI without a console window when `pyw`/`pythonw` is available, otherwise falls back to `python`; or run `python -m gguf_run --gui` / `--cli`)
  - **macOS**: Double-click `start.command` (or run `python3 -m gguf_run --gui`)
  - **Linux**: Run `./start.sh` (or `python3 -m gguf_run --gui`)
  - **Optional install**: `pip install -e .` to run `gguf-run --gui` or `gguf-run` from anywhere
- **Canonical Regression Shield Gate**:
```bash
python -m unittest discover -s tests
```
Run this from the `gguf-run` project root.

### How It Works

1. **First-run Setup Wizard & Main Menu**: On first launch (or with `--setup`), a 4-step wizard sets your models folder (with native folder browse `b`), `llama-server` binary, default context, and Hugging Face lookup preference. On every run after that, the Main Menu lets you launch/switch models, quick-launch your last model, check/stop the server, or open Settings (`--settings`).
2. **Offline GGUF header inspection & model type classification**: Reads each GGUF v2/v3 file's binary header in ~1 ms (layer count, KV heads, head dimensions, sliding window, quantization) to compute exact KV-cache + weights + runtime overhead VRAM, classifies each model's role (`chat`, `code`, `vision`, `reason`, `embed`, `image`, `audio`), and optionally enriches metadata from the Hugging Face Hub API with local caching (`~/.config/gguf-run/hf_cache.json`, pass `--no-hf` to run strictly offline).
3. **Live hardware fit table**: Detects free RAM and GPU VRAM (`llama-server --list-devices`, `nvidia-smi`, `rocm-smi`, `system_profiler` on Intel/discrete Macs, or Apple Silicon unified memory) and labels each model (`fits in VRAM`, `needs VRAM freed`, `partial GPU`, `CPU/RAM only`, `may not fit`) with its recommended `-ngl` and max fitting context. The KV-cache estimate uses the configured KV cache type: `f16` (default, 2 B/element), `q8_0` (34/32 B) or `q4_0` (18/32 B), chosen via `--kv-cache-type` or Settings; non-f16 types are passed to `llama-server` as `--cache-type-k`/`--cache-type-v`. Weight quantization in the filename does not change the KV type. In the desktop GUI, models appear immediately while hardware detection runs in parallel; GGUF headers are cached by path/mtime/size and read in parallel.
4. **Launch & verify**: Stops any previous tracked `llama-server` (the desktop GUI asks for confirmation first), starts detached, waits for `/health`, then does a best-effort `/v1/models` probe to confirm the model is served (warns if the served ids do not include the requested alias), prints your OpenAI-compatible API (`http://127.0.0.1:8080/v1`) and Web UI URL, and optionally syncs `~/.config/opencode/opencode.json` if present.
5. **Desktop GUI workflow**: DPI-aware dark theme with sortable/filterable model table (including `audio`/`embed` pills and debounced search), model details inspector (path, KV cache breakdown, fit limits, HF repo), live server log viewer, copy API URL / copy or reveal model path, context preset buttons, GPU layers override (`Auto` or integer), Flash Attention toggle, extra `llama-server` arguments in Settings, and color-coded status feedback. Keyboard shortcuts: `F5`/`Ctrl+R` refresh, `Ctrl+F` search (`Esc` clears), `Enter` or double-click launches the selected model; Settings closes with `Esc` and saves with `Ctrl+S`.

### OpenCode / T3 Bridge Details

The bridge adds one reusable OpenAI-compatible provider (`gguf-run` -> `http://127.0.0.1:8080/v1`, model alias `local-model`) to `~/.config/opencode/opencode.json`. Supported config shapes include both `providers` and `provider` objects as well as JSONC comments/trailing commas (a `.bak` backup is written before changes; unchanged configs are not rewritten, and a rewrite that drops JSONC comments/BOM says so in the message). IPv6 hosts are bracketed in `baseURL`, renaming the alias prunes the old entry, duplicate alias entries are normalized together, and status flags an endpoint mismatch against the configured host/port. `opencode reload` results (success, missing CLI, timeout, non-zero exit) are reported in the sync message, and status diagnostics distinguish `alias_not_found`, `invalid_json`, `invalid_config`, `read_error`, and `unsupported_schema`.

### Common CLI Commands

```bash
python -m gguf_run --list --models-dir /path/to/models       # Inspect models & VRAM fit
python -m gguf_run --list --json                             # Machine-readable fit table
python -m gguf_run --settings                                # Open interactive settings menu
python -m gguf_run --setup                                   # Re-run first-time setup wizard
python -m gguf_run --setup-opencode --ctx 32k                # Install 1-click OpenCode/T3 provider with context
python -m gguf_run --model qwen --ctx 32k                    # Non-interactive launch
python -m gguf_run --status                                  # Check running server & /health
python -m gguf_run --stop                                    # Stop running llama-server
python -m gguf_run --stop --stop-all                         # Stop all llama-server processes
python -m gguf_run --stop-all                                # Same (implies --stop)
python -m gguf_run --gui                                     # Open desktop GUI
python -m gguf_run --cli                                     # Use terminal TUI instead of GUI
python -m gguf_run --hf-search "qwen2.5 gguf"                # Search Hugging Face GGUF repos
python -m gguf_run --download Qwen/Qwen2.5-7B-Instruct-GGUF --dest ./models   # Download GGUF into a folder
python -m gguf_run --download Qwen/Qwen2.5-7B-Instruct-GGUF --hf-file qwen2.5-7b-instruct-q4_k_m.gguf --dest ./models
```

Downloads resolve the repo's `.gguf` files via the Hugging Face API, accept a single file, a complete shard set, or explicit repeatable `--hf-file` names, stream to a `.part` file with an identity sidecar for safe resume and HTTPS-only Hugging Face/CDN (`huggingface.co`, `hf.co`, subdomains) redirects, verify the GGUF header (plus size and LFS SHA-256 when the API exposes them), and save into the destination models folder. An exclusive lock file stops two processes from writing the same target, and symlinked/hard-linked `.part` paths are refused. `--dest` defaults to the first `--models-dir` or configured models folder; add `--save-dir` to persist the resolved download folder. Progress prints percentage lines even when stdout is not a TTY, and a cancellation keeps the `.part` for resume (exit 130). The desktop GUI exposes the same flow via the **Download HF** toolbar button (search, fetch files, select, download, then auto-rescan). Additional options: `--no-hf` (offline mode), `--no-sync` (skip OpenCode sync), `--no-wait` (return before `/health` is ready), `--open-ui` (open Web UI after launch), `--flash-attn`, `--gpu-layers`, `--kv-cache-type`, `--host`, `--port`, `--alias`, `--config`, `--save-dir` (persist `--models-dir`/download folder), `--opencode-config PATH` (target a specific `opencode.json` for `--setup-opencode`/sync), `--no-reload` (skip `opencode reload`), `--server-arg` (repeatable extra `llama-server` args; API keys passed this way trigger a visibility warning), and `--version`.

Input from GGUF headers, repo listings and model names is stripped of terminal control characters before it is stored or printed to the TUI; `/health` probes ignore proxies and redirects; the llama-server discovery does not execute a `bin/llama-server` found in the current working directory; and on POSIX the server log is created mode `0600` with sensitive flag values redacted in error tails.

`config.json` carries a `format_version`; a corrupt or unreadable file is reported and copied to `config.json.corrupt` rather than silently replaced, each save keeps a `config.json.bak`, a newer/unrecognized `format_version` is refused without touching the file, older versions migrate through registered steps (none are needed at version 1), unknown keys are preserved, and stored hosts, aliases, KV cache types and context sizes are validated on load. `--host` accepts hostnames/IPv4 and bare or bracketed IPv6, and CLI `--alias` allows letters, digits, `.`, `_` and `-`.

`python demo.py --scripted [--seed N]` runs the scripted AI-compat drive and `python inventory.py` prints the AI-compat control list.

### 🛠️ AIKit Commands (run from the AIKit folder)
| Role | Command |
|---|---|
| Status, task and gates | `aikit status gguf-run` |
| Phase 4: every gate | `aikit check gguf-run` |
| Repair memory and map, then check | `aikit fix gguf-run` |
| Resume an interrupted task | `aikit resume gguf-run` |

## 📦 What's Inside

```text
gguf-run/
├── gguf_run/
│   ├── __init__.py           <- package version
│   ├── __main__.py           <- `python -m gguf_run` entry point
│   ├── gguf_meta.py          <- pure-Python GGUF v2/v3 binary header reader
│   ├── hf_lookup.py          <- cached Hugging Face Hub metadata enrichment
│   ├── hf_download.py        <- Hugging Face GGUF search and resumable downloads
│   ├── hardware.py           <- cross-platform RAM & GPU VRAM detector
│   ├── fit.py                <- exact KV-cache + weights VRAM fit estimator
│   ├── discovery.py          <- llama-server & GGUF auto-discovery
│   ├── config.py             <- atomic JSON config persistence
│   ├── validation.py         <- shared host/port/context/alias validation helpers
│   ├── server.py             <- detached llama-server lifecycle & /health check
│   ├── client_sync.py        <- OpenCode / T3 Code 1-click bridge & auto-sync
│   ├── tui.py                <- ASCII art banner, ANSI styling & in-place screen redraw
│   ├── gui.py                <- instant-launch dark-mode native desktop GUI (`--gui`)
│   ├── settings_menu.py      <- first-run setup, main menu & settings menu
│   └── cli.py                <- interactive & scriptable CLI
├── tests/                    <- unittest suite (unit + integration)
├── assets/                   <- project logo and social preview assets
├── start.bat                 <- Windows double-click launcher
├── start.command             <- macOS double-click launcher
├── start.sh                  <- Linux launcher
├── pyproject.toml            <- zero-dependency package metadata
├── demo.py                   <- AI-compat scripted drive (ADR-315)
├── inventory.py              <- AI-compat control inventory (ADR-315)
├── .gitattributes            <- LF line endings on every platform
├── .gitignore                <- transient AIKit state excluded
├── LICENSE                   <- Aegean License 1.1 (AL-1.1): free personal use
├── COMMERCIAL.md             <- Commercial licensing terms
├── LICENSES/                 <- REUSE license texts
├── REUSE.toml                <- Machine-readable SPDX metadata
├── README.md
└── .aikit/                   <- project memory: record, ledger, decisions
```

<!-- aegean:brand-assets:start -->
## 🎨 Brand Assets

> **AIKit-Generated Brand Artwork.** The banner and logo are **generated by AIKit** from procedural artwork. They are illustrative and may not literally depict every feature or the full project scope.
<!-- aegean:brand-assets:end -->

## 📜 License

Free for personal use under the Aegean License 1.1 (AL-1.1); see [LICENSE](LICENSE). Any commercial use needs the Aegean Commercial License 1.0 (ACL-1.0); see [COMMERCIAL.md](COMMERCIAL.md).
