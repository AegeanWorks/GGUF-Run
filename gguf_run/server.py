"""Detached llama-server process management, port probing, and /health readiness."""

from __future__ import annotations

from dataclasses import dataclass
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import platform
import re
import signal
import socket
import subprocess
import time
from typing import Any, Optional, Sequence
import urllib.error
import urllib.request

from gguf_run.config import default_config_dir, write_json_atomic
from gguf_run.validation import parse_kv_cache_type, sanitize_text

RESERVED_SERVER_FLAGS = frozenset(
    {
        "-m",
        "--model",
        "-c",
        "--ctx-size",
        "-ngl",
        "--n-gpu-layers",
        "--alias",
        "-a",
        "--host",
        "--port",
        "-p",
        "--flash-attn",
        "-fa",
        "--cache-type-k",
        "--cache-type-v",
        "-ctk",
        "-ctv",
    }
)


def find_reserved_extra_arg(extra_args: Sequence[str]) -> Optional[str]:
    """Return the first extra arg that collides with a managed launcher flag."""
    for token in extra_args:
        flag = token.split("=", 1)[0].strip()
        if flag in RESERVED_SERVER_FLAGS:
            return flag
    return None


@dataclass(frozen=True)
class ServerHandle:
    """Running llama-server metadata."""

    pid: int
    model_path: str
    model_name: str
    host: str
    port: int
    ctx: int
    gpu_layers: int
    alias: str
    log_path: str
    ready: bool = True
    kv_cache_type: str = "f16"
    models: tuple[str, ...] = ()


def default_state_path() -> Path:
    return default_config_dir() / "server.json"


def default_log_path() -> Path:
    return default_config_dir() / "server.log"


def _url_host(host: str) -> str:
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def is_port_in_use(host: str, port: int) -> bool:
    """Return True if a TCP listener is accepting connections on host:port."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return False
    if not infos:
        return False
    # A hostname may resolve to several addresses (IPv4 and IPv6); probe all
    # of them so a listener on one family is not missed.
    for family, socktype, proto, _canonname, sockaddr in infos:
        try:
            with socket.socket(family, socktype, proto) as sock:
                sock.settimeout(0.4)
                if sock.connect_ex(sockaddr) == 0:
                    return True
        except OSError:
            continue
    return False


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Never follow a /health redirect: a squatter on the port must not steer the probe."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.URLError(
            f"health probe redirect blocked ({code} -> {newurl})"
        )


def _no_proxy_opener() -> urllib.request.OpenerDirector:
    # Localhost health probes must never be routed through HTTP(S)_PROXY and
    # must not follow redirects off-host.
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}), _NoRedirectHandler()
    )


def check_health(host: str, port: int, timeout: float = 1.5) -> tuple[bool, str]:
    """Query llama-server /health endpoint.

    Returns (is_ready, status_text).
    """
    url = f"http://{_url_host(host)}:{port}/health"
    req = urllib.request.Request(url, method="GET")
    opener = _no_proxy_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            if resp.status == 200:
                return True, "ok"
            return False, f"http {resp.status}"
    except urllib.error.HTTPError as exc:
        code = exc.code
        exc.close()
        if code == 503:
            return False, "loading"
        return False, f"http {code}"
    except (urllib.error.URLError, TimeoutError, OSError):
        return False, "unreachable"


MAX_MODELS_RESPONSE_BYTES = 1024 * 1024


def list_server_models(host: str, port: int, timeout: float = 1.0) -> tuple[str, ...]:
    """Best-effort GET /v1/models returning served model ids; empty on any failure."""
    url = f"http://{_url_host(host)}:{port}/v1/models"
    req = urllib.request.Request(url, method="GET")
    opener = _no_proxy_opener()
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(MAX_MODELS_RESPONSE_BYTES + 1)
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError):
        return ()
    if len(raw) > MAX_MODELS_RESPONSE_BYTES:
        return ()
    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except ValueError:
        return ()
    if not isinstance(data, dict):
        return ()
    entries = data.get("data")
    if not isinstance(entries, list):
        return ()
    ids: list[str] = []
    for item in entries:
        if isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].strip():
            ids.append(sanitize_text(item["id"].strip()))
    return tuple(ids)


def _load_state(state_path: Path) -> Optional[dict[str, Any]]:
    if not state_path.is_file():
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _windows_pid_running_ctypes(pid: int, *, require_llama_server: bool) -> Optional[bool]:
    """Fast Windows liveness/identity probe via kernel32.

    `tasklist` takes ~140 ms per probe, which burned CPU on every status poll
    and stop-loop tick; OpenProcess + GetExitCodeProcess + (for the identity
    check) QueryFullProcessImageNameW is microseconds. Returns None when the
    API cannot answer on this host, so the caller falls back to `tasklist`.
    """
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:
        return None
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    STILL_ACTIVE = 259
    ERROR_ACCESS_DENIED = 5
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel32.OpenProcess
        open_process.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        open_process.restype = wintypes.HANDLE
        get_exit_code = kernel32.GetExitCodeProcess
        get_exit_code.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        get_exit_code.restype = wintypes.BOOL
        close_handle = kernel32.CloseHandle
        close_handle.argtypes = [wintypes.HANDLE]
        close_handle.restype = wintypes.BOOL
        handle = open_process(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            error = ctypes.get_last_error()
            if error == ERROR_ACCESS_DENIED:
                # Process exists but belongs to another security context; its
                # image name cannot be verified.
                return False if require_llama_server else True
            return False
        try:
            code = wintypes.DWORD()
            if not get_exit_code(handle, ctypes.byref(code)):
                return None
            if code.value != STILL_ACTIVE:
                return False
            if not require_llama_server:
                return True
            query_name = getattr(kernel32, "QueryFullProcessImageNameW", None)
            if query_name is None:
                return None
            query_name.argtypes = [
                wintypes.HANDLE,
                wintypes.DWORD,
                wintypes.LPWSTR,
                ctypes.POINTER(wintypes.DWORD),
            ]
            query_name.restype = wintypes.BOOL
            capacity = wintypes.DWORD(1024)
            name_buffer = ctypes.create_unicode_buffer(1024)
            if not query_name(handle, 0, name_buffer, ctypes.byref(capacity)):
                return None
            return "llama-server" in name_buffer.value.lower()
        finally:
            close_handle(handle)
    except Exception:
        return None


def _windows_pid_running_tasklist(pid: int, *, require_llama_server: bool) -> bool:
    """Fallback Windows PID probe using `tasklist` CSV output."""
    try:
        proc = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH", "/FI", f"PID eq {pid}"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
            check=False,
        )
        for row in csv.reader(io.StringIO(proc.stdout or "")):
            if len(row) >= 2 and row[1].strip() == str(pid):
                if not require_llama_server:
                    return True
                return "llama-server" in row[0].strip().lower()
        return False
    except (OSError, subprocess.TimeoutExpired):
        return False


def _is_pid_running(pid: int, *, require_llama_server: bool = False) -> bool:
    if isinstance(pid, bool) or pid <= 0:
        return False
    if platform.system().lower() == "windows":
        fast = _windows_pid_running_ctypes(pid, require_llama_server=require_llama_server)
        if fast is not None:
            return fast
        return _windows_pid_running_tasklist(pid, require_llama_server=require_llama_server)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    if require_llama_server:
        cmdline_path = Path(f"/proc/{pid}/cmdline")
        if cmdline_path.is_file():
            try:
                cmd = cmdline_path.read_bytes().decode("utf-8", errors="replace").lower()
                if cmd:
                    return "llama-server" in cmd
            except OSError:
                pass
        comm_path = Path(f"/proc/{pid}/comm")
        if comm_path.is_file():
            try:
                comm = comm_path.read_text(encoding="utf-8", errors="replace").strip().lower()
                if comm:
                    return "llama-server" in comm
            except OSError:
                pass
        try:
            proc = subprocess.run(
                ["ps", "-p", str(pid), "-o", "command="],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        cmd = (proc.stdout or "").strip().lower()
        return "llama-server" in cmd
    return True


def _terminate_pid(pid: int, *, require_llama_server: bool = True) -> bool:
    """Terminate `pid` after re-verifying its identity; returns True when signaled.

    The identity check is repeated here (as well as in the caller) to narrow the
    PID-reuse window between verification and the signal/taskkill.
    """
    if pid <= 0:
        return False
    if not _is_pid_running(pid, require_llama_server=require_llama_server):
        return False
    if platform.system().lower() == "windows":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        return True
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return False
    return True


def _wait_pid_exit(pid: int, timeout: float = 4.0, *, require_llama_server: bool = True) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _is_pid_running(pid, require_llama_server=require_llama_server):
            return True
        time.sleep(0.15)
    return not _is_pid_running(pid, require_llama_server=require_llama_server)


def _force_kill_pid(pid: int) -> bool:
    """SIGKILL `pid` only after re-verifying it is still the tracked llama-server.

    Returns False when the PID is gone or now belongs to another process, so a
    reused PID can never be killed by mistake.
    """
    if pid <= 0 or platform.system().lower() == "windows":
        return False
    if not _is_pid_running(pid, require_llama_server=True):
        return False
    try:
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    except OSError:
        return False
    return True


def stop_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    state_path: Optional[Path] = None,
    stop_all_llama_servers: bool = False,
) -> list[int]:
    """Stop the tracked llama-server (and optionally any stray llama-server processes)."""
    target_state = state_path or default_state_path()
    stopped: list[int] = []
    stop_unconfirmed = False
    state = _load_state(target_state)
    ports_to_wait: set[tuple[str, int]] = {(host, port)}
    if state:
        st_host = state.get("host")
        st_port = state.get("port")
        if (
            isinstance(st_host, str)
            and isinstance(st_port, int)
            and not isinstance(st_port, bool)
            and 1 <= st_port <= 65535
        ):
            ports_to_wait.add((st_host, st_port))
        pid = state.get("pid")
        if isinstance(pid, int) and not isinstance(pid, bool):
            if _is_pid_running(pid, require_llama_server=True):
                terminated = _terminate_pid(pid)
                if not terminated:
                    # The PID vanished or no longer belongs to llama-server
                    # between the check and the signal: never report it killed.
                    if _is_pid_running(pid, require_llama_server=True):
                        stop_unconfirmed = True
                elif platform.system().lower() != "windows":
                    if not _wait_pid_exit(pid, timeout=4.0):
                        if _force_kill_pid(pid):
                            if not _wait_pid_exit(pid, timeout=2.0):
                                stop_unconfirmed = True
                        elif _is_pid_running(pid, require_llama_server=True):
                            stop_unconfirmed = True
                else:
                    # taskkill /F returns before the process tree has fully
                    # exited; confirm it is gone before reporting success.
                    if not _wait_pid_exit(pid, timeout=4.0, require_llama_server=False):
                        stop_unconfirmed = True
                stopped.append(pid)

    if stop_all_llama_servers:
        if platform.system().lower() == "windows":
            try:
                subprocess.run(
                    ["taskkill", "/IM", "llama-server.exe", "/F"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass
        else:
            try:
                subprocess.run(
                    ["pkill", "-x", "llama-server"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and any(is_port_in_use(h, p) for h, p in ports_to_wait):
        time.sleep(0.2)
    still_listening = any(is_port_in_use(h, p) for h, p in ports_to_wait)
    tracked_pid = state.get("pid") if state else None
    tracked_alive = stop_unconfirmed or (
        isinstance(tracked_pid, int)
        and not isinstance(tracked_pid, bool)
        and tracked_pid not in stopped
        and _is_pid_running(tracked_pid, require_llama_server=True)
    )
    if not still_listening and not tracked_alive:
        try:
            target_state.unlink(missing_ok=True)
        except OSError:
            pass
    return stopped


def get_server_status(
    host: str = "127.0.0.1",
    port: int = 8080,
    state_path: Optional[Path] = None,
    *,
    health_timeout: float = 1.5,
) -> dict[str, Any]:
    """Return a status dictionary for the currently running llama-server."""
    target_state = state_path or default_state_path()
    state = _load_state(target_state)
    eff_host = str(state["host"]) if state and isinstance(state.get("host"), str) and state["host"].strip() else host
    raw_port = state.get("port") if state else None
    eff_port = (
        raw_port
        if isinstance(raw_port, int) and not isinstance(raw_port, bool) and 1 <= raw_port <= 65535
        else port
    )
    ready, health_text = check_health(eff_host, eff_port, timeout=health_timeout)
    raw_pid = state.get("pid") if state else None
    pid = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
    pid_verified = _is_pid_running(pid, require_llama_server=True) if pid is not None else False
    if ready or health_text == "loading":
        alive = True
        untracked = not pid_verified
    else:
        alive = pid_verified
        untracked = False
    return {
        "running": alive or ready or health_text == "loading",
        "untracked": untracked,
        "ready": ready,
        "health": health_text,
        "pid": pid,
        "host": eff_host,
        "port": eff_port,
        "model_name": state.get("model_name") if state else None,
        "model_path": state.get("model_path") if state else None,
        "ctx": state.get("ctx") if state else None,
        "gpu_layers": state.get("gpu_layers") if state else None,
        "alias": state.get("alias") if state else None,
        "kv_cache_type": state.get("kv_cache_type") if state else None,
        "log_path": state.get("log_path") if state else None,
    }


_SENSITIVE_ARG_RE = re.compile(
    r"(--(?:api-key|api-key-file|hf-token|token|password)(?:=|[ \t]+))(\S+)",
    re.IGNORECASE,
)


def _redact_sensitive(text: str) -> str:
    return _SENSITIVE_ARG_RE.sub(r"\1<redacted>", text)


@contextlib.contextmanager
def _open_server_log(log_path: Path):
    """Open the server log for writing; mode 0600 on POSIX, default on Windows."""
    if platform.system().lower() == "windows":
        with log_path.open("wb") as handle:
            yield handle
        return
    log_fd = os.open(str(log_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(log_fd, "wb") as handle:
        yield handle


def _tail_log(log_path: Path, max_lines: int = 12, max_bytes: int = 8192) -> str:
    if not log_path.is_file():
        return ""
    try:
        size = log_path.stat().st_size
        with log_path.open("rb") as handle:
            if size > max_bytes:
                handle.seek(size - max_bytes)
            chunk = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    cleaned = sanitize_text(chunk)
    redacted = _redact_sensitive(cleaned)
    return "\n".join(redacted.splitlines()[-max_lines:])


def start_server(
    llama_server_path: Path,
    model_path: Path,
    model_name: str,
    *,
    ctx: int = 16384,
    gpu_layers: int = 99,
    host: str = "127.0.0.1",
    port: int = 8080,
    alias: str = "local-model",
    log_path: Optional[Path] = None,
    state_path: Optional[Path] = None,
    wait_ready_seconds: float = 45.0,
    flash_attn: bool = False,
    kv_cache_type: str = "f16",
    extra_args: tuple[str, ...] = (),
) -> ServerHandle:
    """Launch llama-server detached and wait for /health readiness."""
    parsed_kv = parse_kv_cache_type(kv_cache_type)
    if parsed_kv is None:
        raise ValueError(
            f"Invalid kv_cache_type {kv_cache_type!r}. "
            "Why: supported KV cache types are f16, q8_0 and q4_0. "
            "Fix: pass f16, q8_0 or q4_0."
        )
    kv_cache_type = parsed_kv
    if not llama_server_path.is_file():
        raise FileNotFoundError(
            f"llama-server binary not found at {llama_server_path}. "
            "Why: executable is missing. Fix: install llama.cpp or pass --llama-server <path>."
        )
    if not model_path.is_file():
        raise FileNotFoundError(
            f"GGUF model not found at {model_path}. "
            "Why: model file was moved or deleted. Fix: re-scan your models folder."
        )
    if isinstance(wait_ready_seconds, bool) or wait_ready_seconds < 0:
        raise ValueError(
            f"Invalid wait_ready_seconds {wait_ready_seconds!r}. "
            "Why: readiness timeout must be zero or positive. Fix: pass a non-negative number of seconds."
        )
    if is_port_in_use(host, port):
        raise RuntimeError(
            f"Port {port} is already in use on {host}. "
            f"Why: another process is listening on {host}:{port}. "
            f"Fix: run `gguf-run --stop` or choose a different `--port`."
        )

    eff_log = log_path or default_log_path()
    eff_state = state_path or default_state_path()
    eff_log.parent.mkdir(parents=True, exist_ok=True)

    argv = [
        str(llama_server_path),
        "-m",
        str(model_path),
        "-c",
        str(ctx),
        "-ngl",
        str(gpu_layers),
        "--alias",
        alias,
        "--host",
        host,
        "--port",
        str(port),
    ]
    if flash_attn:
        argv.extend(["--flash-attn", "on"])
    if kv_cache_type != "f16":
        argv.extend(["--cache-type-k", kv_cache_type, "--cache-type-v", kv_cache_type])
    if extra_args:
        conflicting = find_reserved_extra_arg(extra_args)
        if conflicting is not None:
            raise ValueError(
                f"Extra server arg '{conflicting}' conflicts with a managed option. "
                "Why: managed flags (model, ctx, gpu layers, alias, host, port) are set by GGUF-Run. "
                "Fix: remove the conflicting flag from Settings/--server-arg or change the corresponding GGUF-Run setting."
            )
        argv.extend(extra_args)

    popen_kwargs: dict[str, Any] = {
        "cwd": str(llama_server_path.parent),
        "stdin": subprocess.DEVNULL,
    }
    if platform.system().lower() == "windows":
        detached_flags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
        )
        popen_kwargs["creationflags"] = detached_flags
    else:
        popen_kwargs["start_new_session"] = True

    with _open_server_log(eff_log) as log_handle:
        popen_kwargs["stdout"] = log_handle
        popen_kwargs["stderr"] = subprocess.STDOUT
        # hygiene: allow detached llama-server daemon intentionally outlives launcher
        proc = subprocess.Popen(argv, **popen_kwargs)

    state_payload = {
        "pid": proc.pid,
        "model_path": str(model_path),
        "model_name": model_name,
        "host": host,
        "port": port,
        "ctx": ctx,
        "gpu_layers": gpu_layers,
        "alias": alias,
        "kv_cache_type": kv_cache_type,
        "log_path": str(eff_log),
    }
    try:
        write_json_atomic(eff_state, state_payload)
    except OSError:
        _terminate_pid(proc.pid)
        raise

    ready = False
    if wait_ready_seconds > 0:
        deadline = time.monotonic() + wait_ready_seconds
        while time.monotonic() < deadline:
            exit_code = proc.poll()
            if exit_code is not None:
                try:
                    eff_state.unlink(missing_ok=True)
                except OSError:
                    pass
                tail = _tail_log(eff_log)
                raise RuntimeError(
                    f"llama-server exited early with code {exit_code}. "
                    f"Why: model load or backend initialization failed. "
                    f"Fix: inspect log at {eff_log}.\n{tail}"
                )
            ok, _status = check_health(host, port, timeout=1.0)
            if ok and proc.poll() is None:
                ready = True
                break
            time.sleep(0.35)
        if not ready:
            final_exit = proc.poll()
            if final_exit is not None:
                try:
                    eff_state.unlink(missing_ok=True)
                except OSError:
                    pass
                tail = _tail_log(eff_log)
                raise RuntimeError(
                    f"llama-server exited early with code {final_exit}. "
                    f"Why: model load or backend initialization failed. "
                    f"Fix: inspect log at {eff_log}.\n{tail}"
                )

    models: tuple[str, ...] = ()
    if ready:
        # Best-effort OpenAI API check: /health means the server process is
        # up, /v1/models confirms the model is actually served.
        models = list_server_models(host, port, timeout=1.0)
    return ServerHandle(
        pid=proc.pid,
        model_path=str(model_path),
        model_name=model_name,
        host=host,
        port=port,
        ctx=ctx,
        gpu_layers=gpu_layers,
        alias=alias,
        log_path=str(eff_log),
        ready=ready,
        kv_cache_type=kv_cache_type,
        models=models,
    )
