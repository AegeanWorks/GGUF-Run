"""Detached llama-server process management, port probing, and /health readiness."""

from __future__ import annotations

from dataclasses import dataclass
import csv
import io
import json
import os
from pathlib import Path
import platform
import signal
import socket
import subprocess
import tempfile
import time
from typing import Any, Optional
import urllib.error
import urllib.request

from gguf_run.config import default_config_dir, write_json_atomic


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


def default_state_path() -> Path:
    return default_config_dir() / "server.json"


def default_log_path() -> Path:
    return Path(tempfile.gettempdir()) / "gguf-run.server.log"


def is_port_in_use(host: str, port: int) -> bool:
    """Return True if a TCP listener is accepting connections on host:port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.4)
        return sock.connect_ex((host, port)) == 0


def check_health(host: str, port: int, timeout: float = 1.5) -> tuple[bool, str]:
    """Query llama-server /health endpoint.

    Returns (is_ready, status_text).
    """
    url = f"http://{host}:{port}/health"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return True, "ok"
            return False, f"http {resp.status}"
    except urllib.error.HTTPError as exc:
        if exc.code == 503:
            return False, "loading"
        return False, f"http {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError):
        return False, "unreachable"


def _load_state(state_path: Path) -> Optional[dict[str, Any]]:
    if not state_path.is_file():
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _is_pid_running(pid: int, *, require_llama_server: bool = False) -> bool:
    if isinstance(pid, bool) or pid <= 0:
        return False
    if platform.system().lower() == "windows":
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
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    if require_llama_server:
        cmdline_path = Path(f"/proc/{pid}/cmdline")
        if cmdline_path.is_file():
            try:
                cmd = cmdline_path.read_bytes().decode("utf-8", errors="replace").lower()
                return "llama-server" in cmd
            except OSError:
                return False
    return True


def _terminate_pid(pid: int) -> None:
    if pid <= 0:
        return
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
            pass
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return


def stop_server(
    host: str = "127.0.0.1",
    port: int = 8080,
    state_path: Optional[Path] = None,
    stop_all_llama_servers: bool = False,
) -> list[int]:
    """Stop the tracked llama-server (and optionally any stray llama-server processes)."""
    target_state = state_path or default_state_path()
    stopped: list[int] = []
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
                _terminate_pid(pid)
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

    # Wait briefly for port(s) to clear
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and any(is_port_in_use(h, p) for h, p in ports_to_wait):
        time.sleep(0.2)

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
    if ready or health_text == "loading":
        alive = pid is not None
    else:
        alive = _is_pid_running(pid, require_llama_server=True) if pid is not None else False
    return {
        "running": alive or ready or health_text == "loading",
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
        "log_path": state.get("log_path") if state else None,
    }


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
    return "\n".join(chunk.splitlines()[-max_lines:])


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
    extra_args: tuple[str, ...] = (),
) -> ServerHandle:
    """Launch llama-server detached and wait for /health readiness."""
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
    if extra_args:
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

    with eff_log.open("wb") as log_handle:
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
    )
