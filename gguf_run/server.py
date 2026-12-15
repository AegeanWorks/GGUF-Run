"""Detached llama-server process management, port probing, and /health readiness."""

from __future__ import annotations

from dataclasses import dataclass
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


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if platform.system().lower() == "windows":
        try:
            proc = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3.0,
                check=False,
            )
            return str(pid) in (proc.stdout or "")
        except (OSError, subprocess.TimeoutExpired):
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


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
    if state and isinstance(state.get("pid"), int):
        pid = state["pid"]
        if _is_pid_running(pid):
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
                    ["pkill", "-f", "llama-server"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=5.0,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                pass

    # Wait briefly for port to clear
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and is_port_in_use(host, port):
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
) -> dict[str, Any]:
    """Return a status dictionary for the currently running llama-server."""
    target_state = state_path or default_state_path()
    state = _load_state(target_state)
    eff_host = str(state["host"]) if state and isinstance(state.get("host"), str) else host
    eff_port = int(state["port"]) if state and isinstance(state.get("port"), int) else port
    ready, health_text = check_health(eff_host, eff_port)
    pid = state.get("pid") if state and isinstance(state.get("pid"), int) else None
    alive = _is_pid_running(pid) if pid is not None else is_port_in_use(eff_host, eff_port)
    return {
        "running": alive or ready,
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


def _tail_log(log_path: Path, max_lines: int = 12) -> str:
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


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
    write_json_atomic(eff_state, state_payload)

    ready = False
    if wait_ready_seconds > 0:
        deadline = time.monotonic() + wait_ready_seconds
        while time.monotonic() < deadline:
            exit_code = proc.poll()
            if exit_code is not None:
                tail = _tail_log(eff_log)
                raise RuntimeError(
                    f"llama-server exited early with code {exit_code}. "
                    f"Why: model load or backend initialization failed. "
                    f"Fix: inspect log at {eff_log}.\n{tail}"
                )
            ok, _status = check_health(host, port, timeout=1.0)
            if ok:
                ready = True
                break
            time.sleep(0.35)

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
