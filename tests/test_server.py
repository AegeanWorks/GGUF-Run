"""Mocked unit tests for gguf_run.server lifecycle, PID checks, and health probing."""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import urllib.error
import urllib.request

import gguf_run.server as server_module
from gguf_run.server import (
    _force_kill_pid,
    _is_pid_running,
    _tail_log,
    _wait_pid_exit,
    check_health,
    find_reserved_extra_arg,
    get_server_status,
    is_port_in_use,
    start_server,
    stop_server,
)


class TestServerLifecycle(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_dir = Path(self._tmp.name)

    def test_is_pid_running_windows_exact_csv_match(self) -> None:
        fake_csv = '"llama-server.exe","1234","Console","1","12,000 K"\r\n'
        fake_proc = MagicMock(stdout=fake_csv, returncode=0)
        with (
            patch("gguf_run.server.platform.system", return_value="Windows"),
            patch("gguf_run.server._windows_pid_running_ctypes", return_value=None),
            patch("gguf_run.server.subprocess.run", return_value=fake_proc),
        ):
            self.assertTrue(_is_pid_running(1234, require_llama_server=True))
            # Substring PID 123 must NOT match PID 1234
            self.assertFalse(_is_pid_running(123, require_llama_server=True))
            self.assertFalse(_is_pid_running(True))

        other_csv = '"notepad.exe","1234","Console","1","4,000 K"\r\n'
        with (
            patch("gguf_run.server.platform.system", return_value="Windows"),
            patch("gguf_run.server._windows_pid_running_ctypes", return_value=None),
            patch("gguf_run.server.subprocess.run", return_value=MagicMock(stdout=other_csv)),
        ):
            self.assertFalse(_is_pid_running(1234, require_llama_server=True))
            self.assertTrue(_is_pid_running(1234, require_llama_server=False))

    def test_is_pid_running_windows_prefers_ctypes_probe(self) -> None:
        with (
            patch("gguf_run.server.platform.system", return_value="Windows"),
            patch("gguf_run.server._windows_pid_running_ctypes", return_value=True),
            patch("gguf_run.server.subprocess.run") as proc,
        ):
            self.assertTrue(_is_pid_running(1234, require_llama_server=False))
            proc.assert_not_called()
        with (
            patch("gguf_run.server.platform.system", return_value="Windows"),
            patch("gguf_run.server._windows_pid_running_ctypes", return_value=False),
            patch("gguf_run.server.subprocess.run") as proc,
        ):
            self.assertFalse(_is_pid_running(1234, require_llama_server=True))
            proc.assert_not_called()

    @unittest.skipUnless(os.name == "nt", "Windows ctypes probe")
    def test_windows_ctypes_pid_probe_live_current_process(self) -> None:
        self.assertTrue(
            server_module._windows_pid_running_ctypes(os.getpid(), require_llama_server=False)
        )
        self.assertFalse(
            server_module._windows_pid_running_ctypes(os.getpid(), require_llama_server=True)
        )
        self.assertFalse(
            server_module._windows_pid_running_ctypes(0x7FFFFFF0, require_llama_server=False)
        )

    def test_check_health_variants(self) -> None:
        ok_resp = MagicMock()
        ok_resp.status = 200
        ok_resp.__enter__.return_value = ok_resp
        ok_opener = MagicMock()
        ok_opener.open.return_value = ok_resp
        with patch("gguf_run.server._no_proxy_opener", return_value=ok_opener):
            self.assertEqual(check_health("127.0.0.1", 8080), (True, "ok"))
            self.assertIn("timeout=", str(ok_opener.open.call_args))

        err_503 = urllib.error.HTTPError("http://127.0.0.1:8080/health", 503, "Loading", {}, None)
        busy_opener = MagicMock()
        busy_opener.open.side_effect = err_503
        with patch("gguf_run.server._no_proxy_opener", return_value=busy_opener):
            self.assertEqual(check_health("127.0.0.1", 8080), (False, "loading"))

        down_opener = MagicMock()
        down_opener.open.side_effect = urllib.error.URLError("down")
        with patch("gguf_run.server._no_proxy_opener", return_value=down_opener):
            self.assertEqual(check_health("127.0.0.1", 8080), (False, "unreachable"))

    def test_start_server_validates_inputs_and_passes_extra_args(self) -> None:
        exe = self.tmp_dir / "llama-server.exe"
        model = self.tmp_dir / "model.gguf"
        state_path = self.tmp_dir / "server.json"
        log_path = self.tmp_dir / "server.log"

        with self.assertRaises(FileNotFoundError):
            start_server(exe, model, "Demo", state_path=state_path, log_path=log_path)

        exe.write_bytes(b"exe")
        model.write_bytes(b"GGUF")

        with patch("gguf_run.server.is_port_in_use", return_value=True):
            with self.assertRaises(RuntimeError):
                start_server(exe, model, "Demo", state_path=state_path, log_path=log_path)

        fake_proc = MagicMock(pid=4242)
        fake_proc.poll.return_value = None
        with (
            patch("gguf_run.server.is_port_in_use", return_value=False),
            patch("gguf_run.server.subprocess.Popen", return_value=fake_proc) as mock_popen,
            patch("gguf_run.server.check_health", return_value=(True, "ok")),
            patch("gguf_run.server.list_server_models", return_value=("local-model",)),
        ):
            handle = start_server(
                exe,
                model,
                "Demo",
                ctx=8192,
                gpu_layers=32,
                flash_attn=True,
                extra_args=("--parallel", "2"),
                state_path=state_path,
                log_path=log_path,
            )
            self.assertTrue(handle.ready)
            self.assertEqual(handle.pid, 4242)
            argv = mock_popen.call_args[0][0]
            self.assertIn("--flash-attn", argv)
            self.assertIn("--parallel", argv)
            self.assertTrue(state_path.is_file())

    def test_find_reserved_extra_arg_flags_managed_options(self) -> None:
        self.assertIsNone(find_reserved_extra_arg([]))
        self.assertIsNone(find_reserved_extra_arg(["--parallel", "2", "--chat-template", "x"]))
        self.assertEqual(find_reserved_extra_arg(["--parallel", "2", "--port", "9000"]), "--port")
        self.assertEqual(find_reserved_extra_arg(["--model=other.gguf"]), "--model")
        self.assertEqual(find_reserved_extra_arg(["-fa", "on"]), "-fa")
        self.assertEqual(find_reserved_extra_arg(["--ctx-size=4096"]), "--ctx-size")

        exe = self.tmp_dir / "llama-server.exe"
        model = self.tmp_dir / "model.gguf"
        exe.write_bytes(b"exe")
        model.write_bytes(b"GGUF")
        with patch("gguf_run.server.is_port_in_use", return_value=False):
            with self.assertRaisesRegex(ValueError, "--port"):
                start_server(
                    exe,
                    model,
                    "Demo",
                    extra_args=("--port", "9000"),
                    state_path=self.tmp_dir / "server.json",
                    log_path=self.tmp_dir / "server.log",
                )

    def test_start_server_early_exit_cleans_state_and_raises_with_tail(self) -> None:
        exe = self.tmp_dir / "llama-server.exe"
        model = self.tmp_dir / "model.gguf"
        exe.write_bytes(b"exe")
        model.write_bytes(b"GGUF")
        state_path = self.tmp_dir / "server.json"
        log_path = self.tmp_dir / "server.log"

        fake_proc = MagicMock(pid=9999)
        fake_proc.poll.return_value = 1

        with (
            patch("gguf_run.server.is_port_in_use", return_value=False),
            patch("gguf_run.server.subprocess.Popen", return_value=fake_proc),
        ):
            with self.assertRaises(RuntimeError) as ctx_err:
                start_server(exe, model, "Demo", state_path=state_path, log_path=log_path)
            self.assertIn("exited early with code 1", str(ctx_err.exception))
            self.assertFalse(state_path.exists())

    def test_get_server_status_rejects_bool_port_and_tail_log_seeks(self) -> None:
        state_path = self.tmp_dir / "server.json"
        state_path.write_text(json.dumps({"pid": 555, "host": "127.0.0.1", "port": True}), encoding="utf-8")
        with (
            patch("gguf_run.server.check_health", return_value=(False, "unreachable")),
            patch("gguf_run.server._is_pid_running", return_value=False),
        ):
            st = get_server_status(host="127.0.0.1", port=8080, state_path=state_path)
            self.assertEqual(st["port"], 8080)
            self.assertFalse(st["running"])

        big_log = self.tmp_dir / "big.log"
        big_log.write_text(("line\n" * 3000) + "FINAL_ERROR_LINE\n", encoding="utf-8")
        tail = _tail_log(big_log, max_lines=3, max_bytes=128)
        self.assertIn("FINAL_ERROR_LINE", tail)

    def test_stop_server_only_kills_verified_tracked_pid_by_default(self) -> None:
        state_path = self.tmp_dir / "server.json"
        state_path.write_text(json.dumps({"pid": 7777, "host": "127.0.0.1", "port": 8080}), encoding="utf-8")
        calls: list[tuple[int, bool]] = []

        def fake_alive(pid: int, *, require_llama_server: bool = False) -> bool:
            calls.append((pid, require_llama_server))
            # Alive for the initial identity check, gone once termination ran.
            return len(calls) == 1

        with (
            patch("gguf_run.server._is_pid_running", side_effect=fake_alive) as mock_alive,
            patch("gguf_run.server._terminate_pid") as mock_kill,
            patch("gguf_run.server.is_port_in_use", return_value=False),
        ):
            stopped = stop_server(state_path=state_path, stop_all_llama_servers=False)
            self.assertEqual(stopped, [7777])
            mock_alive.assert_any_call(7777, require_llama_server=True)
            self.assertEqual(calls[0], (7777, True))
            mock_kill.assert_called_once_with(7777)
            self.assertFalse(state_path.exists())


    def test_force_kill_rechecks_process_identity(self) -> None:
        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server._is_pid_running", return_value=False) as mock_alive,
            patch("gguf_run.server.os.kill") as mock_kill,
        ):
            self.assertFalse(_force_kill_pid(5555))
            mock_alive.assert_called_once_with(5555, require_llama_server=True)
            mock_kill.assert_not_called()

        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server._is_pid_running", return_value=True),
            patch("gguf_run.server.os.kill") as mock_kill,
        ):
            self.assertTrue(_force_kill_pid(5555))
            mock_kill.assert_called_once_with(5555, getattr(signal, "SIGKILL", signal.SIGTERM))

    def test_wait_pid_exit_verifies_identity_by_default(self) -> None:
        with patch("gguf_run.server._is_pid_running", return_value=False) as mock_alive:
            self.assertTrue(_wait_pid_exit(5555, timeout=0.05))
            mock_alive.assert_called_with(5555, require_llama_server=True)

    def test_reserved_flags_include_short_port_alias(self) -> None:
        self.assertEqual(find_reserved_extra_arg(["-p", "9999"]), "-p")
        self.assertIsNone(find_reserved_extra_arg(["--parallel", "2"]))

    def test_start_server_rejects_negative_wait_ready_seconds(self) -> None:
        exe = self.tmp_dir / "llama-server.exe"
        model = self.tmp_dir / "model.gguf"
        exe.write_bytes(b"exe")
        model.write_bytes(b"GGUF")
        with patch("gguf_run.server.is_port_in_use", return_value=False):
            with self.assertRaisesRegex(ValueError, "wait_ready_seconds"):
                start_server(
                    exe,
                    model,
                    "Demo",
                    wait_ready_seconds=-1.0,
                    state_path=self.tmp_dir / "server.json",
                    log_path=self.tmp_dir / "server.log",
                )

    def test_is_port_in_use_probes_every_resolved_address(self) -> None:
        addrinfos = [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 8080)),
            (socket.AF_INET6, socket.SOCK_STREAM, 0, "", ("::1", 8080, 0, 0)),
        ]
        outcomes = iter([1, 0])

        class FakeSocket:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def settimeout(self, _timeout):
                return None

            def connect_ex(self, _addr):
                return next(outcomes)

        with (
            patch("gguf_run.server.socket.getaddrinfo", return_value=addrinfos),
            patch("gguf_run.server.socket.socket", side_effect=lambda *_a: FakeSocket()),
        ):
            self.assertTrue(is_port_in_use("localhost", 8080))

    def test_stop_server_posix_escalates_and_keeps_state_when_unconfirmed(self) -> None:
        state_path = self.tmp_dir / "server.json"
        state_path.write_text(json.dumps({"pid": 2222, "host": "127.0.0.1", "port": 8080}), encoding="utf-8")
        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server._is_pid_running", return_value=True),
            patch("gguf_run.server._terminate_pid") as mock_term,
            patch("gguf_run.server._wait_pid_exit", side_effect=[False, True]) as mock_wait,
            patch("gguf_run.server._force_kill_pid", return_value=True) as mock_force,
            patch("gguf_run.server.is_port_in_use", return_value=False),
        ):
            stopped = stop_server(state_path=state_path, stop_all_llama_servers=False)
        self.assertEqual(stopped, [2222])
        mock_term.assert_called_once_with(2222)
        self.assertEqual(mock_wait.call_count, 2)
        mock_force.assert_called_once_with(2222)
        self.assertFalse(state_path.exists())

        state_path.write_text(json.dumps({"pid": 2222, "host": "127.0.0.1", "port": 8080}), encoding="utf-8")
        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server._is_pid_running", return_value=True),
            patch("gguf_run.server._terminate_pid"),
            patch("gguf_run.server._wait_pid_exit", return_value=False),
            patch("gguf_run.server._force_kill_pid", return_value=True),
            patch("gguf_run.server.is_port_in_use", return_value=False),
        ):
            stop_server(state_path=state_path, stop_all_llama_servers=False)
        self.assertTrue(state_path.exists())

    def test_stop_all_uses_platform_commands(self) -> None:
        state_path = self.tmp_dir / "missing_server.json"
        with (
            patch("gguf_run.server.platform.system", return_value="Windows"),
            patch("gguf_run.server.subprocess.run") as mock_run,
            patch("gguf_run.server.is_port_in_use", return_value=False),
        ):
            stop_server(state_path=state_path, stop_all_llama_servers=True)
        mock_run.assert_called_once()
        argv = mock_run.call_args.args[0]
        self.assertEqual(argv[:2], ["taskkill", "/IM"])
        self.assertIn("llama-server.exe", argv)

        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server.subprocess.run") as mock_run,
            patch("gguf_run.server.is_port_in_use", return_value=False),
        ):
            stop_server(state_path=state_path, stop_all_llama_servers=True)
        mock_run.assert_called_once()
        self.assertEqual(mock_run.call_args.args[0], ["pkill", "-x", "llama-server"])

    def test_is_pid_running_posix_ps_fallback(self) -> None:
        fake_proc = MagicMock(stdout="llama-server -m model.gguf\n", returncode=0)
        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server.os.kill", return_value=None),
            patch("gguf_run.server.Path.is_file", return_value=False),
            patch("gguf_run.server.subprocess.run", return_value=fake_proc),
        ):
            self.assertTrue(_is_pid_running(3333, require_llama_server=True))
        fake_other = MagicMock(stdout="python train.py\n", returncode=0)
        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server.os.kill", return_value=None),
            patch("gguf_run.server.Path.is_file", return_value=False),
            patch("gguf_run.server.subprocess.run", return_value=fake_other),
        ):
            self.assertFalse(_is_pid_running(3333, require_llama_server=True))
        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server.os.kill", side_effect=OSError("no such process")),
        ):
            self.assertFalse(_is_pid_running(3333, require_llama_server=False))
        self.assertFalse(_is_pid_running(0))
        self.assertFalse(_is_pid_running(True))  # type: ignore[arg-type]

    def test_check_health_http_status_and_ipv6_url(self) -> None:
        busy = MagicMock()
        busy.status = 503
        busy.__enter__.return_value = busy
        opener = MagicMock()
        opener.open.return_value = busy
        with patch("gguf_run.server._no_proxy_opener", return_value=opener):
            self.assertEqual(check_health("127.0.0.1", 8080), (False, "http 503"))

        ok = MagicMock()
        ok.status = 200
        ok.__enter__.return_value = ok
        opener = MagicMock()
        opener.open.return_value = ok
        with patch("gguf_run.server._no_proxy_opener", return_value=opener):
            self.assertEqual(check_health("::1", 8080), (True, "ok"))
        request = opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://[::1]:8080/health")

        err_400 = urllib.error.HTTPError("http://127.0.0.1:8080/health", 400, "Bad", {}, None)
        opener = MagicMock()
        opener.open.side_effect = err_400
        with patch("gguf_run.server._no_proxy_opener", return_value=opener):
            self.assertEqual(check_health("127.0.0.1", 8080), (False, "http 400"))
        err_400.close()

    def test_start_server_payload_argv_wait_zero_and_write_failure(self) -> None:
        exe = self.tmp_dir / "llama-server.exe"
        model = self.tmp_dir / "model.gguf"
        exe.write_bytes(b"exe")
        model.write_bytes(b"GGUF")
        state_path = self.tmp_dir / "server.json"
        log_path = self.tmp_dir / "server.log"
        fake_proc = MagicMock(pid=4242)
        fake_proc.poll.return_value = None
        with (
            patch("gguf_run.server.is_port_in_use", return_value=False),
            patch("gguf_run.server.subprocess.Popen", return_value=fake_proc) as mock_popen,
            patch("gguf_run.server.check_health", return_value=(True, "ok")),
            patch("gguf_run.server.list_server_models", return_value=()),
        ):
            handle = start_server(
                exe,
                model,
                "Demo",
                ctx=8192,
                gpu_layers=12,
                host="127.0.0.1",
                port=8123,
                alias="demo",
                wait_ready_seconds=0.2,
                flash_attn=True,
                extra_args=("--parallel", "2"),
                state_path=state_path,
                log_path=log_path,
            )
        self.assertTrue(handle.ready)
        argv = mock_popen.call_args.args[0]
        self.assertEqual(
            argv,
            [
                str(exe), "-m", str(model), "-c", "8192", "-ngl", "12",
                "--alias", "demo", "--host", "127.0.0.1", "--port", "8123",
                "--flash-attn", "on", "--parallel", "2",
            ],
        )
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["pid"], 4242)
        self.assertEqual(payload["model_path"], str(model))
        self.assertEqual(payload["model_name"], "Demo")
        self.assertEqual(payload["host"], "127.0.0.1")
        self.assertEqual(payload["port"], 8123)
        self.assertEqual(payload["ctx"], 8192)
        self.assertEqual(payload["gpu_layers"], 12)
        self.assertEqual(payload["alias"], "demo")
        self.assertEqual(payload["log_path"], str(log_path))

        # wait_ready_seconds=0 returns immediately with ready False.
        fake_proc2 = MagicMock(pid=4243)
        fake_proc2.poll.return_value = None
        with (
            patch("gguf_run.server.is_port_in_use", return_value=False),
            patch("gguf_run.server.subprocess.Popen", return_value=fake_proc2),
        ):
            handle2 = start_server(
                exe, model, "Demo", wait_ready_seconds=0.0,
                state_path=state_path, log_path=log_path,
            )
        self.assertFalse(handle2.ready)

        # State write failure terminates the started process and re-raises.
        fake_proc3 = MagicMock(pid=4244)
        fake_proc3.poll.return_value = None
        with (
            patch("gguf_run.server.is_port_in_use", return_value=False),
            patch("gguf_run.server.subprocess.Popen", return_value=fake_proc3),
            patch("gguf_run.server.write_json_atomic", side_effect=OSError("disk full")),
            patch("gguf_run.server._terminate_pid") as mock_term,
        ):
            with self.assertRaises(OSError):
                start_server(
                    exe, model, "Demo", wait_ready_seconds=0.0,
                    state_path=state_path, log_path=log_path,
                )
        mock_term.assert_called_once_with(4244)

        with self.assertRaises(FileNotFoundError):
            start_server(exe, self.tmp_dir / "missing.gguf", "Demo", state_path=state_path, log_path=log_path)
        with self.assertRaises(FileNotFoundError):
            start_server(self.tmp_dir / "missing.exe", model, "Demo", state_path=state_path, log_path=log_path)

    def test_get_server_status_ready_loading_untracked_matrix(self) -> None:
        state_path = self.tmp_dir / "server.json"
        state_path.write_text(
            json.dumps({"pid": 777, "host": "127.0.0.1", "port": 8080, "model_name": "Tiny"}),
            encoding="utf-8",
        )
        with (
            patch("gguf_run.server.check_health", return_value=(True, "ok")),
            patch("gguf_run.server._is_pid_running", return_value=True),
        ):
            ready = get_server_status(state_path=state_path)
        self.assertTrue(ready["running"])
        self.assertTrue(ready["ready"])
        self.assertFalse(ready["untracked"])
        self.assertEqual(ready["model_name"], "Tiny")

        with (
            patch("gguf_run.server.check_health", return_value=(False, "loading")),
            patch("gguf_run.server._is_pid_running", return_value=True),
        ):
            loading = get_server_status(state_path=state_path)
        self.assertTrue(loading["running"])
        self.assertFalse(loading["ready"])
        self.assertEqual(loading["health"], "loading")
        self.assertFalse(loading["untracked"])

        state_path.unlink()
        with (
            patch("gguf_run.server.check_health", return_value=(True, "ok")),
            patch("gguf_run.server._is_pid_running", return_value=False),
        ):
            untracked = get_server_status(state_path=state_path)
        self.assertTrue(untracked["running"])
        self.assertTrue(untracked["untracked"])

        with patch("gguf_run.server.check_health", return_value=(False, "unreachable")):
            stopped = get_server_status(state_path=state_path)
        self.assertFalse(stopped["running"])

    def test_check_health_blocks_redirects(self) -> None:
        handler = server_module._NoRedirectHandler()
        req = urllib.request.Request("http://127.0.0.1:8080/health")
        with self.assertRaises(urllib.error.URLError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://evil.example/health")
        opener = server_module._no_proxy_opener()
        self.assertTrue(any(isinstance(h, server_module._NoRedirectHandler) for h in opener.handlers))
        # Empty ProxyHandler({}) disables env proxies; no ProxyHandler ends up registered.
        self.assertFalse(any(isinstance(h, urllib.request.ProxyHandler) for h in opener.handlers))

    def test_tail_log_redacts_secrets_and_control_chars(self) -> None:
        log_path = self.tmp_dir / "server.log"
        log_path.write_bytes(
            b"argv: llama-server --api-key=supersecret --alias m\n"
            b"cmd --token abc123 --parallel 2\n"
            b"evil \x1b]52;c;ZGF0YQ==\x07 title\n"
        )
        tail = _tail_log(log_path)
        self.assertNotIn("supersecret", tail)
        self.assertNotIn("abc123", tail)
        self.assertIn("--api-key=<redacted>", tail)
        self.assertIn("--token <redacted>", tail)
        self.assertNotIn("\x1b", tail)
        self.assertNotIn("\x07", tail)
        self.assertIn("evil ?]52", tail)

    def test_terminate_pid_rechecks_identity_before_signaling(self) -> None:
        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server._is_pid_running", return_value=False) as mock_alive,
            patch("gguf_run.server.os.kill") as mock_kill,
        ):
            self.assertFalse(server_module._terminate_pid(4321))
            mock_alive.assert_called_once_with(4321, require_llama_server=True)
            mock_kill.assert_not_called()
        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server._is_pid_running", return_value=True),
            patch("gguf_run.server.os.kill") as mock_kill,
        ):
            self.assertTrue(server_module._terminate_pid(4321))
            mock_kill.assert_called_once_with(4321, signal.SIGTERM)
        with (
            patch("gguf_run.server.platform.system", return_value="Linux"),
            patch("gguf_run.server._is_pid_running", return_value=True),
            patch("gguf_run.server.os.kill", side_effect=OSError("gone")),
        ):
            self.assertFalse(server_module._terminate_pid(4321))
        self.assertFalse(server_module._terminate_pid(0))

    def test_start_server_kv_cache_type_flags_and_models_probe(self) -> None:
        exe = self.tmp_dir / "llama-server.exe"
        model = self.tmp_dir / "model.gguf"
        exe.write_bytes(b"exe")
        model.write_bytes(b"GGUF")
        state_path = self.tmp_dir / "server.json"
        log_path = self.tmp_dir / "server.log"
        fake_proc = MagicMock(pid=5151)
        fake_proc.poll.return_value = None
        with (
            patch("gguf_run.server.is_port_in_use", return_value=False),
            patch("gguf_run.server.subprocess.Popen", return_value=fake_proc) as mock_popen,
            patch("gguf_run.server.check_health", return_value=(True, "ok")),
            patch("gguf_run.server.list_server_models", return_value=("demo",)) as mock_models,
        ):
            handle = start_server(
                exe, model, "Demo", ctx=4096, gpu_layers=10, host="127.0.0.1",
                port=8123, alias="demo", wait_ready_seconds=0.2,
                kv_cache_type="q8_0", state_path=state_path, log_path=log_path,
            )
        argv = mock_popen.call_args.args[0]
        idx = argv.index("--cache-type-k")
        self.assertEqual(argv[idx : idx + 4], ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
        self.assertTrue(handle.ready)
        self.assertEqual(handle.kv_cache_type, "q8_0")
        self.assertEqual(handle.models, ("demo",))
        mock_models.assert_called_once_with("127.0.0.1", 8123, timeout=1.0)
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        self.assertEqual(payload["kv_cache_type"], "q8_0")

        # f16 is the llama-server default: no cache-type flags are added.
        fake_proc2 = MagicMock(pid=5152)
        fake_proc2.poll.return_value = None
        with (
            patch("gguf_run.server.is_port_in_use", return_value=False),
            patch("gguf_run.server.subprocess.Popen", return_value=fake_proc2) as mock_popen2,
        ):
            handle_f16 = start_server(
                exe, model, "Demo", wait_ready_seconds=0.0,
                state_path=state_path, log_path=log_path,
            )
        self.assertNotIn("--cache-type-k", mock_popen2.call_args.args[0])
        self.assertEqual(handle_f16.kv_cache_type, "f16")
        self.assertEqual(handle_f16.models, ())

        with self.assertRaisesRegex(ValueError, "kv_cache_type"):
            start_server(
                exe, model, "Demo", wait_ready_seconds=0.0, kv_cache_type="fp32",
                state_path=state_path, log_path=log_path,
            )
        self.assertEqual(find_reserved_extra_arg(["--cache-type-k", "q8_0"]), "--cache-type-k")
        self.assertEqual(find_reserved_extra_arg(["-ctv", "q4_0"]), "-ctv")

    def test_list_server_models_parses_and_degrades(self) -> None:
        class _Resp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self, _size: int = -1) -> bytes:
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

        opener = MagicMock()
        opener.open.return_value = _Resp(
            b'{"data": [{"id": "demo"}, {"id": "evil\\u001b]0;x\\u0007"}, {"x": 1}, "bad"]}'
        )
        with patch("gguf_run.server._no_proxy_opener", return_value=opener):
            models = server_module.list_server_models("::1", 8080)
        self.assertEqual(models, ("demo", "evil?]0;x?"))
        self.assertEqual(opener.open.call_args.args[0].full_url, "http://[::1]:8080/v1/models")

        for payload in (b"not json", b"[]", b'{"data": "nope"}', b'{"data": []}'):
            opener = MagicMock()
            opener.open.return_value = _Resp(payload)
            with patch("gguf_run.server._no_proxy_opener", return_value=opener):
                self.assertEqual(server_module.list_server_models("127.0.0.1", 8080), ())
        opener = MagicMock()
        opener.open.side_effect = urllib.error.URLError("down")
        with patch("gguf_run.server._no_proxy_opener", return_value=opener):
            self.assertEqual(server_module.list_server_models("127.0.0.1", 8080), ())
        with (
            patch("gguf_run.server.MAX_MODELS_RESPONSE_BYTES", 4),
            patch("gguf_run.server._no_proxy_opener", return_value=MagicMock(open=MagicMock(return_value=_Resp(b"12345")))),
        ):
            self.assertEqual(server_module.list_server_models("127.0.0.1", 8080), ())


if __name__ == "__main__":
    unittest.main()
