# SPDX-License-Identifier: GPL-3.0-or-later
"""Fork mcp-agent: the MCP client opens the app by itself, its bridge on."""
from __future__ import annotations

import importlib.util
import json
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: Stands in for ingetrazo.exe: after a moment, a bridge on the port.
FAKE_APP = '''
import json, socket, sys, time
time.sleep(0.3)
s = socket.socket(); s.bind(("127.0.0.1", int(sys.argv[1]))); s.listen(1)
for _ in range(int(sys.argv[2])):
    c, _a = s.accept()
    req = json.loads(c.recv(65536).split(b"\\n", 1)[0])
    c.sendall((json.dumps({"id": req["id"], "ok": True,
                           "result": {"tool": req["tool"]}}) + "\\n").encode())
    c.recv(1); c.close()
'''


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("INGETRAZO_AI_HOST", raising=False)
    monkeypatch.delenv("INGETRAZO_AI_LAUNCH", raising=False)
    monkeypatch.setenv("INGETRAZO_AI_PORT", str(_free_port()))
    monkeypatch.setenv("INGETRAZO_LAUNCH_TIMEOUT", "15")
    spec = importlib.util.spec_from_file_location(
        "_mcp_client_launch", ROOT / "scripts" / "ingetrazo_mcp.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _text(result) -> str:
    return "\n".join(c.get("text", "") for c in result["content"])


def _fake(monkeypatch, client, *argv):
    monkeypatch.setattr(client, "_launch_command",
                        lambda: [sys.executable, *map(str, argv)])


def test_a_call_opens_the_app_waits_and_says_so(client, monkeypatch, tmp_path):
    app = tmp_path / "app.py"
    app.write_text(FAKE_APP)
    _fake(monkeypatch, client, app, client.PORT, 2)
    first = client._call("query_model", {})
    assert first["isError"] is False
    assert "query_model" in _text(first)
    assert "has just been opened" in _text(first)
    # The next call finds it open: nothing is started, nothing is said.
    monkeypatch.setattr(client, "_spawn", lambda _c: pytest.fail("started"))
    assert "just been opened" not in _text(client._call("sun", {}))


def test_an_app_that_dies_is_reported_at_once(client, monkeypatch):
    _fake(monkeypatch, client, "-c", "raise SystemExit(3)")
    t0 = time.monotonic()
    out = client._call("query_model", {})
    assert out["isError"] and "exit code 3" in _text(out)
    assert time.monotonic() - t0 < 12


def test_a_bridge_the_user_switched_off_stays_off(client, monkeypatch):
    _fake(monkeypatch, client, "-c",
          f"raise SystemExit({client.BRIDGE_OFF_EXIT})")
    out = client._call("query_model", {})
    assert out["isError"] and "switched the AI bridge off" in _text(out)


def test_an_app_that_never_answers_times_out(client, monkeypatch):
    monkeypatch.setattr(client, "LAUNCH_TIMEOUT_S", 1.0)
    _fake(monkeypatch, client, "-c", "import time; time.sleep(8)")
    out = client._call("query_model", {})
    assert out["isError"] and "did not answer" in _text(out)


def test_when_it_must_not_launch(client, monkeypatch, tmp_path):
    exe = tmp_path / "ingetrazo-mcp.exe"
    monkeypatch.setattr(client.sys, "platform", "win32")
    monkeypatch.setattr(client.sys, "executable", str(exe))
    assert client._launch_command() is None             # from a checkout
    monkeypatch.setattr(client.sys, "frozen", True, raising=False)
    assert client._launch_command() is None             # no app beside it
    (tmp_path / "ingetrazo.exe").write_bytes(b"")
    assert client._launch_command() == [
        str(tmp_path / "ingetrazo.exe"), "--ai-bridge"]
    monkeypatch.setenv("INGETRAZO_AI_LAUNCH", "0")
    assert client._launch_command() is None
    monkeypatch.delenv("INGETRAZO_AI_LAUNCH")
    monkeypatch.setattr(client, "HOST", "203.0.113.9")
    assert client._launch_command() is None             # another machine


def test_the_bridge_is_released_between_calls_and_never_asked_twice(
        client, monkeypatch):
    monkeypatch.setattr(client, "_launch_command", lambda: None)
    srv = socket.socket()
    srv.bind(("127.0.0.1", client.PORT))
    srv.listen(5)
    seen, closed = [], []

    def serve():
        for n in range(3):
            conn, _ = srv.accept()
            req = json.loads(conn.recv(65536).split(b"\n", 1)[0])
            seen.append(req["tool"])
            if n < 2:
                conn.sendall((json.dumps(
                    {"id": req["id"], "ok": True, "result": {}})
                    + "\n").encode())
                conn.settimeout(5)
                closed.append(conn.recv(1) == b"")
            conn.close()                    # the third: no reply at all

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    assert client._call("sun", {})["isError"] is False
    assert client._call("undo", {})["isError"] is False
    assert client._call("run_python", {"code": "x"})["isError"] is True
    th.join(10)
    srv.close()
    assert seen == ["sun", "undo", "run_python"]
    assert closed == [True, True]


# ---- The app's side -------------------------------------------------------

class _Section:
    def __init__(self, stopped=False):
        self.stopped_by_user = stopped
        self.started = 0

    def start(self):
        self.started += 1
        return True


class _Window:
    pass


def test_request_bridge_starts_waits_or_refuses():
    from plugins.ai_bridge import request_bridge
    w = _Window()
    assert request_bridge(w) is True and w._ai_bridge_wanted
    w._ai_bridge_section = _Section()
    assert request_bridge(w) is True and w._ai_bridge_section.started == 1
    w._ai_bridge_section = _Section(stopped=True)
    assert request_bridge(w) is False and w._ai_bridge_section.started == 0


@pytest.mark.parametrize("stopped, code, busy_s", [
    (False, "ok", 0), (True, "off", 0),
    (True, "off", 4)])      # busy: waited for, not taken for nobody
def test_an_open_window_takes_the_request(monkeypatch, stopped, code, busy_s):
    import subprocess
    from PySide6.QtWidgets import QApplication
    import main
    app = QApplication.instance() or QApplication([])
    raised = []
    monkeypatch.setattr(main, "_bring_to_front", raised.append)
    w = _Window()
    w._ai_bridge_section = _Section(stopped)
    name = f"ingetrazo-bridge-test-{_free_port()}"
    server = main._serve_bridge_requests(w, name)
    assert server is not None
    ask = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, sys.argv[1])\n"
         "from PySide6.QtCore import QCoreApplication\n"
         "a = QCoreApplication([])\n"
         "import main; print(main._ask_open_window_for_bridge(sys.argv[2]))",
         str(ROOT), name], stdout=subprocess.PIPE, text=True)
    time.sleep(busy_s)
    deadline = time.monotonic() + 40
    while ask.poll() is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert ask.communicate(timeout=5)[0].strip() == code
    assert raised == ([] if stopped else [w])
    server.close()


def test_nobody_open_means_no_answer():
    from PySide6.QtCore import QCoreApplication
    import main
    _app = QCoreApplication.instance() or QCoreApplication([])
    assert main._ask_open_window_for_bridge("ingetrazo-nobody-here") is None


def test_the_toggle_remembers_a_stop_by_hand(monkeypatch):
    from plugins.ai_bridge import BridgeSection

    class S:
        running = True
        stopped_by_user = False

        def start(self):
            self.running = True

        def stop(self):
            self.running = False
    s = S()
    BridgeSection.toggle(s)
    assert s.stopped_by_user is True
    BridgeSection.toggle(s)
    assert s.stopped_by_user is False
