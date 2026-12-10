"""The web UI's robot actions (airhockey/robot_session.py), with no robot:
a fake master client and a stand-in child process for the launcher."""
import json
import sys
import threading
import time

import pytest

from airhockey import robot_session
from airhockey.robot_session import RobotSession


class FakeClient:
    def __init__(self, log, takeup=None):
        self.log, self.takeup, self.release = log, takeup, threading.Event()

    def connect(self):
        self.log.append("connect")

    def take_up_slack(self):
        self.log.append("takeup")
        if self.takeup == "block":
            self.release.wait(5)
            raise ConnectionError("Server closed connection")
        if isinstance(self.takeup, Exception):
            raise self.takeup
        return {"wound_mm": [1.0, 2.0, 3.0, 4.0], "amps": [-0.4, 0.4, -0.4, 0.4]}

    def set_startup_tension(self, mm):
        self.log.append(("tension", mm))

    def disable(self):
        self.log.append("disable")

    def abort(self):
        self.log.append("abort")
        self.release.set()

    def close(self):
        self.log.append("close")


class FakeMaster:
    """Stands in for the cdpr_master process: 'listening' once launched."""

    def __init__(self, log, comes_up=True):
        self.log, self.comes_up, self.listening, self.pid = log, comes_up, False, 4_000_000

    def launch(self, root):
        self.log.append("launch master")
        self.listening = self.comes_up
        (root / "logs").mkdir(exist_ok=True)
        (root / "logs" / "cdpr_master.log").write_text("=== CDPR Master ===\nERROR: No Teensy found (no /dev/ttyACM* device)\n")
        return self

    def poll(self):
        return None if self.comes_up else 1

    returncode = 1

    def send_signal(self, sig):
        self.log.append("signal master")


def session(tmp_path, log, master=True, takeup=None, fake_master=None):
    fake_master = fake_master or FakeMaster(log)
    s = RobotSession(root=tmp_path, lost_devices=lambda: [], client_factory=lambda: FakeClient(log, takeup),
                     master_running=lambda: master or fake_master.listening,
                     master_launcher=fake_master.launch)
    return s


def wait_for(predicate, seconds=5.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_takeup_reports_what_each_cable_wound_in(tmp_path):
    log = []
    s = session(tmp_path, log)
    s.start_takeup()
    assert wait_for(lambda: s.status()["takeup"]["state"] == "done")
    assert s.status()["takeup"]["result"]["wound_mm"] == [1.0, 2.0, 3.0, 4.0]
    assert log == ["connect", "takeup", "close"]


def test_takeup_starts_the_motor_controller_itself(tmp_path):
    """Nobody runs cdpr_master by hand: a button that needs it launches it."""
    log = []
    s = session(tmp_path, log, master=False)
    assert s.status()["master"] is False
    s.start_takeup()
    assert wait_for(lambda: s.status()["takeup"]["state"] == "done")
    assert log == ["launch master", "connect", "takeup", "close"]
    assert s.status()["master"] is True
    # Already running: used as it is, never launched twice.
    log.clear()
    s.start_takeup()
    assert wait_for(lambda: s.status()["takeup"]["state"] == "done")
    assert log == ["connect", "takeup", "close"]
    assert s.ensure_master() is False


def test_a_controller_that_will_not_start_says_why(tmp_path):
    log = []
    s = session(tmp_path, log, master=False, fake_master=FakeMaster(log, comes_up=False))
    s.start_takeup()
    assert wait_for(lambda: s.status()["takeup"]["state"] == "error")
    message = s.status()["takeup"]["message"]
    assert "did not start (exit code 1)" in message and "No Teensy found" in message
    assert "connect" not in log and "takeup" not in log


def test_takeup_needs_a_free_robot(tmp_path):
    log = []
    s = session(tmp_path, log)
    s.hardware_ui = 1
    with pytest.raises(RuntimeError, match="Manual control is on"):
        s.start_takeup()
    with pytest.raises(RuntimeError, match="Manual control is on"):
        s.stop_master()
    assert log == []


def test_only_a_controller_started_here_is_shut_down_from_here(tmp_path):
    import subprocess
    log = []
    s = session(tmp_path, log, master=True)
    assert s.status()["master_owned"] is False
    with pytest.raises(RuntimeError, match="not started from this page"):
        s.stop_master()
    # A real child whose command line says cdpr_master, stopped by SIGINT.
    child = ("import signal, sys, time\n"
             "signal.signal(signal.SIGINT, lambda *a: sys.exit(0))\n"
             "time.sleep(30)  # cdpr_master\n")
    listening = []

    def launch(root):
        proc = subprocess.Popen([sys.executable, "-c", child], start_new_session=True)
        listening.append(proc)
        return proc
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs" / "cdpr_master.log").write_text("Listening on localhost:8421\n")
    s = RobotSession(root=tmp_path, lost_devices=lambda: [], client_factory=lambda: FakeClient(log),
                     master_running=lambda: bool(listening) and listening[0].poll() is None,
                     master_launcher=launch)
    assert s.ensure_master() is True and s.status()["master_owned"] is True
    # A restarted web server still knows it is its own.
    assert RobotSession(root=tmp_path, lost_devices=lambda: [], master_running=lambda: True).status()["master_owned"] is True
    time.sleep(0.3)             # let the child install its handler
    s.stop_master()
    assert listening[0].poll() == 0 and s.status()["master"] is False and s.status()["master_owned"] is False
    assert list((tmp_path / "logs").glob("cdpr_master-*.log"))


def test_takeup_error_and_stop_are_shown_not_raised(tmp_path):
    log = []
    s = session(tmp_path, log, takeup=RuntimeError("slack take-up failed: ERR takeup: motor 1 wound in 150 mm"))
    s.start_takeup()
    assert wait_for(lambda: s.status()["takeup"]["state"] == "error")
    assert "motor 1 wound in 150 mm" in s.status()["takeup"]["message"]
    # Stop closes the socket, which is the master's signal to disable.
    log.clear()
    s = session(tmp_path, log, takeup="block")
    s.start_takeup()
    assert wait_for(lambda: "takeup" in log)
    with pytest.raises(RuntimeError, match="slack take-up is running"):
        s.start_ai("max", 1.5)
    s.stop_takeup()
    assert wait_for(lambda: s.status()["takeup"]["state"] == "stopped")
    assert "abort" in log


CHILD = ("import signal, sys, time\n"
         "signal.signal(signal.SIGINT, lambda *a: (print('braking', flush=True), sys.exit(0)))\n"
         "print('ENABLING the drives', flush=True)\n"
         "time.sleep(30)\n")


def test_ai_runs_the_launcher_and_stops_it_with_sigint(tmp_path, monkeypatch):
    log = []
    s = session(tmp_path, log, master=False)
    commands = []

    def command(difficulty, tension_mm, running):
        commands.append(RobotSession._command(s, difficulty, tension_mm, running))
        return [sys.executable, "-c", CHILD]
    monkeypatch.setattr(s, "_command", command)
    s._marker = "ENABLING"      # what the stand-in child's command line contains
    with pytest.raises(ValueError, match="Unknown difficulty"):
        s.start_ai("impossible", 1.5)
    with pytest.raises(ValueError, match="between 0 and 6"):
        s.start_ai("easy", 9)
    s.start_ai("easy", 2.0)
    # No master running: the launcher starts its own and nothing is sent to one.
    assert commands == [["bash", "ai/bin/play.sh", "--difficulty", "easy", "--tension", "2",
                         "--park", "home"]] and log == []
    status = s.status()
    assert status["ai"]["state"] == "running" and status["ai"]["difficulty"] == "easy"
    assert status["ai"]["model"] == robot_session.models.difficulty("easy")[0] and status["ai"]["own_master"]
    assert wait_for(lambda: "ENABLING the drives" in s.status()["log"])
    with pytest.raises(RuntimeError, match="the AI is running"):
        s.start_ai("easy", 2.0)
    with pytest.raises(RuntimeError, match="the AI is running"):
        s.start_takeup()
    # A restarted web server finds the same session from the state file.
    adopted = RobotSession(root=tmp_path, lost_devices=lambda: [], master_running=lambda: False)
    adopted._marker = "ENABLING"
    assert adopted.status()["ai"]["state"] == "running" and adopted.status()["ai"]["difficulty"] == "easy"
    adopted.stop_ai()
    assert wait_for(lambda: s.status()["ai"]["state"] == "exited")
    assert s.status()["ai"]["exit_code"] == 0 and "braking" in s.status()["log"]
    assert adopted.status()["ai"]["state"] == "exited"


def test_ai_on_a_running_master_sets_its_pretension_and_keeps_it(tmp_path, monkeypatch):
    log = []
    s = session(tmp_path, log, master=True)
    seen = []
    monkeypatch.setattr(s, "_command", lambda d, t, running: seen.append(
        RobotSession._command(s, d, t, running)) or [sys.executable, "-c", "pass"])
    s.start_ai("max", 1.5)
    assert seen == [["bash", "ai/bin/play.sh", "--difficulty", "max", "--tension", "1.5", "--use-running-master",
                     "--park", "home"]]
    assert log[:3] == ["connect", ("tension", 1.5), "close"]
    assert json.loads((tmp_path / "logs" / "ai_session.json").read_text())["own_master"] is False
    assert wait_for(lambda: s.status()["ai"]["state"] == "exited")
    # The runner leaves a master it did not start with the drives holding;
    # the session ending from the UI must de-energize them.
    assert wait_for(lambda: log[3:] == ["connect", "disable", "close"])
    assert "drives disabled" in (tmp_path / "logs" / "ai_session.log").read_text()


def test_modes_come_from_the_registry():
    modes = robot_session.difficulty_modes()
    levels = [m for m in modes if m["kind"] == "level"]
    versions = [m for m in modes if m["kind"] == "version"]
    assert levels[0]["mode"] == "max" and all(5 < m["accel"] <= m["trained_accel"] for m in modes)
    assert 0 < len(versions) <= robot_session.RECENT_VERSION_LIMIT
    assert "v4.5.2" in [m["mode"] for m in versions]
    assert "v0.1.0" not in [m["mode"] for m in versions]
    assert versions[0]["mode"] == sorted([m["mode"] for m in versions], key=robot_session.models.parse, reverse=True)[0]


def test_ai_can_start_by_registered_version_number(tmp_path, monkeypatch):
    log = []
    s = session(tmp_path, log, master=False)
    seen = []
    monkeypatch.setattr(s, "_command", lambda d, t, running, **kw: seen.append(
        RobotSession._command(s, d, t, running, **kw)) or [sys.executable, "-c", "pass"])
    # v4.5.2 trained with free_request_share > 0, so default ('best') selects --shot-type auto.
    s.start_ai("v4.5.2", 1.5)
    assert seen[-1] == ["bash", "ai/bin/play.sh", "--policy", "neural:v4.5.2", "--accel", "100000",
                        "--tension", "1.5", "--shot-type", "auto", "--park", "home"]
    assert wait_for(lambda: s.status()["ai"]["state"] == "exited")
    assert s.status()["ai"]["model"] == "v4.5.2" and s.status()["ai"]["shot_mode"] == "auto"
    # Explicit override to mix omits --shot-type (run_policy's default); left passes --shot-type left.
    s.start_ai("v4.5.2", 1.5, shot_mode="mix")
    assert seen[-1] == ["bash", "ai/bin/play.sh", "--policy", "neural:v4.5.2", "--accel", "100000",
                        "--tension", "1.5", "--park", "home"]
    assert wait_for(lambda: s.status()["ai"]["state"] == "exited")
    assert s.status()["ai"]["shot_mode"] == "mix"
    s.start_ai("max", 1.5, shot_mode="left")
    assert seen[-1] == ["bash", "ai/bin/play.sh", "--difficulty", "max", "--tension", "1.5",
                        "--shot-type", "left", "--park", "home"]
    assert wait_for(lambda: s.status()["ai"]["state"] == "exited")
    with pytest.raises(ValueError, match="Unknown shot mode"):
        s.start_ai("max", 1.5, shot_mode="bogus")


def test_master_probe_reads_the_socket_table_without_connecting():
    import socket
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        port = server.getsockname()[1]
        assert not robot_session.master_listening(port)
        server.listen(1)
        server.settimeout(0.2)
        assert robot_session.master_listening(port)
        with pytest.raises(socket.timeout):      # nobody connected to find that out
            server.accept()


def test_server_routes_need_the_dialogs_confirmation_and_report_refusals(tmp_path, monkeypatch):
    """Nothing that moves the robot starts from a bare POST."""
    import asyncio
    from airhockey import server
    log = []
    fake = session(tmp_path, log, master=False)
    started = []
    monkeypatch.setattr(fake, "start_ai", lambda *a: started.append(a))
    monkeypatch.setattr(server, "ROBOT", fake)
    for body in ({}, {"confirm": "true"}, {"confirm": False}):
        assert asyncio.run(server.robot_takeup(body)) == {"ok": False, "error": "not confirmed"}
        assert asyncio.run(server.robot_ai_start(dict(body, difficulty="max"))) == {"ok": False, "error": "not confirmed"}
    assert started == [] and log == []
    refused = asyncio.run(server.robot_master_stop())
    assert refused["ok"] is False and "not started from this page" in refused["error"]
    assert asyncio.run(server.robot_ai_start({"confirm": True}))["error"] == "difficulty and tension_mm are required"
    reply = asyncio.run(server.robot_ai_start({"confirm": True, "difficulty": "easy", "tension_mm": 2}))
    assert reply["ok"] is True and started == [("easy", 2.0, False)]
    asyncio.run(server.robot_ai_start({"confirm": True, "difficulty": "easy", "tension_mm": 2, "film": True}))
    assert started[-1] == ("easy", 2.0, True)
    asyncio.run(server.robot_ai_start({"confirm": True, "difficulty": "v4.5.2", "tension_mm": 1.5, "shot_mode": "auto"}))
    assert started[-1] == ("v4.5.2", 1.5, False, "auto")
    status = asyncio.run(server.robot_status())
    assert status["ai"]["state"] == "idle" and [m["mode"] for m in status["modes"]][0] == "max"
    # A browser tab holding the hardware blocks both, with the reason.
    fake.hardware_ui = 1
    monkeypatch.undo()
    monkeypatch.setattr(server, "ROBOT", fake)
    blocked = asyncio.run(server.robot_ai_start({"confirm": True, "difficulty": "easy", "tension_mm": 2}))
    assert blocked["ok"] is False and "Manual control is on" in blocked["error"]


def test_the_real_launchers_refuse_inside_a_test_run(tmp_path):
    """The interlock itself: neither cdpr_master nor play.sh starts from pytest."""
    with pytest.raises(RuntimeError, match="refusing to start cdpr_master"):
        robot_session._refuse_in_tests("start cdpr_master")
    s = RobotSession(root=tmp_path, lost_devices=lambda: [], client_factory=lambda: FakeClient([]), master_running=lambda: False)
    with pytest.raises(RuntimeError, match="refusing to run play.sh"):
        s.start_ai("max", 1.5)
    assert s.status()["ai"]["state"] == "idle"


def test_status_says_whether_the_control_loop_can_have_realtime_priority(tmp_path):
    """The limit is inherited by the server at start and lost silently, so
    the status carries it for the Robot tab to warn about. Asked once."""
    asked = []

    def check():
        asked.append(1)
        return False

    session = RobotSession(root=tmp_path, lost_devices=lambda: [], client_factory=lambda: FakeClient([]),
                           master_running=lambda: False, realtime=check)
    assert session.status()["realtime"] is False
    assert session.status()["master_realtime"] is None        # no controller of ours to ask about
    assert len(asked) == 1
    allowed = RobotSession(root=tmp_path, lost_devices=lambda: [], client_factory=lambda: FakeClient([]),
                           master_running=lambda: False, realtime=lambda: True)
    assert allowed.status()["realtime"] is True


def test_a_controller_started_without_the_permission_is_reported(tmp_path, monkeypatch):
    session = RobotSession(root=tmp_path, lost_devices=lambda: [], client_factory=lambda: FakeClient([]),
                           master_running=lambda: True, realtime=lambda: True)
    monkeypatch.setattr(session, "_master_pid", lambda: 4242)
    monkeypatch.setattr(robot_session.os, "sched_getscheduler", lambda pid: robot_session.os.SCHED_OTHER)
    assert session.status()["master_realtime"] is False
    monkeypatch.setattr(robot_session.os, "sched_getscheduler", lambda pid: robot_session.os.SCHED_FIFO)
    assert session.status()["master_realtime"] is True



def test_a_master_that_lost_its_usb_devices_is_replaced_by_the_next_button(tmp_path):
    """Unplugged Teensy / motor hub: the old master holds dead handles for
    ever, so the next button shuts it down and starts a fresh one."""
    import subprocess
    import sys
    child = ("import signal, sys, time\n"
             "signal.signal(signal.SIGINT, lambda *a: sys.exit(0))\n"
             "time.sleep(30)  # cdpr_master\n")
    procs = []

    def launch(root):
        proc = subprocess.Popen([sys.executable, "-c", child], start_new_session=True)
        procs.append(proc)
        return proc
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs" / "cdpr_master.log").write_text("Listening on localhost:8421\n")
    lost = []
    s = RobotSession(root=tmp_path, lost_devices=lambda: list(lost), client_factory=lambda: FakeClient([]),
                     master_running=lambda: bool(procs) and procs[-1].poll() is None,
                     master_launcher=launch)
    try:
        assert s.ensure_master() is True
        assert s.ensure_master() is False and len(procs) == 1     # healthy: kept
        time.sleep(0.3)
        lost.append("/dev/ttyACM0")
        assert s.status()["master_usb_lost"] == ["/dev/ttyACM0"]
        lost.clear()                    # the fresh one opens the replugged devices
        lost_once = ["/dev/ttyACM0"]
        s._lost_devices = lambda: lost_once if procs[-1] is procs[0] else []
        assert s.ensure_master() is True
        assert procs[0].poll() == 0 and len(procs) == 2 and procs[1].poll() is None
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()


def test_a_dead_master_this_page_did_not_start_is_reported_not_stopped(tmp_path):
    s = RobotSession(root=tmp_path, lost_devices=lambda: ["/dev/ttyXRUSB0"],
                     master_running=lambda: True, master_launcher=lambda root: None)
    with pytest.raises(RuntimeError, match="motor hub"):
        s.ensure_master()


def test_an_unused_motor_controller_shuts_itself_down(tmp_path):
    import subprocess
    import sys
    child = ("import signal, sys, time\n"
             "signal.signal(signal.SIGINT, lambda *a: sys.exit(0))\n"
             "time.sleep(30)  # cdpr_master\n")
    procs = []

    def launch(root):
        proc = subprocess.Popen([sys.executable, "-c", child], start_new_session=True)
        procs.append(proc)
        return proc
    (tmp_path / "logs").mkdir(exist_ok=True)
    (tmp_path / "logs" / "cdpr_master.log").write_text("Listening on localhost:8421\n")
    clients = [0]
    s = RobotSession(root=tmp_path, lost_devices=lambda: [], client_factory=lambda: FakeClient([]),
                     master_running=lambda: bool(procs) and procs[-1].poll() is None,
                     master_launcher=launch, master_clients=lambda: clients[0])
    try:
        assert s.ensure_master() is True
        time.sleep(0.3)
        t0 = time.time()
        assert s.shut_down_idle_master(t0 + 60) is False              # not idle long enough
        assert 0 < s.status()["master_idle_off_s"] <= s.MASTER_IDLE_S
        s.hardware_ui = 1                                              # in use: the clock restarts
        assert s.shut_down_idle_master(t0 + 2 * s.MASTER_IDLE_S) is False
        s.hardware_ui = 0
        clients[0] = 1                                                 # a terminal tool on it
        assert s.shut_down_idle_master(t0 + 4 * s.MASTER_IDLE_S) is False
        clients[0] = 0
        assert s.shut_down_idle_master(t0 + 4.5 * s.MASTER_IDLE_S) is False
        assert s.shut_down_idle_master(t0 + 6 * s.MASTER_IDLE_S) is True
        assert procs[0].poll() == 0 and s.status()["master_owned"] is False
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()


def test_idle_shutdown_leaves_a_master_started_elsewhere_alone(tmp_path):
    s = RobotSession(root=tmp_path, lost_devices=lambda: [], master_running=lambda: True,
                     master_clients=lambda: 0)
    assert s.shut_down_idle_master(time.time() + 10 * s.MASTER_IDLE_S) is False


def test_film_adds_the_launcher_flag_only_when_asked(tmp_path):
    s = session(tmp_path, [], master=False)
    assert "--film" not in s._command("easy", 1.5, False)
    assert s._command("easy", 1.5, False, film=True)[-1] == "--film"
