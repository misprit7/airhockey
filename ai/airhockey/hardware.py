"""Client for the CDPR hardware master (sw/build/cdpr_master).

The master bridges sFoundation motors and the Teensy motion controller,
exposing a TCP interface for position commands and live status.
"""

from __future__ import annotations

import math
import json
import os
import socket
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import cdpr_geometry as _geom  # noqa: E402

# Step counts arrive over the wire from the Teensy, so anything decoding
# them needs its step resolution. This mirrors COUNTS_PER_REV in
# fw/include/cdpr_config.h and must be changed with it — it lives here
# rather than in shared/cdpr_geometry.h because it is a property of how the
# Teensy is configured to drive the steppers, not of the machine, and here
# is where the counts are parsed.
TEENSY_COUNTS_PER_REV = 800


def master_lost_devices(proc: Path = Path("/proc")) -> list[str]:
    """The serial devices a running cdpr_master still holds open although
    they are gone (unplugged, or the USB hub reset): its handle then points at
    a deleted /dev node. The master opens the Teensy and the motor hub once at
    start and cannot reopen them, so it times out on every command after that
    (2026-11-22: both dropped together mid-session, and the timeout's message
    blamed a second client)."""
    lost = set()
    for comm in proc.glob("[0-9]*/comm"):
        try:
            if comm.read_text().strip() != "cdpr_master":
                continue
            for fd in (comm.parent / "fd").iterdir():
                target = os.readlink(fd)
                if target.startswith("/dev/tty") and target.endswith(" (deleted)"):
                    lost.add(target[:-len(" (deleted)")])
        except OSError:
            continue
    return sorted(lost)


def usb_lost_text(lost: list[str]) -> str:
    """What to tell a person about master_lost_devices()."""
    names = [f"the Teensy ({d})" if "ACM" in d else f"the motor hub ({d})" if "XRUSB" in d else d
             for d in lost]
    return ("  The motor controller (cdpr_master) has lost its USB connection to "
            + " and ".join(names) + ":\n"
            "  unplugged, or the USB hub reset. It cannot reconnect by itself. Check the USB\n"
            "  cables and hub, then shut the motor controller down (web UI: Robot tab,\n"
            "  \"Shut down motor controller\"; terminal: Ctrl-C it) and start again.\n"
            "  The drives could not be told to disable over a lost link: if the motors still\n"
            "  hold, switch off motor power first.")


def counts_to_cable_mm(counts: float) -> float:
    """Teensy step counts -> millimetres of cable paid out."""
    return counts * (2.0 * math.pi * _geom.SPOOL_RADIUS_MM) \
        / TEENSY_COUNTS_PER_REV


class CDPRClient:
    """Connects to the CDPR master TCP server and sends position commands.

    The master runs as a separate C++ process that manages motor hardware
    (via sFoundation) and the Teensy motion controller (via USB serial).
    Protocol is simple line-based text over TCP on localhost:8421.
    """

    # Every round trip gets a deadline. Without one, a master that stops
    # responding — wedged, or merely SIGSTOP'd by a stray Ctrl-Z — parks this
    # recv forever, and because the server calls straight through to here on
    # its asyncio loop, one frozen process takes the whole UI down with it,
    # camera stream included. Callers already treat an exception as "hardware
    # went away"; the timeout is what lets that path ever run.
    RESPONSE_TIMEOUT_S = 2.0
    # ENABLE is the exception: it drives the Teensy through tensioning and
    # START, and the master allows 10 s for those internally.
    ENABLE_TIMEOUT_S = 20.0
    # TAKEUP winds in slack one motor step (0.38 mm) at a time; gives up after 120 s.
    TAKEUP_TIMEOUT_S = 135.0
    # LIMITS forwards TWO commands to the Teensy and the master waits up to
    # 5 s for each, so it can legitimately take 10 s. The default 2 s was
    # tighter than the thing it was measuring.
    LIMITS_TIMEOUT_S = 12.0

    def __init__(self, host: str = "127.0.0.1", port: int = 8421):
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None

    def connect(self) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.settimeout(self.RESPONSE_TIMEOUT_S)
        self._sock.connect((self.host, self.port))

    def close(self) -> None:
        if self._sock:
            try:
                self._send("QUIT")
            except OSError:
                pass
            self._sock.close()
            self._sock = None

    def _send(self, cmd: str, timeout: float | None = None) -> str:
        """Send a command and return the response line.

        A timeout drops the connection rather than retrying. The protocol is
        one reply per command with nothing to match them up, so a reply that
        arrives after we stopped waiting would be handed back as the answer to
        whatever we asked NEXT — every later reading off by one command, which
        reads as plausible data rather than as a fault. Closing is the only
        way to resynchronise.
        """
        if self._sock is None:
            raise ConnectionError("not connected to cdpr_master")
        try:
            self._sock.settimeout(timeout or self.RESPONSE_TIMEOUT_S)
            self._sock.sendall((cmd + "\n").encode())
            data = b""
            while b"\n" not in data:
                chunk = self._sock.recv(1024)
                if not chunk:
                    raise ConnectionError("Server closed connection")
                data += chunk
        except socket.timeout:
            self._sock.close()
            self._sock = None
            head = (f"cdpr_master did not answer {cmd.split()[0]} within "
                    f"{timeout or self.RESPONSE_TIMEOUT_S:g}s; connection dropped.\n")
            lost = master_lost_devices()
            if lost:
                raise ConnectionError(head + usb_lost_text(lost)) from None
            raise ConnectionError(
                head +
                f"  Most likely: something ELSE already holds the master — it "
                f"serves one client at a time,\n"
                f"  and the web UI in Hardware mode is the usual culprit. "
                f"Check with:  ss -tnp | grep {self.port}\n"
                f"  Less likely: the master is stopped (State: T in "
                f"/proc/<pid>/status) or its Teensy link is down."
            ) from None
        return data.decode().strip()

    def enable(self, cal_x_mm: float | None = None,
               cal_y_mm: float | None = None,
               cal_theta_deg: float | None = None) -> None:
        """Energize the motors and calibrate the Teensy.

        NOT passive: the master follows this with TENSION and START, so the
        cables take up the configured startup pretension and the control
        loop begins running.

        Pass the MEASURED mallet position if you have it — otherwise the
        master assumes the mallet sits at the centre of the robot half, and
        any error there offsets every later command:
            python vision/bin/track_mallet.py
        """
        t = self.ENABLE_TIMEOUT_S
        if cal_x_mm is None or cal_y_mm is None:
            resp = self._send("ENABLE", timeout=t)
        elif cal_theta_deg is None:
            resp = self._send(f"ENABLE {cal_x_mm:.2f} {cal_y_mm:.2f}", timeout=t)
        else:
            resp = self._send(f"ENABLE {cal_x_mm:.2f} {cal_y_mm:.2f} "
                              f"{cal_theta_deg:.2f}", timeout=t)
        if not resp.startswith("OK"):
            raise RuntimeError(f"enable failed: {resp}")

    def take_up_slack(self, taut_amps: float | None = None,
                      max_mm: float | None = None) -> dict:
        """Wind in cable slack until each drive feels its cable, then de-energize.

        MOVES THE SPOOLS (slowly, one 0.38 mm step at a time) and may slide the mallet;
        only valid while the hardware is disabled. The master energizes the
        drives, has the Teensy retract each cable whose drive current is
        still below `taut_amps` (default 0.3 A), and disables them again, so
        the mallet must be measured AFTER this and before `enable`. Closing
        the socket (`abort`) from another thread stops it.
        """
        cmd = "TAKEUP"
        if taut_amps is not None:
            cmd += f" {float(taut_amps):.2f}"
            if max_mm is not None:
                cmd += f" {float(max_mm):.0f}"
        resp = self._send(cmd, timeout=self.TAKEUP_TIMEOUT_S)
        parts = resp.split()
        if len(parts) != 10 or parts[:2] != ["OK", "TAKEUP"]:
            hint = (" Restart cdpr_master to load slack take-up."
                    if "unknown command" in resp.lower() and "firmware" not in resp.lower() else "")
            raise RuntimeError(f"slack take-up failed: {resp}.{hint}")
        values = [float(v) for v in parts[2:]]
        return {"wound_mm": values[:4], "amps": values[4:]}

    def abort(self) -> None:
        """Drop the connection without the QUIT handshake. From another
        thread this interrupts a blocking command; the master treats the
        disconnect during TAKEUP as stop and disables the drives."""
        sock, self._sock = self._sock, None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()

    def disable(self) -> None:
        """Stop Teensy motion controller and disable motors."""
        resp = self._send("DISABLE", timeout=self.ENABLE_TIMEOUT_S)
        if not resp.startswith("OK"):
            raise RuntimeError(f"CDPR disable failed: {resp}")

    def set_startup_tension(self, mm: float) -> None:
        """Configure next ENABLE while disabled; this command never moves cables."""
        mm = float(mm)
        if not math.isfinite(mm) or not 0 <= mm <= 6:
            raise ValueError('Startup pretension must be between 0 and 6 mm')
        resp = self._send(f'PRETENSION {mm:.2f}')
        if not resp.startswith('OK PRETENSION '):
            hint = ' Restart cdpr_master to load support for UI pretension.' if 'unknown' in resp.lower() else ''
            raise RuntimeError(f'Could not set startup pretension: {resp}.{hint}')

    def get_workspace(self) -> tuple[float, float, float, float]:
        """Read compiled firmware bounds without enabling or commanding motion."""
        resp = self._send('WORKSPACE')
        parts = resp.split()
        if len(parts) != 6 or parts[:2] != ['OK', 'WORKSPACE']:
            raise RuntimeError(f'Workspace verification failed: {resp}. Update master and firmware.')
        bounds = tuple(float(v) for v in parts[2:])
        if not all(math.isfinite(v) for v in bounds) or bounds[0] >= bounds[1] or bounds[2] >= bounds[3]:
            raise RuntimeError('Invalid firmware workspace bounds')
        return bounds

    def command_position(self, x_mm: float, y_mm: float, speed_mm_s: float,
                         accel_mm_s2: float | None = None) -> None:
        """Send a non-blocking position command to the Teensy.

        The Teensy handles trajectory planning. The speed and, when given,
        the accel ride along: the master forwards each to the Teensy only
        when it CHANGES (SPEED / ACCEL), so a policy that commands its
        accel per move (profile_a) costs one serial write per change and
        nothing in steady state. 0 = leave that cap alone.
        """
        if accel_mm_s2 is None:
            resp = self._send(f"CMD {x_mm:.2f} {y_mm:.2f} {speed_mm_s:.1f}")
        else:
            resp = self._send(f"CMD {x_mm:.2f} {y_mm:.2f} {speed_mm_s:.1f} {accel_mm_s2:.1f}")
        if not resp.startswith("OK"):
            raise RuntimeError(f"CDPR cmd failed: {resp}")

    def get_position(self) -> tuple[float, float, float, float]:
        """Get current paddle position and velocity from Teensy status.

        Returns (x_mm, y_mm, vx_mm_s, vy_mm_s).
        """
        resp = self._send("POS")
        if resp.startswith("OK"):
            parts = resp.split()
            return float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        raise RuntimeError(f"CDPR pos failed: {resp}")

    def get_position_sample(self) -> tuple[float, float, float, float, float]:
        """Cached position/velocity plus its real age in seconds.

        POS appends the master's CLOCK_MONOTONIC receive timestamp. This
        localhost protocol shares the host clock; a fast TCP reply does not
        make an old controller sample fresh. Older masters have unknown age
        and return infinity so callers can prefer a real camera measurement.
        """
        resp = self._send("POS")
        parts = resp.split()
        if not parts or parts[0] != "OK" or len(parts) < 5:
            raise RuntimeError(f"CDPR pos failed: {resp}")
        values = tuple(float(v) for v in parts[1:5])
        age = math.inf
        if len(parts) >= 6:
            received = float(parts[5])
            now = time.monotonic()
            if math.isfinite(received) and 0 < received <= now:
                age = now - received
        return (*values, age)

    def set_limits(self, speed_mm_s: float, accel_mm_s2: float) -> None:
        """Set the Teensy's trajectory speed and acceleration caps."""
        resp = self._send(f"LIMITS {speed_mm_s:.2f} {accel_mm_s2:.2f}",
                          timeout=self.LIMITS_TIMEOUT_S)
        if not resp.startswith("OK"):
            raise RuntimeError(f"CDPR limits failed: {resp}")

    def set_ramp(self, ramp_ms: float) -> None:
        """Set the Teensy's jerk-limit ramp (ms to slew accel 0 -> cap)."""
        resp = self._send(f"RAMP {ramp_ms:.3f}", timeout=self.LIMITS_TIMEOUT_S)
        if not resp.startswith("OK"):
            raise RuntimeError(f"CDPR ramp failed: {resp}")

    def reset_peaks(self) -> None:
        """Zero the Teensy's peak usage trackers."""
        resp = self._send("RESETPEAK")
        if not resp.startswith("OK"):
            raise RuntimeError(f"CDPR peak reset failed: {resp}")

    def get_encoders(self) -> dict:
        """Read the DRIVES' encoders, not the Teensy's step counts.

        Returns {'posn': [4 counts], 'res': [4 counts/rev], 'trq': [4 pct]}.
        The Teensy's counts say what it asked for; these say what happened.
        Only their difference distinguishes a wrong model from a motor that
        did not follow, so they are kept separate rather than merged.
        """
        resp = self._send("ENC")
        if resp.startswith("OK"):
            p = resp.split()
            return {
                "posn": [float(v) for v in p[1:5]],
                "res": [int(v) for v in p[5:9]],
                "trq": [float(v) for v in p[9:13]],
            }
        raise RuntimeError(f"CDPR enc failed: {resp}")

    def sample_drives(self, seconds: float, field: str = "encoder") -> str:
        """Log every drive's encoder (or, with field="torque", its measured
        current) as fast as the bus allows, for `seconds`.

        Returns at once with the master-relative CSV path; the file appears
        when sampling ends. Reads only.
        """
        if field not in ("encoder", "torque"):
            raise ValueError("field must be encoder or torque")
        resp = self._send(f"SAMPLE {seconds:.2f}" + (" torque" if field == "torque" else ""))
        if resp.startswith("OK SAMPLE "):
            return resp.split(maxsplit=2)[2]
        raise RuntimeError(f"CDPR sample failed: {resp}")

    def set_trim(self, counts) -> dict:
        """Per-cable length trims in step counts, positive = longer (at most
        +-40). The Teensy walks each one there at 4 mm/s while it holds; poll
        get_trim() until current == target. Returns {'current', 'target'}."""
        counts = [int(c) for c in counts]
        if len(counts) != 4:
            raise ValueError("four trims, one per cable")
        return self._parse_trim(self._send("TRIM " + " ".join(str(c) for c in counts)))

    def get_trim(self) -> dict:
        """The trims now and where they are going: {'current', 'target'}."""
        return self._parse_trim(self._send("TRIM"))

    @staticmethod
    def _parse_trim(resp: str) -> dict:
        p = resp.split()
        if len(p) != 10 or p[:2] != ["OK", "TRIM"]:
            raise RuntimeError(f"CDPR trim failed: {resp}")
        v = [int(x) for x in p[2:]]
        return {"current": v[:4], "target": v[4:]}

    def read_amps(self, reads: int = 10) -> dict:
        """Each drive's measured current, `reads` reads per drive averaged:
        {'mean': [4 A], 'sd': [4 A]}, signed as the drives report it. Read only."""
        resp = self._send(f"AMPS {int(reads)}", timeout=max(self.RESPONSE_TIMEOUT_S, 0.05 * reads + 1.0))
        p = resp.split()
        if len(p) != 10 or p[:2] != ["OK", "AMPS"]:
            raise RuntimeError(f"CDPR amps failed: {resp}")
        v = [float(x) for x in p[2:]]
        return {"mean": v[:4], "sd": v[4:]}

    def get_motor_load(self, *, metadata_only: bool = False) -> dict:
        """Read the master's cached load snapshot or recording source.

        Does not query/enable drives. Each value includes its own acquisition
        timestamps and validity; callers must not treat stale values as fresh.
        Use this on the existing client's connection (master has one owner).
        """
        resp = self._send("LOADMETA" if metadata_only else "LOAD")
        if not resp.startswith("OK "):
            raise RuntimeError(f"CDPR motor load unavailable: {resp}")
        data = json.loads(resp[3:])
        if not isinstance(data, dict):
            raise ValueError("invalid motor-load response")
        return data

    def get_status(self) -> dict:
        """Get full status including motor step counts.

        Returns dict with keys: x, y, vx, vy, c0, c1, c2, c3.
        """
        resp = self._send("STATUS")
        if resp.startswith("OK"):
            parts = resp.split()
            out = {
                "x": float(parts[1]),
                "y": float(parts[2]),
                "vx": float(parts[3]),
                "vy": float(parts[4]),
                "c0": int(parts[5]),
                "c1": int(parts[6]),
                "c2": int(parts[7]),
                "c3": int(parts[8]),
            }
            # Optional: older firmware stops at the step counts.
            if len(parts) >= 12:
                out["speed_limit"] = float(parts[9])
                out["accel_limit"] = float(parts[10])
                out["limit_flags"] = int(parts[11])
            if len(parts) >= 16:
                out["speed_frac"] = float(parts[12])
                out["accel_frac"] = float(parts[13])
                out["speed_peak"] = float(parts[14])
                out["accel_peak"] = float(parts[15])
            return out
        raise RuntimeError(f"CDPR status failed: {resp}")
