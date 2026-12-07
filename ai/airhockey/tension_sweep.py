"""The TENSIONED calibration sweep (2026-12-06): cable geometry from points
where every cable is known to be pulling.

WHY A SECOND SWEEP
    The first one (airhockey/geometry_sweep.py, 2026-11-18) commanded each
    grid point through today's cable model and recorded where the camera saw
    the mallet and each drive's holding current. Two blind spots: a cable that
    happened to be slack constrains nothing, so its points were dropped --
    exactly the points that matter (motor 3 in front of the goal is slack in
    every play session since 2026-11-19); and current stood in for tension.

WHAT IT DOES AT EACH POINT
    1. ARRIVE slowly with no cable adjustment and record the drives'
       currents and the camera's pose as arrived: which cable is slack where.
    2. TENSION: wind in every cable pulling under TAUT_AMPS (1.5 mm at a
       time while it does not pull at all, then a 0.38 mm step at a time),
       pay out any over HARD_AMPS, through the firmware's per-cable TRIM, reading the currents between steps, until all four pull. Record
       (level A): the step counts each motor actually made (trims included),
       the camera pose and the currents.
    3. ADD TENSION along the static pattern (level B): each cable shortened in
       proportion to the share of the load it must carry at that pose
       (cable_model.tension_ratios), which to first order changes tension but
       not the pose. Record again. A -> B measures how much each cable
       stretches per amp of current (the springs, 2.10 N/mm).
    4. Go on; the adjustments run back to zero during the move. A cable that still does not pull after
       15 mm (the firmware's limit) ends the run: that is slack left from
       enabling the drives, a job for Take up cable slack.
    Then, at a few points in front of the goal, an arrival from the centre
    slowly and then at play speed, to see whether how the mallet arrives
    decides which cable is slack; and the first point once more, to see
    whether any cable slipped on its spool during the run.

WHY TENSION CANNOT BE EQUAL
    At rest the four pulls cancel in force and moment: three equations, four
    tensions, so the PATTERN is fixed by the pose and only its size is free.
    In front of the goal cables 0 and 3 carry under half what 1 and 2 do, and
    their share swings by ~0.25 per degree the mallet turns. So this does not
    aim for equal currents, only for every cable pulling.

THE FIT
    For every recorded (point, level), each cable's straight-and-wrapped
    length from its spool to its pivot (cable_model.cable_lengths), at the
    camera's position, must equal what that motor paid out (counts x spool
    circumference / 800) plus a per-cable constant plus the spring stretch.
    Unknowns: the four motor positions, each spool's radius on its own, the
    four constants; and per recorded pose the mallet's ANGLE and the size of
    the tension pattern (stretch = size x the static pattern). The angle is
    fitted, not taken from the camera: in front of the goal 1 degree decides
    which cable is slack, and the camera's absolute angle is not that good.
    Judged as before: on points the fit did not see (5 folds), and by how far
    the answer moves between folds. Nothing is applied to the robot.

LIMITS
    The camera is the reference. All four spools being off by the same
    factor looks almost like the camera's scale being off; differences
    BETWEEN spools come out cleanly either way.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "shared"))
import cable_model  # noqa: E402
import cdpr_geometry as geom  # noqa: E402

LOG_DIR = ROOT / "logs" / "tension_sweep"

# ── motion ──────────────────────────────────────────────────────────
TEST_SPEED_MM_S = 500.0
TEST_ACCEL_MM_S2 = 4000.0
FAST_SPEED_MM_S = 3000.0         # the play-speed arrivals: about a policy's
FAST_ACCEL_MM_S2 = 30000.0       # move into the goal mouth
GRID = (7, 7)                    # points along x, along y
EDGE_MM = 45.0                   # stay this far inside the workspace
ARRIVE_MM = 0.5                  # the controller is "there" within this
ARRIVE_TIMEOUT_S = 6.0
SETTLE_S = 0.5                   # after arriving, before measuring
MEASURE_S = 0.4                  # camera samples averaged per record
PROBE_YS = (-120.0, 0.0, 120.0)  # play-speed arrivals: these y offsets from
                                 # the centre line, in the goal-end column

# ── tensioning ──────────────────────────────────────────────────────
STEP_MM = geom.SPOOL_CIRCUMFERENCE_MM / 800.0     # one count of cable
TENSION_SIGN = np.array([-1.0, 1.0, -1.0, 1.0])   # drive current -> pull (A)
SLACK_AMPS = 0.25                # under this a cable is not pulling
TAUT_AMPS = 0.35                 # every cable must reach this
HARD_AMPS = 3.0                  # pay a cable out above this...
RELAX_AMPS = 2.2                 # ...and with it every cable above this, so a point does
                                 # not end at the edge of HARD and tip over it on the next move
ABORT_AMPS = 4.5                 # stop the sweep after ABORT_READS readings in a row above this
ABORT_READS = 5                  # (the far corners hold 4.5-5.7 A on arrival at 1.5 mm of
                                 # pretension with no adjustment at all: let out at once)
ABORT_NOW_AMPS = 9.0             # ...or one reading above this
HOT_PCT = 75.0                   # a drive's RMS load (% of its shutdown level) at which the
COOL_PCT = 55.0                  # sweep waits at the centre, adjustments undone, until this
COOL_TIMEOUT_S = 180.0
KEEP_PRETENSION_MM = 0.4         # every point is approached with the start-up pretension let
NEIGHBOUR_MM = 160.0             # "next to the last point": one grid step
MAX_RELEASE = 10                 # out again down to this (at most MAX_RELEASE counts): at
                                 # 1.5 mm the top edge arrived at 8 A (2026-12-06). Not all of
                                 # it: with all four slack the mallet is not held anywhere.
AMPS_READS = 12                  # per drive per recorded reading (~0.15 s)
SEARCH_READS = 5                 # per drive between tensioning steps
TRIM_SETTLE_S = 0.15             # after a trim lands, before reading
TRIM_LIMIT = 40                  # counts (15 mm) either way: the firmware's own limit
SLACK_STEP = 4                   # counts (1.5 mm) per round while a cable does not pull at all;
                                 # one count once it does. 1.5 mm adds ~1.3 A at most.
QUICK_POSE_S = 0.1               # camera look between tensioning steps
TURN_LIMIT_DEG = 1.5             # give a point up once tensioning has turned the mallet this far
MOVE_LIMIT_MM = 3.0              # or moved it this far
HELD_CABLES = 3                  # cables that must pull before the mallet counts as held
LOOSE_MOVE_MM = 15.0             # while it is not held: give up only past this far from arrival
MAX_STEPS = 45                   # tensioning rounds per point
EXTRA_MM = 0.8                   # level B: the most-loaded cable this much shorter
TRIM_WAIT_S = 6.0

# ── fit ─────────────────────────────────────────────────────────────
MIN_POINTS = 16
FOLDS = 5
# The per-pose angle correction costs as much as this many mm of cable per mm
# it moves the pivot: 1.0 trusts the camera's RELATIVE angle about as well as
# a cable length. Its constant offset is free.
ANGLE_PRIOR_MM_PER_MM = 1.0
COUNTS_PER_REV = 800.0


def grid_points(box: tuple[float, float, float, float] | None = None) -> list[tuple[float, float]]:
    """Serpentine over the grid, column by column toward the goal end, so the
    hot goal-end column comes last."""
    x0, x1, y0, y1 = box or (geom.WS_MIN_X, geom.WS_MAX_X, geom.WS_MIN_Y, geom.WS_MAX_Y)
    xs = np.linspace(x0 + EDGE_MM, x1 - EDGE_MM, GRID[0])
    ys = np.linspace(y0 + EDGE_MM, y1 - EDGE_MM, GRID[1])
    pts = []
    for i, x in enumerate(xs):
        for y in (ys if i % 2 == 0 else ys[::-1]):
            pts.append((float(x), float(y)))
    return pts


def probe_points(box=None) -> list[tuple[float, float]]:
    """Points in front of the goal for the slow-vs-play-speed arrivals."""
    x0, x1, y0, y1 = box or (geom.WS_MIN_X, geom.WS_MAX_X, geom.WS_MIN_Y, geom.WS_MAX_Y)
    x = x1 - EDGE_MM
    cy = 0.5 * (y0 + y1)
    return [(float(x), float(min(max(cy + dy, y0 + EDGE_MM), y1 - EDGE_MM))) for dy in PROBE_YS]


def anchors_now() -> np.ndarray:
    return np.column_stack([geom.MOTOR_X, geom.MOTOR_Y]).astype(float)


def static_pattern(x: float, y: float, theta: float | None) -> np.ndarray:
    """Each cable's share of the load at this pose (largest = 1), today's geometry."""
    th = geom.MALLET_THETA_RAD if theta is None or not math.isfinite(theta) else theta
    return cable_model.tension_ratios(anchors_now(), np.array([[x, y]]), np.array([th]))[0]


class SweepAborted(RuntimeError):
    pass


class TensionSweep:
    """Run the sweep against a rig. Same lifecycle as follow_test.FollowTest
    (start / stop / running / progress / result / error), so the server runs
    it the same way.

    client   the CDPRClient interface: get_status, command_position,
             set_limits, set_trim, get_trim, read_amps. Owned exclusively
             while running.
    camera   callable -> (t, x_mm, y_mm, theta_rad) or None.
    """

    def __init__(self, client, camera, on_status=None, log_dir=None,
                 clock=time.time, sleep=time.sleep,
                 box: tuple[float, float, float, float] | None = None,
                 pretension_mm: float | None = None):
        self.client = client
        self.camera = camera
        self.on_status = on_status
        self.log_dir = Path(log_dir) if log_dir is not None else LOG_DIR
        self.clock = clock
        self.sleep = sleep
        self.box = box
        self.points = grid_points(box)
        self.probes = probe_points(box)
        x0, x1, y0, y1 = box or (geom.WS_MIN_X, geom.WS_MAX_X, geom.WS_MIN_Y, geom.WS_MAX_Y)
        self.centre = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        # One entry per step the progress line counts: grid points, two
        # arrivals per probe, the repeat of the first point.
        self.segments = ([f"point {i + 1}" for i in range(len(self.points))]
                         + [f"goal arrival {i + 1} {s}" for i in range(len(self.probes)) for s in ("slow", "fast")]
                         + ["point 1 again"])
        self.records: list[dict] = []
        self.result: dict | None = None
        self.error: str | None = None
        self.progress = {"segment": "", "i": 0, "n": len(self.segments), "elapsed_s": 0.0,
                         "gap_mm": None, "estimate_s": 7.0 * len(self.points) + 9.0 * len(self.probes) * 2 + 10}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0
        self._trim = [0, 0, 0, 0]
        self._base = [0, 0, 0, 0]       # the adjustment every point starts from (set in run)
        self.pretension_mm = pretension_mm
        self._last = None               # (x, y, trims) of the last point that ended taut
        self._over = 0

    # ── lifecycle ────────────────────────────────────────────────────

    def start(self) -> None:
        self._thread = threading.Thread(target=self._guarded, daemon=True)
        self._thread.start()

    def stop(self, join_s: float | None = None) -> None:
        self._stop.set()
        if join_s is not None and self._thread is not None:
            self._thread.join(join_s)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def _guarded(self) -> None:
        try:
            self.run()
        except Exception as e:                       # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"

    # ── primitives ───────────────────────────────────────────────────

    def _check_stop(self):
        if self._stop.is_set():
            raise SweepAborted("stopped")

    def _status(self) -> dict:
        s = self.client.get_status()
        if self.on_status:
            self.on_status(s)
        return s

    def _step(self, name: str):
        self.progress.update(segment=name, i=self.progress["i"] + 1,
                             elapsed_s=round(self.clock() - self._t0, 1))

    def _go(self, x: float, y: float, speed: float) -> None:
        self.client.command_position(x, y, speed)
        deadline = self.clock() + ARRIVE_TIMEOUT_S
        while True:
            self._check_stop()
            s = self._status()
            if (math.hypot(s["x"] - x, s["y"] - y) <= ARRIVE_MM
                    and math.hypot(s.get("vx", 0.0), s.get("vy", 0.0)) < 1.0):
                break
            if self.clock() > deadline:
                raise RuntimeError(f"the controller did not reach ({x:.0f}, {y:.0f})")
            self.sleep(0.02)
        self.sleep(SETTLE_S)

    def _retreat(self) -> None:
        """Adjustments back to zero and the mallet to the centre, and WAIT
        until the controller reports it there. The server holds the mallet
        wherever the last status put it once the run ends, and the runs of
        2026-12-06 that ended in a far corner were held there at ~5 A until
        motor 0's RMS limit shut it down."""
        try:
            self.client.set_trim([0, 0, 0, 0])
            self._trim = [0, 0, 0, 0]
        except Exception:                            # noqa: BLE001
            pass
        try:
            self.client.set_limits(TEST_SPEED_MM_S, TEST_ACCEL_MM_S2)
            self.client.command_position(*self.centre, TEST_SPEED_MM_S)
            deadline = self.clock() + ARRIVE_TIMEOUT_S
            while self.clock() < deadline:
                st = self._status()
                if math.hypot(st["x"] - self.centre[0], st["y"] - self.centre[1]) <= ARRIVE_MM:
                    break
                self.sleep(0.02)
        except Exception:                            # noqa: BLE001
            pass

    def _release_counts(self) -> int:
        """Counts every cable is let out while the sweep visits its points:
        the pretension the drives were enabled with, less KEEP_PRETENSION_MM.
        The sweep does its own tensioning; arriving pre-tensioned only heats
        the drives. 0 when the controller does not say what the pretension is."""
        mm = self.pretension_mm
        if mm is None:
            read = getattr(self.client, "get_motor_load", None)
            try:
                mm = float(read()["context"]["startup_tension_mm"]) if read else None
            except Exception:                        # noqa: BLE001
                mm = None
        if mm is None or not math.isfinite(mm) or mm <= 0:
            return 0
        return int(max(0, min(MAX_RELEASE, round((mm - KEEP_PRETENSION_MM) / STEP_MM))))

    def _rms_pct(self) -> float | None:
        """The hottest drive's RMS load, % of its shutdown level; None if unknown."""
        read = getattr(self.client, "get_motor_load", None)
        if read is None:
            return None
        try:
            vals = [m["rms_pct"]["value"] for m in read().get("motors", []) if m.get("rms_pct", {}).get("valid")]
        except Exception:                            # noqa: BLE001
            return None
        return max(vals) if vals else None

    def _cool(self) -> None:
        hot = self._rms_pct()
        if hot is None or hot < HOT_PCT:
            return
        name = self.progress["segment"]
        self._retreat()
        deadline = self.clock() + COOL_TIMEOUT_S
        while True:
            self._check_stop()
            hot = self._rms_pct()
            if hot is None or hot <= COOL_PCT:
                break
            if self.clock() > deadline:
                raise RuntimeError(f"a drive stayed at {hot:.0f}% of its RMS limit after {COOL_TIMEOUT_S:.0f} s at the centre")
            self.progress["segment"] = f"cooling the drives ({hot:.0f}% of the RMS limit)"
            self.progress["elapsed_s"] = round(self.clock() - self._t0, 1)
            self.sleep(1.0)
        self.progress["segment"] = name

    def _set_trim(self, trim) -> None:
        trim = [int(max(-TRIM_LIMIT, min(TRIM_LIMIT, c))) for c in trim]
        self.client.set_trim(trim)
        deadline = self.clock() + TRIM_WAIT_S
        while True:
            self._check_stop()
            if self.client.get_trim()["current"] == trim:
                break
            if self.clock() > deadline:
                raise RuntimeError("the firmware did not apply the cable trims")
            self.sleep(0.02)
        self._trim = trim
        self.sleep(TRIM_SETTLE_S)

    def _pulls(self, reads: int = AMPS_READS) -> tuple[np.ndarray, np.ndarray]:
        a = self.client.read_amps(reads)
        pull = TENSION_SIGN * np.asarray(a["mean"], float)
        top = float(np.abs(pull).max())
        self._over = self._over + 1 if top > ABORT_AMPS else 0
        if top > ABORT_NOW_AMPS or self._over >= ABORT_READS:
            raise RuntimeError(f"a drive held {top:.1f} A; stopping the sweep")
        return pull, np.asarray(a["sd"], float)

    def _camera_pose(self, seconds: float = MEASURE_S) -> tuple[float, float, float] | None:
        """Median camera pose over `seconds`; None if the camera saw nothing."""
        seen, last_t = [], None
        end = self.clock() + seconds
        while self.clock() < end:
            c = self.camera() if self.camera else None
            if c is not None and c[0] != last_t:
                last_t = c[0]
                th = c[3] if len(c) > 3 and c[3] is not None else float("nan")
                seen.append((c[1], c[2], th))
            self.sleep(0.01)
        if len(seen) < 3:
            return None
        a = np.array(seen, float)
        th = a[:, 2][np.isfinite(a[:, 2])]
        return float(np.median(a[:, 0])), float(np.median(a[:, 1])), (float(np.median(th)) if len(th) else float("nan"))

    def _record(self, point: int, kind: str, target) -> dict:
        pull, sd = self._pulls()
        cam = self._camera_pose()
        s = self._status()
        rec = dict(point=point, kind=kind, target=[float(target[0]), float(target[1])],
                   counts=[int(s["c0"]), int(s["c1"]), int(s["c2"]), int(s["c3"])],
                   controller=[float(s["x"]), float(s["y"])], trim=list(self._trim), base=list(self._base),
                   pull=[round(float(v), 4) for v in pull], pull_sd=[round(float(v), 4) for v in sd],
                   camera=None if cam is None else [cam[0], cam[1]],
                   camera_theta=None if cam is None or not math.isfinite(cam[2]) else cam[2],
                   t=round(self.clock() - self._t0, 2))
        if cam is not None:
            self.progress["gap_mm"] = round(math.hypot(cam[0] - s["x"], cam[1] - s["y"]), 1)
        self.records.append(rec)
        return rec

    def _tension(self, point: int, target, pull=None) -> None:
        """Steps 2 and 3 at the current point.

        Three moves, in this order of precedence:
          not pulling     that cable in alone, SLACK_STEP at a time. A loose
                          cable does not move the mallet until it bites.
                          This comes first even when another cable is over
                          HARD_AMPS: with a cable slack the other three are
                          not in the four-cable pattern, so "all four out
                          together" pays the slack one out further and moves
                          the mallet (the table, 2026-12-06: point 1 was given
                          up in 3 s with cable 2 looser than it arrived).
                          Only above ABORT_AMPS do the pulling cables go out
                          first, and the slack one stays where it is.
          too hard        all four out together, each in proportion to its
                          own pull: less tension, same pose.
          pulling a bit   all four in together the same way (more tension,
                          same pose) while there is room under RELAX_AMPS,
                          else that cable alone, a count at a time.
        Winding one cable against three taut ones TURNS the mallet, and a
        cable whose share of the load is near zero at this pose can only be
        made to pull that way. The camera watches for it: once the mallet
        has turned TURN_LIMIT_DEG or moved MOVE_LIMIT_MM from where it was
        when HELD_CABLES cables first pulled (its arrival, if they did then),
        the point is given up as "not taut" and the trims go back
        to what they were, so a turn never carries to the next point.
        """
        # `pull`: the arrival record's reading, when the caller has just taken it.
        # Reading again first would count an arrival over ABORT_AMPS twice and
        # leave room for one letting-out step instead of two before the run ends.
        if pull is None:
            pull, _ = self._pulls(SEARCH_READS)
        pull = np.asarray(pull, float)
        start = list(self._trim)
        trim = list(start)
        pose0 = self._camera_pose(QUICK_POSE_S)
        # The turn / move check compares against `ref`, the pose when the
        # mallet was last seen HELD (HELD_CABLES pulling). With fewer pulling
        # nothing holds it, the first winding shifts it a few mm, and that
        # is not a cable dragging it off: on the table (2026-12-06) about ten
        # points whose cables all arrived slack were given up after one step.
        ref = pose0 if int((pull >= SLACK_AMPS).sum()) >= HELD_CABLES else None
        taut = False
        relaxing = False
        relaxes = 0
        turned = False
        for _ in range(MAX_STEPS):
            self._check_stop()
            was = relaxing
            slack = pull < SLACK_AMPS
            take_up = bool(slack.any() and pull.max() <= ABORT_AMPS)
            # Once a cable is over HARD, keep letting out until all are under RELAX
            # (not while a cable is slack: see the docstring).
            relaxing = bool(not take_up and ((pull > HARD_AMPS).any() or (relaxing and (pull > RELAX_AMPS).any())))
            low = pull < TAUT_AMPS
            if not relaxing and not low.any():
                taut = True
                break
            if relaxing and not was:
                relaxes += 1
                if relaxes > 2:                 # in, out, in again: this pose will not have it
                    break
            # "All four together, same pose" = each cable by an amount in
            # proportion to its OWN measured pull: the springs are alike, so
            # that scales every tension by the same factor and the balance
            # holds. (The computed static pattern is no use for this at the
            # far edge: it changes sign within a degree of mallet angle.)
            share = np.clip(pull, 0.0, None) / max(float(pull.max()), 1e-6)
            if relaxing:
                top = pull.max()
                step = np.rint(share * (8 if top > ABORT_AMPS else 4 if top > HARD_AMPS + 0.7 else 2)).astype(int)
                step = np.where(slack, 0, step)     # never pay out a cable that is not pulling
            elif slack.any():
                step = np.where(slack, -SLACK_STEP, 0)
            elif pull.max() < RELAX_AMPS - 0.4:
                step = np.minimum(-np.rint(share * 2).astype(int), np.where(low, -1, 0))
            else:
                step = np.where(low, -1, 0)
            new = [max(-TRIM_LIMIT, min(TRIM_LIMIT, int(t + d))) for t, d in zip(trim, step)]
            if new == trim:                     # every cable that should move is at its limit
                break
            trim = new
            self._set_trim(trim)
            pull, _ = self._pulls(SEARCH_READS)
            pose = self._camera_pose(QUICK_POSE_S) if pose0 is not None else None
            if pose is None:
                continue
            if int((pull >= SLACK_AMPS).sum()) < HELD_CABLES:
                ref = None
                if math.hypot(pose[0] - pose0[0], pose[1] - pose0[1]) > LOOSE_MOVE_MM:
                    turned = True
                    break
            elif ref is None:
                ref = pose                  # held from here on: judge movement from this pose
            elif (math.hypot(pose[0] - ref[0], pose[1] - ref[1]) > MOVE_LIMIT_MM
                    or (math.isfinite(pose[2]) and math.isfinite(ref[2])
                        and abs(math.degrees(pose[2] - ref[2])) > TURN_LIMIT_DEG)):
                turned = True
                break
        rec = self._record(point, "taut" if taut else "not taut", target)
        if not taut:
            gone = [m for m in range(4) if trim[m] <= -TRIM_LIMIT and rec["pull"][m] < SLACK_AMPS]
            self._set_trim(start)
            if gone and not turned:
                raise RuntimeError(
                    "cable " + " and ".join(str(m) for m in gone) + f" still does not pull after winding in "
                    f"{TRIM_LIMIT * STEP_MM:.0f} mm, the most this sweep may take. That much slack is not a "
                    "geometry error: turn Hardware off, press Take up cable slack, turn Hardware on and run the sweep again")
            return
        # Level B: shorten along the static pattern at this pose, record, and
        # come back to level A.
        level_a = list(self._trim)
        self._last = (float(target[0]), float(target[1]), list(level_a))
        x, y = rec["camera"] if rec["camera"] else rec["controller"]
        share = np.clip(static_pattern(x, y, rec["camera_theta"]), 0.0, 1.0)
        extra = np.rint(-EXTRA_MM / STEP_MM * share).astype(int)
        if extra.any():
            self._set_trim([t + int(e) for t, e in zip(level_a, extra)])
            pull, _ = self._pulls(SEARCH_READS)
            if pull.max() <= HARD_AMPS + 0.5:
                self._record(point, "taut+", target)
            self._set_trim(level_a)

    def _measure_point(self, point: int, x: float, y: float, name: str) -> None:
        """Every point starts from zero adjustment. Keeping the last point's
        was tried on the table (2026-12-06): cable 2 needed 14 mm wound in at
        (1245, 106) and none 600 mm along the same edge, so the kept 14 mm
        dragged the mallet 15 mm off and a drive shut down at 8.5 A. The
        trims run back DURING the move, which costs no time."""
        self._step(name)
        self._cool()
        # What the last point had to LET OUT is kept for a neighbouring point
        # (never what it wound in: that is what dragged the mallet off). Along
        # the top edge the arrivals were 5, 7.5, 8.9, 8.8, 8.8 and then 9.2 A
        # with nothing let out, and the point before each needed 4-8 mm out.
        approach = list(self._base)
        if self._last is not None and math.hypot(x - self._last[0], y - self._last[1]) <= NEIGHBOUR_MM:
            approach = [max(b, t) for b, t in zip(self._base, self._last[2])]
        self.client.set_trim(approach)
        self._go(x, y, TEST_SPEED_MM_S)
        self._set_trim(approach)                # waits for whatever is left
        self._record(point, "arrived", (x, y))
        self._tension(point, (x, y))

    # ── the run ──────────────────────────────────────────────────────

    def run(self) -> dict:
        self._t0 = self.clock()
        monotonic_t0 = time.monotonic()
        stopped = False
        abort = None
        try:
            self._base = [self._release_counts()] * 4
            self._set_trim(self._base)
            for i, (x, y) in enumerate(self.points):
                self._measure_point(i, x, y, f"point {i + 1}")
            # Slow vs play-speed arrivals in front of the goal, both from the
            # centre and with the trims at zero, as in play.
            self._set_trim([0, 0, 0, 0])
            for k, (x, y) in enumerate(self.probes):
                for speed_name in ("slow", "fast"):
                    self._step(f"goal arrival {k + 1} {speed_name}")
                    self._go(*self.centre, TEST_SPEED_MM_S)
                    if speed_name == "fast":
                        self.client.set_limits(FAST_SPEED_MM_S, FAST_ACCEL_MM_S2)
                        try:
                            self._go(x, y, FAST_SPEED_MM_S)
                        finally:
                            self.client.set_limits(TEST_SPEED_MM_S, TEST_ACCEL_MM_S2)
                    else:
                        self._go(x, y, TEST_SPEED_MM_S)
                    self._record(-1 - k, f"arrived {speed_name}", (x, y))
            x, y = self.points[0]
            self._measure_point(len(self.points), x, y, "point 1 again")
        except SweepAborted:
            stopped = True
        except Exception as e:                       # noqa: BLE001
            # Keep what was measured: the report says why it ended.
            stopped = True
            abort = f"{type(e).__name__}: {e}"
        finally:
            self._retreat()
        self.result = {"sequence": "tension sweep", "stopped_early": stopped, "abort_reason": abort,
                       "monotonic_t0": monotonic_t0, "points": [list(p) for p in self.points],
                       "probes": [list(p) for p in self.probes], "records": self.records,
                       "released_mm": round(self._base[0] * STEP_MM, 2)}
        self.result.update(self._write_log(self.result))
        return self.result

    def _write_log(self, data: dict) -> dict:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            path = self.log_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
            with open(path, "w") as f:
                json.dump(data, f, indent=1)
            return {"log_json": str(path)}
        except OSError as e:
            return {"log_error": str(e)}


# ── the fit ─────────────────────────────────────────────────────────

def _observations(records: list[dict]) -> dict:
    """The fit's input: every taut record the camera saw."""
    use = [r for r in records if r["kind"] in ("taut", "taut+") and r.get("camera") is not None]
    cam_theta = np.array([np.nan if r.get("camera_theta") is None else r["camera_theta"] for r in use], float)
    return dict(camera=np.array([r["camera"] for r in use], float).reshape(-1, 2),
                counts=np.array([r["counts"] for r in use], float).reshape(-1, 4),
                pull=np.array([r["pull"] for r in use], float).reshape(-1, 4),
                point=np.array([r["point"] for r in use], int),
                kind=[r["kind"] for r in use], camera_theta=cam_theta)


class _Model:
    """Residuals for one geometry.

    Per recorded pose: the mallet's angle and the size of the tension
    pattern. The angle is the camera's plus ONE offset for the whole run
    (where the markers sit on the mallet relative to the cable pivots is not
    known to a degree) plus a small per-pose correction held near zero by a
    prior worth ANGLE_PRIOR_MM of cable at the pivot per radian x ATTACH_R.
    Left wholly free, the angle hides geometry errors: turning the mallet is
    a way to make four lengths agree.
    """

    def __init__(self, obs: dict, geometry: bool):
        self.cam = obs["camera"]
        self.counts = obs["counts"]
        self.n = len(self.cam)
        self.geometry = geometry
        self.anchors0 = anchors_now()
        self.ref = cable_model.wrap_reference(self.anchors0, np.array([geom.HOME_X, geom.HOME_Y]))
        th0 = obs["camera_theta"]
        self.seen = np.isfinite(th0)
        self.theta_cam = np.where(self.seen, th0, geom.MALLET_THETA_RAD)
        # global: 8 anchor shifts + 4 radius changes (geometry only), 4 offsets, the camera angle offset
        self.n_global = (12 if geometry else 0) + 5

    def unpack(self, p):
        k = 0
        if self.geometry:
            shift, dr = p[:8].reshape(4, 2), p[8:12]
            k = 12
        else:
            shift, dr = np.zeros((4, 2)), np.zeros(4)
        off = p[k:k + 4]
        cam_offset = p[k + 4]
        d_theta = p[self.n_global:self.n_global + self.n]
        theta = self.theta_cam + np.where(self.seen, cam_offset, 0.0) + d_theta
        size = p[self.n_global + self.n:]
        return shift, dr, off, theta, size, cam_offset, d_theta

    def length_residuals(self, p):
        shift, dr, off, theta, size, *_ = self.unpack(p)
        anchors = self.anchors0 + shift
        radius = geom.SPOOL_RADIUS_MM + dr
        true = cable_model.cable_lengths(anchors, self.cam, theta, spool_r=radius, ref=self.ref)
        paid = self.counts * (2.0 * np.pi * radius / COUNTS_PER_REV)[None, :]
        share = cable_model.tension_ratios(anchors, self.cam, theta, spool_r=radius)
        return (true - paid - off[None, :] - size[:, None] * share).ravel()

    def residuals(self, p):
        *_, d_theta = self.unpack(p)
        prior = np.where(self.seen, d_theta * geom.ATTACH_R_MM / ANGLE_PRIOR_MM_PER_MM, 0.0)
        return np.concatenate([self.length_residuals(p), prior])

    def sparsity(self, with_globals: bool = True):
        """Each pose's angle and size touch only its own residuals."""
        from scipy.sparse import lil_matrix
        g = self.n_global if with_globals else 0
        s = lil_matrix((5 * self.n, g + 2 * self.n), dtype=int)
        if g:
            s[:4 * self.n, :g] = 1
        for i in range(self.n):
            s[4 * i:4 * i + 4, g + i] = 1
            s[4 * i:4 * i + 4, g + self.n + i] = 1
            s[4 * self.n + i, g + i] = 1
        return s

    def start(self, globals_=None):
        p = np.zeros(self.n_global + 2 * self.n)
        if globals_ is not None:
            p[:self.n_global] = globals_
        else:
            # Each cable's constant starts at its median disagreement: the
            # lengths carry an arbitrary per-cable constant (hundreds of mm),
            # and from zero the robust loss is too flat to find it.
            true = cable_model.cable_lengths(self.anchors0, self.cam, self.theta_cam, ref=self.ref)
            paid = self.counts * (2.0 * np.pi * geom.SPOOL_RADIUS_MM / COUNTS_PER_REV)
            k = self.n_global - 5
            p[k:k + 4] = np.median(true - paid, axis=0)
        return p


def _solve(obs: dict, geometry: bool, fixed_globals=None):
    """Least squares. With `fixed_globals`, only the per-pose angle and size
    (and nothing else) are solved: scoring points the fit did not see."""
    m = _Model(obs, geometry)
    if fixed_globals is None:
        sol = least_squares(m.residuals, m.start(), loss="soft_l1", f_scale=0.5, x_scale="jac",
                            jac_sparsity=m.sparsity())
        return sol.x, m
    g = np.asarray(fixed_globals)
    f = lambda q: m.residuals(np.concatenate([g, q]))          # noqa: E731
    sol = least_squares(f, np.zeros(2 * m.n), loss="soft_l1", f_scale=0.5, x_scale="jac",
                        jac_sparsity=m.sparsity(with_globals=False))
    return np.concatenate([g, sol.x]), m


def _subset(obs: dict, keep: np.ndarray) -> dict:
    return {k: (v[keep] if isinstance(v, np.ndarray) else [x for x, s in zip(v, keep) if s]) for k, v in obs.items()}


def _rms(r):
    r = np.asarray(r)
    return float(np.sqrt(np.mean(r * r))) if r.size else float("nan")


def fit(records: list[dict]) -> dict:
    obs = _observations(records)
    points = np.unique(obs["point"])
    if len(points) < MIN_POINTS:
        raise ValueError(f"only {len(points)} points had every cable pulling and the camera's view; "
                         f"the fit needs {MIN_POINTS}")
    p_now, m_now = _solve(obs, geometry=False)
    p_fit, m_fit = _solve(obs, geometry=True)
    held_now, held_fit, spread = [], [], []
    order = np.random.default_rng(0).permutation(points)
    for k in range(FOLDS):
        test_pts = set(order[k::FOLDS].tolist())
        test = np.array([p in test_pts for p in obs["point"]])
        for geometry, bucket in ((False, held_now), (True, held_fit)):
            p, m = _solve(_subset(obs, ~test), geometry)
            g = p[:m.n_global]
            q, mt = _solve(_subset(obs, test), geometry, fixed_globals=g)
            bucket.append(mt.length_residuals(q))
            if geometry:
                spread.append(g[:12])
    spread = np.array(spread)
    moves = spread.max(0) - spread.min(0)
    held = (_rms(np.concatenate(held_now)), _rms(np.concatenate(held_fit)))
    shift, dr, _off, theta_fit, size_fit, cam_offset, d_theta = m_fit.unpack(p_fit)
    theta_now = m_now.unpack(p_now)[3]
    recommend = bool(held[1] < 0.75 * held[0] and moves[:8].max() <= 3.0 and moves[8:12].max() <= 0.15)
    cam_th = obs["camera_theta"]
    seen = np.isfinite(cam_th)
    return dict(
        observations=int(len(obs["camera"])), points=int(len(points)),
        rms_now=round(_rms(m_now.length_residuals(p_now)), 3), rms_fitted=round(_rms(m_fit.length_residuals(p_fit)), 3),
        held_out_now=round(held[0], 3), held_out_fitted=round(held[1], 3),
        motors=[dict(x=round(float(geom.MOTOR_X[m] + shift[m, 0]), 1), y=round(float(geom.MOTOR_Y[m] + shift[m, 1]), 1),
                     dx=round(float(shift[m, 0]), 2), dy=round(float(shift[m, 1]), 2),
                     wander=round(float(max(moves[2 * m], moves[2 * m + 1])), 2)) for m in range(4)],
        spool_radius=[round(float(geom.SPOOL_RADIUS_MM + dr[m]), 3) for m in range(4)],
        spool_radius_wander=[round(float(moves[8 + m]), 3) for m in range(4)],
        angle_fit_minus_camera_deg=(dict(
            median=round(float(np.degrees(cam_offset)), 2),
            spread=round(float(np.degrees(np.std(d_theta[seen]))), 2)) if seen.sum() >= 3 else None),
        angle_now_deg=dict(min=round(float(np.degrees(theta_now.min())), 2), max=round(float(np.degrees(theta_now.max())), 2)),
        tension_size_mm=dict(min=round(float(size_fit.min()), 2), median=round(float(np.median(size_fit)), 2),
                             max=round(float(size_fit.max()), 2)),
        recommend=recommend)


def stretch_per_amp(records: list[dict]) -> list[float | None]:
    """mm of extra stretch per amp of extra pull, per cable, from each point's
    taut -> taut+ pair: the trim shortened the cable by d, the mallet moved by
    a little (its effect on the length taken from today's geometry at the
    camera poses), and the current rose by dI."""
    by = {}
    for r in records:
        if r["kind"] in ("taut", "taut+") and r.get("camera") is not None:
            by.setdefault(r["point"], {})[r["kind"]] = r
    anchors = anchors_now()
    ref = cable_model.wrap_reference(anchors, np.array([geom.HOME_X, geom.HOME_Y]))
    xs, ys = [], []
    for pair in by.values():
        if "taut" not in pair or "taut+" not in pair:
            continue
        a, b = pair["taut"], pair["taut+"]
        th = [geom.MALLET_THETA_RAD if r.get("camera_theta") is None else r["camera_theta"] for r in (a, b)]
        L = cable_model.cable_lengths(anchors, np.array([a["camera"], b["camera"]]), np.array(th), ref=ref)
        shortened = -(np.array(b["counts"]) - np.array(a["counts"])) * STEP_MM
        stretch = shortened + (L[1] - L[0])
        xs.append(np.array(b["pull"]) - np.array(a["pull"]))
        ys.append(stretch)
    if len(xs) < 4:
        return [None] * 4
    X, Y = np.array(xs), np.array(ys)
    out = []
    for m in range(4):
        ok = X[:, m] > 0.15
        out.append(round(float(np.sum(X[ok, m] * Y[ok, m]) / np.sum(X[ok, m] ** 2)), 2) if ok.sum() >= 3 else None)
    return out


def arrivals(records: list[dict]) -> dict:
    """Which cable was slack on arrival: over the grid, and slow vs play speed
    in front of the goal (with the mallet's turn between the two)."""
    grid = [r for r in records if r["kind"] == "arrived" and r["point"] >= 0]
    slack = [int(sum(1 for r in grid if r["pull"][m] < SLACK_AMPS)) for m in range(4)]
    probes = []
    for k in sorted({-r["point"] - 1 for r in records if r["point"] < 0}):
        pair = {r["kind"]: r for r in records if r["point"] == -1 - k}
        s, f = pair.get("arrived slow"), pair.get("arrived fast")
        if not s or not f:
            continue
        turn = (None if s.get("camera_theta") is None or f.get("camera_theta") is None
                else round(math.degrees(f["camera_theta"] - s["camera_theta"]), 2))
        probes.append(dict(target=s["target"], slow=s["pull"], fast=f["pull"], fast_minus_slow_turn_deg=turn))
    taut = np.array([np.subtract(r["trim"], r.get("base", [0] * 4)) for r in records
                     if r["kind"] == "taut" and r["point"] >= 0], float).reshape(-1, 4)
    wound = (None if not len(taut) else
             dict(median=[round(float(v), 1) for v in -np.median(taut, 0) * STEP_MM],
                  most=[round(float(v), 1) for v in -taut.min(0) * STEP_MM]))
    return dict(grid_points=len(grid), slack_on_arrival=slack, wound_in_mm=wound, goal=probes)


def drift(records: list[dict], n_points: int) -> dict | None:
    """The first point measured again at the end: how much each cable's taut
    trim changed (a cable slipping on its spool changes it)."""
    first = [r for r in records if r["point"] == 0 and r["kind"] == "taut"]
    again = [r for r in records if r["point"] == n_points and r["kind"] == "taut"]
    if not first or not again:
        return None
    a, b = first[0], again[0]
    return dict(trim_change_mm=[round((tb - ta) * STEP_MM, 2) for ta, tb in zip(a["trim"], b["trim"])],
                counts_change=[cb - ca for ca, cb in zip(a["counts"], b["counts"])],
                camera_moved_mm=(None if not a.get("camera") or not b.get("camera") else
                                 round(math.hypot(b["camera"][0] - a["camera"][0], b["camera"][1] - a["camera"][1]), 2)))


def format_report(result: dict) -> str:
    lines = []
    if result.get("abort_reason"):
        lines.append(f"ENDED EARLY: {result['abort_reason']}. The numbers below use the points measured before it.")
    elif result.get("stopped_early"):
        lines.append("STOPPED EARLY: the numbers below use only the points measured before the stop.")
    arr = result.get("arrivals")
    if arr:
        rel = result.get("released_mm") or 0
        how = ((f"every cable let out {rel:.1f} mm, most of the start-up pretension, " if rel else "")
               + "plus whatever the neighbouring point had to let out")
        lines.append(f"Cables not pulling on arrival ({how}) at {arr['grid_points']} grid points, motors 0-3: "
                     + " ".join(map(str, arr["slack_on_arrival"])))
        w = arr.get("wound_in_mm")
        if w:
            lines.append("Cable wound in from there to get all four pulling, mm, motors 0-3 (negative = let out): median "
                         + " ".join(f"{v:.1f}" for v in w["median"]) + " | most " + " ".join(f"{v:.1f}" for v in w["most"]))
        for p in arr["goal"]:
            lines.append(f"  in front of the goal at ({p['target'][0]:.0f}, {p['target'][1]:.0f}): pull in A, motors 0-3, "
                         f"slow {' '.join(f'{v:.2f}' for v in p['slow'])} | play speed {' '.join(f'{v:.2f}' for v in p['fast'])}"
                         + ("" if p["fast_minus_slow_turn_deg"] is None else
                            f" | mallet turned {p['fast_minus_slow_turn_deg']:+.2f} deg at play speed"))
    taut = result.get("taut_points")
    if taut is not None:
        lines.append(f"Every cable pulling after tensioning at {taut[0]} of {taut[1]} grid points.")
    if result.get("error"):
        lines.append(result["error"])
    f = result.get("fit")
    if f:
        lines.append("")
        lines.append(("RECOMMENDED: the fitted geometry explains points it never saw clearly better, and is stable."
                      if f["recommend"] else
                      "NOT RECOMMENDED: the fitted geometry is not clearly better on unseen points, or not stable. "
                      "Keep today's values."))
        lines.append(f"{f['points']} points, {f['observations']} tensioned poses. Cable-length disagreement on points "
                     f"left out of the fit: {f['held_out_now']:.2f} mm with today's geometry, {f['held_out_fitted']:.2f} mm "
                     f"fitted (all points: {f['rms_now']:.2f} -> {f['rms_fitted']:.2f} mm).")
        lines.append("motor    today (x, y)        fitted (x, y)       shift (dx, dy)    wander between folds")
        for m, mot in enumerate(f["motors"]):
            lines.append(f"  {m}    ({geom.MOTOR_X[m]:7.1f}, {geom.MOTOR_Y[m]:7.1f})  ({mot['x']:7.1f}, {mot['y']:7.1f})  "
                         f"({mot['dx']:+6.2f}, {mot['dy']:+6.2f})    {mot['wander']:.2f} mm")
        lines.append(f"spool radius, motors 0-3 (today {geom.SPOOL_RADIUS_MM:.2f} for all): "
                     + " ".join(f"{r:.3f}" for r in f["spool_radius"])
                     + "  (wander " + " ".join(f"{w:.3f}" for w in f["spool_radius_wander"]) + ")")
        a = f.get("angle_fit_minus_camera_deg")
        if a:
            lines.append(f"mallet angle from the cables minus the camera's: {a['median']:+.2f} deg overall, "
                         f"{a['spread']:.2f} deg scatter between poses "
                         f"(the controller assumes {math.degrees(geom.MALLET_THETA_RAD):.1f} everywhere)")
    st = result.get("stretch_mm_per_amp")
    if st and any(v is not None for v in st):
        lines.append("cable stretch per amp of extra pull, motors 0-3 (springs at 2.10 N/mm): "
                     + " ".join("--" if v is None else f"{v:.2f}" for v in st) + " mm/A")
    d = result.get("drift")
    if d:
        lines.append("first point again at the end: taut trim changed by "
                     + " ".join(f"{v:+.2f}" for v in d["trim_change_mm"]) + " mm (motors 0-3)"
                     + ("" if d["camera_moved_mm"] is None else f", mallet {d['camera_moved_mm']:.2f} mm from before")
                     + ". More than about 1.5 mm on one cable means it slipped on its spool.")
    lines.append("Nothing has been changed on the robot.")
    return "\n".join(lines)


def finish(test, **_) -> dict:
    """Reduce a finished run to the report; rewrite its log with the analysis."""
    data = dict(test.result or {})
    records = data.get("records", [])
    result = {k: data[k] for k in ("log_json", "stopped_early", "released_mm") if k in data}
    result["sequence"] = "sweep"
    result["arrivals"] = arrivals(records)
    grid_taut = {r["point"] for r in records if r["kind"] == "taut" and 0 <= r["point"] < len(data.get("points", []))}
    result["taut_points"] = [len(grid_taut), len(data.get("points", []))]
    result["stretch_mm_per_amp"] = stretch_per_amp(records)
    result["drift"] = drift(records, len(data.get("points", [])))
    try:
        result["fit"] = fit(records)
    except ValueError as e:
        result["error"] = f"Calibration sweep could not be fitted: {e}."
    result["abort_reason"] = data.get("abort_reason")
    result["text"] = format_report({**result, "stopped_early": data.get("stopped_early")})
    if result.get("log_json"):
        result["text"] += f"\n\nlog: {result['log_json']}"
        try:
            with open(result["log_json"], "w") as f:
                json.dump({**data, "analysis": result}, f, indent=1)
        except OSError:
            pass
    return result
