#!/usr/bin/env python3
"""Drive the physical table from a policy.

    # DEFAULT. Tracks, plans, prints what it would command. Moves nothing.
    python ai/bin/run_policy.py

    # Same, naming a bot from ai/airhockey/heuristics.py
    python ai/bin/run_policy.py --policy heuristic:goalie

    # Neither camera nor robot. Synthetic puck through the whole chain.
    python ai/bin/run_policy.py --selftest

    # A trained checkpoint. `latest` is the newest checkpoint of any run;
    # --plan N adds N MPPI iterations (GPU) on top of the policy prior.
    python ai/bin/run_policy.py --policy tdmpc2:latest --opponent
    python ai/bin/run_policy.py --policy tdmpc2:curriculum_selfplay_home --plan 1

    # Everything at once -- master, camera, policy -- see ai/bin/play.sh.

    # MOVES THE ROBOT. Needs sw/build/cdpr_master running, and ONLY that.
    # THE FIRST LIVE RUN OF ANY NEW POLICY GOES THROUGH --gentle. The opening
    # command is the dangerous one: the paddle is wherever ENABLE left it and
    # the policy may ask for the far corner, so that first move is a
    # full-workspace traverse at whatever the caps allow. --gentle holds it
    # to 500 mm/s and 2000 mm/s^2, slow enough that a flipped sign or a bad
    # calibration is something you watch happen rather than something you
    # hear.
    python ai/bin/run_policy.py --live --gentle --policy heuristic:goalie
    python ai/bin/run_policy.py --live --policy heuristic:goalie   # then full

Successor to ai/bin/goalie_demo.py, which hardcodes one policy. The split
here is that the POLICY is a plug: a heuristic bot today, a trained agent
later, with the tracking, the safety clamp and the command protocol shared
so the two are never deployed differently.

Everything above the camera is deliberately camera-free -- report building,
the policy call, the clamp, the cap committer -- so `pytest ai` can exercise
the whole chain without cv2, without vision/calib, and without hardware.
`--selftest` is that path, and ai/tests/test_run_policy.py runs it.

WHY --live RATHER THAN --dry-run
    goalie_demo.py defaults to moving and takes --dry-run to stop. That is
    the wrong way round for a file that will be run by whoever is holding a
    new policy: the failure mode of forgetting a flag should be a robot that
    sits still, not one that lunges. Anything that commands the hardware
    here is behind an explicit --live.

UNITS
    TABLE MILLIMETRES, grid frame, throughout -- the same frame as
    shared/cdpr_geometry.py, vision/bin/puck_stream.py and the Teensy. No
    sim units appear anywhere in this file. The sim<->table conversion is a
    problem for the `sac:` policy loader when it lands, and it belongs
    there, next to the observation it has to build.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ai"))
sys.path.insert(0, str(ROOT / "shared"))

import cdpr_geometry as geom  # noqa: E402
from airhockey.dynamics import ACTION_HZ, AGENT_DR_ACCEL_M_S2  # noqa: E402

# ── Policy interface ────────────────────────────────────────────────────
#
# A bot takes ONE dict and returns four numbers. Both are in table mm.
# This is the dict form of airhockey.heuristics.TrackerReport, which is what
# TrackerReport.coerce accepts:
#
#   {"puck":     [(x_mm, y_mm, t_s), ...]   NEWEST FIRST, may be empty
#    "mallet":   (x_mm, y_mm)               the robot's own. NEVER None.
#    "opponent": (x_mm, y_mm) | None        the human's, None if unseen
#    "t_s":      float}                     the tracker clock, for when the
#                                           puck history is empty
#       ->  (target_x_mm, target_y_mm, speed_mm_s, accel_mm_s2)
#          or a heuristics.Command, which carries the same four.
#
# The key names live here as constants rather than as literals scattered
# through the file, so a rename on the heuristics side is one edit.
OBS_PUCK = "puck"
OBS_MALLET = "mallet"
OBS_OPPONENT = "opponent"
OBS_TIME = "t_s"

# How much puck history the report carries, and it is handed over WHOLE --
# every fix in the window, at the camera's 200 Hz. 200 ms is up to 40
# samples, enough to fit a velocity and see a bounce with room for a
# dropout.
#
# Subsampling it to the simulator's lag set (0/10/20/50/100 ms) was tried
# and removed. Denser is strictly better here: measured over 400 trials at
# the 0.35 mm centroid noise, the raw ring fits a straight line to 5.3 mm/s
# against 9.4 for the decimated one, and -- the case that decided it --
# recovers a REAL bounce 40 ms old to within 7 mm/s where decimating misses
# by 857, because the reversal falls between two lags and the fit averages
# across it. That is precisely the "velocity the puck never had" that
# heuristics.estimate_velocity's bounce cut exists to prevent.
#
# For the record, the decimation was proposed on measurements (spurious cut
# 33% of ticks, vx error sd 55 mm/s at 5 ms spacing) that were CORRECT for
# the estimator of the time; heuristics.py then replaced its velocity-based
# reversal threshold with a millimetre displacement one (BOUNCE_EPS_MM),
# which made the test spacing-free and the workaround unnecessary.
HISTORY_S = 0.200

# Beyond this with no fix, the puck is not "somewhere near where it was", it
# is unknown. Matches PuckTracker._coast, which gives up at the same point.
STALE_S = 0.150
# Firmware publishes at 50 Hz. Several missing updates must not masquerade
# as a fresh paddle pose simply because the cached POS request answered.
CONTROLLER_STALE_S = 0.050

# Beyond THIS, the puck is not blinking, it is gone -- off the table, under
# an arm, or the tracker has died -- and the policy is paused. See
# PuckWatchdog. Sized to the SIM (2026-09-07): its tracker coasts 150 ms
# and then reports the puck frozen at zero velocity, and the longest the
# sim ever leaves a puck unseen is a slow crossing of the ring's blind spot,
# about half a second. Past that the observation is one the policy never
# trained on -- a puck at rest that is not there -- and at the old 2.0 s it
# drove at the phantom, 113-400 mm of target change per tick at 32 m/s^2,
# and tripped a drive's RMS overload.
DEFAULT_PUCK_TIMEOUT_S = 0.5
PUCK_HOME_TIMEOUT_S = 1.0
SIM_MAX_UNSEEN_S = 0.5

# The first-live-run preset. Slow enough that a wrong sign or a bad
# calibration is something you watch happen rather than something you hear.
GENTLE_SPEED = 500.0
GENTLE_ACCEL = 2000.0

# Camera-vs-controller mallet gap worth complaining about. Generous: the
# camera is good to ~1 mm and the controller integrates step counts through
# the cable model, so anything this far apart is the MODEL, not noise.
MALLET_DISAGREE_WARN_MM = 25.0
# The camera may stand in for the controller's own-mallet position ONLY
# when the loop is current: a camera fix from a frame the loop reached
# 0.1-0.3 s late is where the paddle WAS, and a 60 m/s^2 body steered from
# there overshoots and oscillates (2026-09-05, 12/60 session: the "gap" that
# read as the drives falling behind was 18 mm whenever the lag was under
# 50 ms and 200-340 mm whenever it was not). The controller's position is
# read live and does not go stale with the loop.
CAM_OWN_MAX_LAG_S = 0.030
SHED_WARN_EVERY_S = 1.0
# A camera "own mallet" this far from the controller is not the robot's
# mallet: with the loop current the tracking test puts the two within a
# few centimetres, and the drives cannot be a metre behind. It is the
# tracker having clustered the wrong blobs -- the human's mallet or the
# puck's markers -- which happened on 17 ticks of the 2026-09-06 11:53
# session (1148 mm) and handed the policy a self-position at the far end
# of the table. The controller wins; the fix is counted and reported.
MALLET_IMPLAUSIBLE_MM = 300.0


@dataclass(frozen=True)
class Action:
    """What a policy asked for, before any clamping."""

    x_mm: float
    y_mm: float
    speed_mm_s: float
    accel_mm_s2: float


@dataclass(frozen=True)
class Caps:
    """The envelope a policy is allowed to ask for.

    These are the legacy/builtin ceilings. For trained policies,
    resolve_limits reads the selected checkpoint's training metadata;
    explicit CLI caps and the gentle preset take precedence.
    """

    speed_min: float = 100.0
    speed_max: float = 12000.0      # = the sim body (AGENT_DR_SPEED_M_S), 2026-09-05
    accel_min: float = 400.0
    accel_max: float = 1000.0 * AGENT_DR_ACCEL_M_S2[1]   # = the sim body, by construction

    def clamp_speed(self, v: float) -> float:
        return min(max(v, self.speed_min), self.speed_max)

    def clamp_accel(self, a: float) -> float:
        return min(max(a, self.accel_min), self.accel_max)


# ── Tracker report ──────────────────────────────────────────────────────


class ReportBuilder:
    """Accumulates tracker samples into the dict a policy is handed.

    ONLY REAL FIXES GO IN THE HISTORY. PuckTracker.update keeps returning a
    position across a dropout by extrapolating on the last velocity, and
    those coasted points are a straight line by construction. Feeding them
    to a bot that fits a velocity would have the bot re-derive the velocity
    the tracker assumed -- an estimate that looks like a measurement,
    strongest exactly where the tracker is blindest. The IR ring's own
    reflection blanks ~92 x 103 mm at table centre, so this is not a corner
    case; it is the middle of the table.

    A coasted frame therefore leaves the history alone and only ages
    `puck_age`. A bot sees a gap, which is the truth.
    """

    def __init__(self, history_s: float = HISTORY_S):
        self.history_s = history_s
        self.puck: deque[tuple[float, float, float]] = deque()
        self.last_puck: tuple[float, float] | None = None
        self.mallet: tuple[float, float] | None = None
        self.controller_mallet: tuple[float, float] | None = None
        self.controller_velocity: tuple[float, float] | None = None
        self.opponent: tuple[float, float] | None = None
        # Last time each was actually SEEN, not last time it was asked for.
        self.t_puck = float("-inf")
        self.t_mallet = float("-inf")
        self.t_controller = float("-inf")
        self.t_opponent = float("-inf")
        # Counters for the status line; the interesting number on the rig is
        # what fraction of frames produced a real fix.
        self.n_frames = 0
        self.n_implausible = 0       # camera own-mallet fixes rejected as not the robot's
        self.n_puck = 0
        self.n_mallet = 0
        self.n_opponent = 0

    def _expire(self, t: float) -> None:
        """Drop samples older than the window, as of time `t`.

        Called on READ as well as on write. Expiring only when a new sample
        arrives would mean a puck that stops being seen leaves its last
        samples in the deque for ever: the history would keep reporting a
        full 40 samples, all of them old, and `TrackerReport`'s contract that
        an empty history means "not visible" would silently stop holding.
        The bot would fit a velocity across a second-old track and act on it
        as if it were current -- which presents as a bad policy, not as a
        stale report.
        """
        cutoff = t - self.history_s
        while self.puck and self.puck[-1][2] < cutoff:
            self.puck.pop()

    def add_puck(self, t: float, x: float, y: float) -> None:
        self.puck.appendleft((float(x), float(y), float(t)))
        self.last_puck = (float(x), float(y))
        self.t_puck = t
        self.n_puck += 1
        self._expire(t)

    def add_mallet(self, t: float, x: float, y: float) -> None:
        """The CAMERA's view of the robot mallet."""
        self.mallet = (float(x), float(y))
        self.t_mallet = t
        self.n_mallet += 1

    def set_controller_mallet(self, t: float, x: float, y: float,
                              age_s: float = 0.0, velocity=None) -> None:
        """The CONTROLLER's view of the robot mallet -- POS, not the camera.

        Preferred over the camera when it is available, which is the
        opposite of what it looks like it should be. Three reasons, and the
        third is the one that decides it:

          * it is what the SIMULATOR encodes. The env hands a policy its own
            paddle fresh and unlagged, and the puck and opponent through the
            camera. A bot tuned against that and then given a lagged, noisy
            own-position on the table is being asked a different question.
          * a timestamped motion state. This is the Teensy's integrated
            position/velocity cached in the master, typically 6–12 ms old.
            The neural adapter projects it forward through command history.
          * it never drops out. The camera loses the mallet to a hand, to
            glare, or to the puck sitting on top of it.

        NOT the last commanded target, which is a setpoint rather than a
        position -- mid-traverse the paddle can be a long way behind it, and
        feeding that in would tell the bot it had already arrived.
        """
        self.controller_mallet = (float(x), float(y))
        self.controller_velocity = velocity
        self.t_controller = t - max(0.0, age_s)

    def mallet_disagreement(self, t: float,
                            stale_s: float = STALE_S) -> float | None:
        """How far apart the camera and the controller are, in mm.

        The controller position comes from step counts and cable kinematics;
        the camera position is measured. This raw gap does not align sample
        times, so motion latency can resemble following error. Use timestamped
        replay for that distinction. None when either source is stale.
        """
        if (self.mallet is None or self.controller_mallet is None
                or t - self.t_mallet > stale_s
                or t - self.t_controller > min(stale_s, CONTROLLER_STALE_S)):
            return None
        return math.hypot(self.mallet[0] - self.controller_mallet[0],
                          self.mallet[1] - self.controller_mallet[1])

    def add_opponent(self, t: float, x: float, y: float) -> None:
        self.opponent = (float(x), float(y))
        self.t_opponent = t
        self.n_opponent += 1

    def frame(self) -> None:
        self.n_frames += 1

    def observation(self, t: float, stale_s: float = STALE_S, lag_s: float = 0.0,
                    mallet_fallback: tuple[float, float] | None = None) -> dict:
        """The dict handed to the policy.

        THE TWO MALLETS ARE TREATED DIFFERENTLY, and the asymmetry is not an
        oversight. The robot's own mallet goes only where THIS PROCESS sent
        it, so when the camera loses sight of it there is a better answer
        than "unknown": the last commanded target, passed in as
        `mallet_fallback`. It is also the field heuristics.TrackerReport
        requires to be a tuple. The OPPONENT gets no fallback and goes None
        once stale, because nothing here influences where a human's mallet
        goes -- last-known would be a guess dressed as a measurement, and
        there is nothing in the dict to say how old it is.

        The puck history needs no staleness rule of its own: old samples
        fall out of the window, and an empty history means "not visible".
        `t_s` is carried so that a bot's timers keep running while it is.
        """
        self._expire(t)
        own = self._own_mallet(t, stale_s, mallet_fallback, lag_s)
        controller_fresh = t - self.t_controller <= min(stale_s, CONTROLLER_STALE_S)
        return {
            "controller_sample": (dict(position=self.controller_mallet,
                                       velocity=self.controller_velocity,
                                       age_s=max(0.0, t-self.t_controller))
                                  if controller_fresh and self.controller_velocity is not None else None),
            "controller_velocity": (self.controller_velocity if controller_fresh
                                    and own == self.controller_mallet else None),
            "own_fresh": controller_fresh or t - self.t_mallet <= stale_s,
            OBS_PUCK: list(self.puck),
            OBS_MALLET: own,
            OBS_OPPONENT: (self.opponent
                           if t - self.t_opponent <= stale_s else None),
            OBS_TIME: t,
        }

    def _own_mallet(self, t: float, stale_s: float,
                    fallback: tuple[float, float] | None, lag_s: float = 0.0):
        """Controller, then camera, then the last command, then HOME --
        EXCEPT that the camera wins when both are fresh and they disagree.

        The controller reports its integrated trajectory, not an optical
        measurement. Its real sample age must pass the freshness check first:
        a fast response to POS can contain hundreds-of-milliseconds-old data.
        The September 20 recording showed that this stale-cache failure alone
        can create apparent 500 mm "following errors". Only after both inputs
        are fresh does a plausible camera discrepancy override the model.

        The camera wins only while the LOOP is current (lag_s under
        CAM_OWN_MAX_LAG_S): a camera fix the loop reached late says where
        the paddle was, and the controller, read live, says where it is.

        Never None: heuristics.TrackerReport looks this up with
        obj["mallet"] and would raise on one.
        """
        ctl_fresh = (self.controller_mallet is not None
                     and t - self.t_controller <= min(stale_s, CONTROLLER_STALE_S))
        cam_fresh = self.mallet is not None and t - self.t_mallet <= stale_s
        if ctl_fresh and cam_fresh and lag_s > CAM_OWN_MAX_LAG_S:
            return self.controller_mallet
        if ctl_fresh and cam_fresh:
            gap = math.hypot(self.mallet[0] - self.controller_mallet[0],
                             self.mallet[1] - self.controller_mallet[1])
            if gap > MALLET_IMPLAUSIBLE_MM:
                self.n_implausible += 1
                return self.controller_mallet
            return self.mallet if gap > MALLET_DISAGREE_WARN_MM else self.controller_mallet
        if ctl_fresh:
            return self.controller_mallet
        if cam_fresh:
            return self.mallet
        return fallback or (geom.HOME_X, geom.HOME_Y)

    def staleness(self, t: float) -> dict:
        """Ages in seconds; inf for anything never seen."""
        return {
            "puck": t - self.t_puck,
            "mallet": t - self.t_mallet,
            "opponent": t - self.t_opponent,
        }


class PuckWatchdog:
    """Pause on a seen/likely goal or a prolonged tracking loss.

    Feed only real accepted camera fixes to observe(), including frames
    between command ticks. A goal latches even if the puck remains visible
    in the slot. A missing puck heading through a nearby goal gets a shorter
    timeout; a center blind-spot crossing retains the usual timeout.

    Recovery requires 100 ms of fresh in-table fixes, not a single reflection.
    The caller brakes at a fixed current position and resets policy state on
    recovery. This class never connects to hardware.
    """

    GOAL_LOSS_S = 0.060
    REACQUIRE_S = 0.100
    REACQUIRE_TRACKING_LOSS_S = 0.010
    FAST_REACQUIRE_X = (200.0, 1800.0)
    FAST_REACQUIRE_VX_MM_S = 2000.0
    FIX_GAP_S = 0.040

    def __init__(self, timeout_s: float = 2.0):
        self.timeout_s = timeout_s
        self.blind = False
        self.n_trips = 0
        self.reason = None
        self._track = deque()
        self._goal_seen = False
        self._heading_to_goal = False
        self._ever_seen = False
        self._seen_before_trip = False
        self._fast_incoming_reacquire = False
        self.reacquired_since = None
        self._last_in_table = -math.inf

    def observe(self, t: float, x: float, y: float) -> None:
        if not all(math.isfinite(v) for v in (t, x, y)):
            return
        if self._track and t <= self._track[-1][0]:
            return
        self._ever_seen = True
        centre_y = (geom.RAIL_MIN_Y + geom.RAIL_MAX_Y) / 2
        in_mouth = abs(y - centre_y) < geom.GOAL_WIDTH_MM / 2 + 30.0
        at_goal = in_mouth and (x < geom.RAIL_MIN_X + 5.0
                               or x > geom.RAIL_MAX_X - 5.0)
        self._goal_seen |= at_goal
        self._track.append((t, x, y))
        while len(self._track) > 1 and self._track[0][0] < t - 0.035:
            self._track.popleft()
        self._heading_to_goal = False
        t0, x0, y0 = self._track[0]
        dt = t - t0
        if dt >= 0.015:
            vx, vy = (x - x0) / dt, (y - y0) / dt
            end = geom.RAIL_MAX_X if vx > 0 else geom.RAIL_MIN_X
            if abs(vx) >= 150.0 and abs(end - x) <= 200.0:
                eta = (end - x) / vx
                cross_y = y + eta * vy
                self._heading_to_goal = (0 <= eta <= 0.120 and
                    abs(cross_y - centre_y) < geom.GOAL_WIDTH_MM / 2 - geom.PUCK_RADIUS_MM)

        # The puck must leave the slot and return fully onto the table.
        r = geom.PUCK_RADIUS_MM
        in_table = (geom.RAIL_MIN_X + r <= x <= geom.RAIL_MAX_X - r and
                    geom.RAIL_MIN_Y + r - 5 <= y <= geom.RAIL_MAX_Y - r + 5)
        if not in_table:
            self.reacquired_since = None
            self._last_in_table = -math.inf
            self._fast_incoming_reacquire = False
        else:
            if t - self._last_in_table > self.FIX_GAP_S:
                self.reacquired_since = t
            self._last_in_table = t
            self._fast_incoming_reacquire = False
            if (self.FAST_REACQUIRE_X[0] <= x <= self.FAST_REACQUIRE_X[1]
                    and self.reacquired_since is not None
                    and len(self._track) >= 2):
                for t_ref, x_ref, _y_ref in self._track:
                    if t_ref >= self.reacquired_since:
                        dt_reacq = t - t_ref
                        if dt_reacq >= 0.004 and (x - x_ref) / dt_reacq > self.FAST_REACQUIRE_VX_MM_S:
                            self._fast_incoming_reacquire = True
                        break

    def update(self, puck_age_s: float) -> str | None:
        """Advance the state. Returns a message ONLY on a transition.

        Once per transition, not once per tick: at 100 Hz a per-tick warning
        is 6000 lines a minute, which buries the one line that says when it
        started.
        """
        goal = self._goal_seen or (self._heading_to_goal and puck_age_s > self.GOAL_LOSS_S)
        if not self.blind and (goal or puck_age_s > self.timeout_s):
            self.blind = True
            self.n_trips += 1
            self.reason = "goal" if goal else "tracking_loss"
            self._seen_before_trip = self._ever_seen and not math.isinf(puck_age_s)
            self._fast_incoming_reacquire = False
            self.reacquired_since = None
            self._last_in_table = -math.inf
            age = ("never seen" if math.isinf(puck_age_s)
                   else f"unseen for {puck_age_s:.1f}s")
            detail = "at/heading into goal" if goal else age
            return (f"puck {detail} — HOLDING position, policy paused "
                    f"(resumes after a stable in-table track)")
        if (self.blind and puck_age_s <= self.FIX_GAP_S and
                self.reacquired_since is not None):
            if self.reason == "tracking_loss" and self._seen_before_trip:
                req_s = 0.0 if self._fast_incoming_reacquire else self.REACQUIRE_TRACKING_LOSS_S
            else:
                req_s = self.REACQUIRE_S
            if self._last_in_table - self.reacquired_since >= req_s - 1e-9:
                self.blind = False
                self._goal_seen = False
                self.reason = None
                self._fast_incoming_reacquire = False
                return "puck reacquired — resuming"
        return None


def puck_hold_target(report: ReportBuilder, t: float) -> tuple[float, float]:
    """Capture once on entering a hold, never chase noisy position updates."""
    if report.controller_mallet is not None and t - report.t_controller <= CONTROLLER_STALE_S:
        return geom.clamp_to_workspace(*report.controller_mallet)
    if report.mallet is not None and t - report.t_mallet <= STALE_S:
        return geom.clamp_to_workspace(*report.mallet)
    raise RuntimeError("cannot brake on puck loss: no fresh paddle position")


CENTER_BLIND_IDLE_X = (820.0, 1180.0)
CENTER_BLIND_IDLE_Y = (320.0, 640.0)
CENTER_BLIND_GUARD_TARGET = (1840.0, geom.HOME_Y)
CENTER_BLIND_GUARD_SPEED = 2000.0
CENTER_BLIND_GUARD_ACCEL = 8000.0
IDLE_RETURN_SPEED = 500.0
IDLE_RETURN_ACCEL = 2000.0


class PuckIdleReturn:
    """Brake first; after the puck-loss timeout, return gently using fresh POS.

    When the puck disappeared inside the center blind box (non-goal tracking
    loss), guard the goal crease at ready caps instead of creeping forward to
    HOME where an emerging shot would catch the mallet out of position.
    """

    def __init__(self):
        self.started = None
        self.target = None
        self.returning = False
        self.center_blind = False

    def return_caps(self, caps: Caps) -> tuple[float, float]:
        if self.center_blind:
            return (min(CENTER_BLIND_GUARD_SPEED, caps.speed_max),
                    min(CENTER_BLIND_GUARD_ACCEL, caps.accel_max))
        return (min(IDLE_RETURN_SPEED, caps.speed_max),
                min(IDLE_RETURN_ACCEL, caps.accel_max))

    def update(self, report: ReportBuilder, t: float, *, reason: str | None = None):
        if self.started is None:
            self.started = t
            self.target = puck_hold_target(report, t)
            lp = getattr(report, "last_puck", None)
            self.center_blind = (
                reason != "goal"
                and lp is not None
                and CENTER_BLIND_IDLE_X[0] <= lp[0] <= CENTER_BLIND_IDLE_X[1]
                and CENTER_BLIND_IDLE_Y[0] <= lp[1] <= CENTER_BLIND_IDLE_Y[1]
            )
        unseen = t - (report.t_puck if math.isfinite(report.t_puck) else self.started)
        fresh = (report.controller_mallet is not None and
                 0 <= t - report.t_controller <= CONTROLLER_STALE_S)
        velocity = report.controller_velocity
        stopped = (fresh and velocity is not None and
                   all(math.isfinite(v) for v in velocity) and
                   math.hypot(*velocity) <= 20.0)
        if unseen >= PUCK_HOME_TIMEOUT_S and t - self.started >= 0.5 and stopped:
            self.returning = True
        if self.returning:
            if not fresh:
                raise RuntimeError("cannot return to center: controller position is stale")
            if self.center_blind:
                return geom.clamp_to_workspace(*CENTER_BLIND_GUARD_TARGET)
            return geom.HOME_X, geom.HOME_Y
        return self.target


class LagMonitor:
    """How far the loop has fallen behind the camera.

    BlobStream reads blob lines from a PIPE, so a loop that cannot keep up
    does not drop frames -- they queue. The timestamps keep arriving in
    order, just late, and NOTHING IN THE DATA SAYS SO: every puck position
    is real, the history looks healthy, and the command tick is driven off
    the camera clock so it still fires at what looks like 100 Hz. What
    actually happens on the table is a policy acting on a puck that has
    already moved on, which presents as a bad policy rather than as a slow
    loop, and sends you to retrain something that was fine.

    Cheap to measure and impossible to infer: camera time against wall
    time. The two clocks have no common epoch, so the lag is the offset
    between them above a REFERENCE offset, the one at which the loop is
    keeping up.

    The reference is not the offset on the first frame (it was until
    2026-11-19). The camera's clock runs 7-9 ppm off the PC's: in every
    session longer than a few minutes the reading rose 0.4-0.55 ms a minute
    with the loop keeping up, 15 ms after 27 minutes and 24 ms after 56,
    on its way to the 25 ms warning and the 30 ms line past which the
    camera's own-mallet fix is no longer trusted. And a first frame that
    was itself delivered late put the whole session 5-6 ms negative. So
    the reference FOLLOWS the offset: down at once (a frame cannot arrive
    before it is taken, so the smallest offset is the loop keeping up) and
    up by at most DRIFT_MAX of the camera time elapsed.
    """

    WARN_S = 0.025      # 2.5 command ticks; below this it is jitter
    # SUSTAINED, not instantaneous: the first LIMITS push is two Teensy
    # round trips and measured 32 ms on the rig, after which the loop had
    # caught up within four ticks. One such stall used to trip a warning
    # that said "and growing" about a lag that was already gone. A real
    # backlog stays over the line frame after frame.
    SUSTAIN_FRAMES = 40     # 200 ms of camera frames over the line
    # Fastest clock drift the reference follows upward, seconds per second.
    # Ten times what the rig shows; a real 30 ms backlog would take five
    # minutes to fade from the reading, and it warns after 200 ms.
    DRIFT_MAX = 100e-6

    def __init__(self):
        self._base: float | None = None     # the offset that counts as "keeping up"
        self._t_cam = 0.0
        self.lag = 0.0
        self.peak = 0.0
        self.warned = False
        self._over = 0

    def update(self, t_cam: float, t_wall: float) -> float:
        offset = t_wall - t_cam
        if self._base is None:
            self._base = offset
        else:
            self._base = min(offset, self._base + self.DRIFT_MAX * max(t_cam - self._t_cam, 0.0))
        self._t_cam = t_cam
        self.lag = offset - self._base
        self.peak = max(self.peak, self.lag)
        self._over = self._over + 1 if self.lag >= self.WARN_S else 0
        return self.lag

    def warn_once(self) -> str | None:
        """The message to print the first time the loop STAYS behind."""
        if self.warned or self._over < self.SUSTAIN_FRAMES:
            return None
        self.warned = True
        return (f"WARNING: {1000 * self.lag:.0f} ms behind the camera for "
                f"{self._over} frames and not recovering. The loop is shedding "
                f"decisions to stay on the newest frame; the puck it sees is "
                f"still that old. Lower --cmd-hz, --fps or --plan.")


class FrameShedder:
    """Account for decisions skipped when the loop acts on the newest frame.

    The stream hands over every frame that arrived since the last batch;
    all of them are tracked (cheap) and ONE decision is made, on the
    newest. Frames that would have carried a decision of their own in a
    loop that kept up are the ones being shed, and the operator is told,
    at most once a second, how many and how far behind the loop is.
    """

    def __init__(self, period_s: float, warn_every_s: float = SHED_WARN_EVERY_S):
        self.period = period_s
        self.warn_every = warn_every_s
        self.skipped = 0          # decisions, total
        self.frames = 0           # frames tracked without a decision, total
        self._pending = 0         # decisions skipped since the last tick row
        self._since_warn = 0
        self._last_warn: float | None = None

    def note_batch(self, batch_times, lag_s: float, t_wall: float) -> str | None:
        """Called once per batch with its frame times, oldest first."""
        n = len(batch_times)
        if n <= 1:
            return None
        span = batch_times[-1] - batch_times[0]
        k = int((span + 1e-9) / self.period)   # ticks that passed inside the batch
        self.frames += n - 1
        if k <= 0:
            return None
        self.skipped += k
        self._pending += k
        self._since_warn += k
        if self._last_warn is not None and t_wall - self._last_warn < self.warn_every:
            return None
        self._last_warn = t_wall
        msg = (f"WARNING: {1000 * lag_s:.0f} ms behind the camera: skipped "
               f"{self._since_warn} decision(s) on queued frames, acting on the "
               f"newest ({self.skipped} skipped so far)")
        self._since_warn = 0
        return msg

    def take_pending(self) -> int:
        n, self._pending = self._pending, 0
        return n


def _batches(stream):
    """Frames grouped by arrival: the stream's own batches() when it has
    one (BlobStream), else one frame per batch (tests, replays)."""
    fn = getattr(stream, "batches", None)
    if callable(fn):
        yield from fn()
        return
    for frame in stream:
        yield [frame]


# ── Safety clamp ────────────────────────────────────────────────────────


def clamp_action(action: Action, caps: Caps,
                 prev: tuple[float, float] | None = None):
    """Force an action inside the workspace and the cap envelope.

    Returns (safe_action, flags). `flags` names every component that had to
    be changed, so the caller can say so out loud rather than silently
    correcting a policy that is asking for something impossible.

    NON-FINITE VALUES ARE REJECTED, NOT CLAMPED. min/max propagate NaN
    rather than bounding it, so a NaN target survives a clamp untouched,
    formats as "nan", and reaches the firmware -- where every comparison
    against it is false, so the workspace clamp there passes it through too.
    A NaN is the one input that would defeat both clamps, so it is caught
    here and the previous target is held instead.
    """
    flags: list[str] = []
    x, y = action.x_mm, action.y_mm

    if not (math.isfinite(x) and math.isfinite(y)):
        flags.append("nonfinite-target")
        x, y = prev if prev is not None else (geom.HOME_X, geom.HOME_Y)

    cx, cy = geom.clamp_to_workspace(x, y)
    if (cx, cy) != (x, y):
        flags.append("workspace")

    v, a = action.speed_mm_s, action.accel_mm_s2
    if not math.isfinite(v):
        flags.append("nonfinite-speed")
        v = caps.speed_max
    if not math.isfinite(a):
        flags.append("nonfinite-accel")
        a = caps.accel_max
    cv, ca = caps.clamp_speed(v), caps.clamp_accel(a)
    if cv != v:
        flags.append("speed")
    if ca != a:
        flags.append("accel")

    return Action(cx, cy, cv, ca), flags


# ── Following-error governor ────────────────────────────────────────────


class FollowGovernor:
    """Lower the cap ceilings when the paddle stops following the steps.

    The one measurement the rig has of whether the drives keep up is the
    gap between the camera's paddle and the controller's: near zero while
    they follow, tens to hundreds of millimetres when they do not. On
    2026-09-05 the gap was under 20 mm below 2 m/s, 40-80 mm at 3-5 m/s,
    and motor 2 hit an RMS overload. A fixed cap is a guess about the
    machine; this closes the loop on it. When the gap exceeds `tol_mm`
    while the paddle is moving, both ceilings drop by `cut` (never below
    the floors); after `recover_s` of small gaps they creep back up by
    `grow` toward the ceilings the operator set.
    """

    def __init__(self, caps: "Caps", tol_mm: float = 40.0, cut: float = 0.75,
                 grow: float = 1.1, recover_s: float = 5.0,
                 floor_speed: float = 1000.0, floor_accel: float = 4000.0):
        self.ceiling = caps
        self.speed = caps.speed_max
        self.accel = caps.accel_max
        self.tol_mm = tol_mm
        self.cut, self.grow, self.recover_s = cut, grow, recover_s
        self.floor_speed, self.floor_accel = floor_speed, floor_accel
        self._t_last_bad = float("-inf")
        self._t_last_change = float("-inf")
        self.n_cuts = 0
        self.n_raises = 0

    def update(self, t: float, gap_mm: float | None, moving: bool) -> str | None:
        """Returns a message when a ceiling changes."""
        if gap_mm is not None and gap_mm > self.tol_mm and moving:
            self._t_last_bad = t
            if t - self._t_last_change > 0.25:          # one cut per stall
                ns = max(self.floor_speed, self.speed * self.cut)
                na = max(self.floor_accel, self.accel * self.cut)
                if (ns, na) != (self.speed, self.accel):
                    self.speed, self.accel = ns, na
                    self._t_last_change = t
                    self.n_cuts += 1
                    return (f"paddle {gap_mm:.0f} mm behind the controller -- "
                            f"caps cut to {ns:.0f} mm/s, {na:.0f} mm/s^2")
            return None
        if (t - self._t_last_bad > self.recover_s
                and t - self._t_last_change > self.recover_s
                and (self.speed < self.ceiling.speed_max
                     or self.accel < self.ceiling.accel_max)):
            self.speed = min(self.ceiling.speed_max, self.speed * self.grow)
            self.accel = min(self.ceiling.accel_max, self.accel * self.grow)
            self._t_last_change = t
            self.n_raises += 1
            return f"caps back up to {self.speed:.0f} mm/s, {self.accel:.0f} mm/s^2"
        return None

    def clamp(self, action: "Action") -> "Action":
        return Action(action.x_mm, action.y_mm,
                      min(action.speed_mm_s, self.speed),
                      min(action.accel_mm_s2, self.accel))


# ── Cap commitment ──────────────────────────────────────────────────────
#
# WHY THIS EXISTS -- the cost of changing the caps, from the source:
#
# sw/bin/cdpr_master.cpp handles LIMITS by forwarding TWO commands to the
# Teensy, SPEED then ACCEL, and calling waitTeensyOK on each. waitTeensyOK
# polls with usleep(1000) between reads, so its resolution is 1 ms and a
# reply that is not already buffered costs at least that. Two USB CDC round
# trips plus two 1 ms polls puts a LIMITS at roughly 2-6 ms.
#
# A CMD is cheaper but not free: it is one Teensy round trip, plus a SECOND
# one whenever the speed in the CMD differs from the last -- the master
# keeps a `static double last_speed` and pushes SPEED when it changes.
#
# At the 100 Hz command rate the whole tick budget is 10 ms. A tick that
# sends LIMITS and a speed-changing CMD is four round trips, which can eat
# the budget entirely. So caps are COMMITTED, not streamed: pushed only when
# the policy's request has moved meaningfully, and never faster than
# MIN_INTERVAL_S. Between commits the committed speed rides along in the
# CMD, where the master's own change detection makes it free.


class CapCommitter:
    """Rate-limited LIMITS pushes, so a per-tick cap change cannot stall.

    Threshold AND interval, not either alone: an interval alone would push
    caps that have not changed, and a threshold alone would let a policy
    that dithers across the threshold push on every tick.
    """

    MIN_INTERVAL_S = 0.200      # 5 Hz ceiling on LIMITS
    REL_TOL = 0.10              # 10% of the committed value ...
    ABS_SPEED_TOL = 250.0       # ... or this, whichever is larger
    ABS_ACCEL_TOL = 1000.0

    def __init__(self, client=None, min_interval_s: float = MIN_INTERVAL_S):
        self.client = client
        self.min_interval_s = min_interval_s
        self.speed: float | None = None
        self.accel: float | None = None
        self._t_last = float("-inf")
        self.n_commits = 0
        self.n_suppressed = 0

    def _worth_it(self, speed: float, accel: float) -> bool:
        assert self.speed is not None and self.accel is not None
        return (abs(speed - self.speed)
                > max(self.ABS_SPEED_TOL, self.REL_TOL * self.speed)
                or abs(accel - self.accel)
                > max(self.ABS_ACCEL_TOL, self.REL_TOL * self.accel))

    def maybe_commit(self, t: float, speed: float, accel: float, *, force=False) -> bool:
        """Push LIMITS if it is both due and worth it. Returns whether it did.

        The FIRST call always commits: until then the Teensy is holding
        whatever the last session left it, which is not something to inherit.
        """
        first = self.speed is None
        if not first and not force:
            if t - self._t_last < self.min_interval_s or not self._worth_it(
                    speed, accel):
                self.n_suppressed += 1
                return False
        if self.client is not None:
            self.client.set_limits(speed, accel)
        self.speed, self.accel = speed, accel
        self._t_last = t
        self.n_commits += 1
        return True


# ── Policies ────────────────────────────────────────────────────────────


class HoldCentre:
    """Fallback bot: sit at the middle of the workspace and do nothing else.

    Here so that this runner is testable and demonstrable on its own, before
    ai/airhockey/heuristics.py exists. It is not a strategy and is not meant
    to become one -- a bot that ignores the puck entirely is the honest
    baseline for checking that the plumbing works.
    """

    name = "hold"

    def __init__(self, caps: Caps):
        self.caps = caps

    def __call__(self, obs: dict) -> tuple[float, float, float, float]:
        return (geom.HOME_X, geom.HOME_Y,
                self.caps.speed_max * 0.25, self.caps.accel_max * 0.25)


class TrackY:
    """Fallback bot: hold the goal line and mirror the puck's y.

    Enough motion to prove the command path end to end without any
    prediction: no intercept, no bounce model, just follow. Deleted the day
    heuristics.py has a real defender.
    """

    name = "tracky"

    def __init__(self, caps: Caps):
        self.caps = caps

    def __call__(self, obs: dict) -> tuple[float, float, float, float]:
        hist = obs[OBS_PUCK]
        y = hist[0][1] if hist else geom.HOME_Y
        # Sit on the goal side of the workspace, which is high grid x.
        return (geom.WS_MAX_X, y,
                self.caps.speed_max, self.caps.accel_max)


BUILTIN_BOTS = {"hold": HoldCentre, "tracky": TrackY}


def _bot_config(caps: Caps):
    """A heuristics.BotConfig whose every cap obeys this run's ceiling.

    Lowering the ceiling with --speed/--accel has to reach the BOT, not just
    the clamp below it. A bot that plans a 12000 mm/s strike and then has it
    cut to 8000 arrives late by the ratio and its own timing model is wrong
    about why -- it thinks it committed to a shot it could make. Telling it
    the real envelope instead makes it plan a shot it can.

    Only the cap fields are touched; everything geometric keeps the
    heuristics defaults, which already come from shared/cdpr_geometry.py.
    """
    import dataclasses      # noqa: PLC0415

    from airhockey.heuristics import BotConfig   # noqa: PLC0415

    base = BotConfig()
    return dataclasses.replace(
        base,
        max_speed_mm_s=min(base.max_speed_mm_s, caps.speed_max),
        max_accel_mm_s2=min(base.max_accel_mm_s2, caps.accel_max),
        idle_speed_mm_s=min(base.idle_speed_mm_s, caps.speed_max),
        idle_accel_mm_s2=min(base.idle_accel_mm_s2, caps.accel_max),
        strike_speed_mm_s=min(base.strike_speed_mm_s, caps.speed_max),
        strike_accel_mm_s2=min(base.strike_accel_mm_s2, caps.accel_max),
    )


def _load_tdmpc2(name: str, caps: Caps, plan_iters: int, device: str | None,
                 shot_mode: str = "none", cmd_hz: float = ACTION_HZ,
                 puck_timeout: float = DEFAULT_PUCK_TIMEOUT_S,
                 ckpt: str | Path | None = None):
    """A TD-MPC2 checkpoint through airhockey.deploy.TDMPC2Policy.

    Prints the resolved checkpoint, the mode, the measured cost per decision
    against the tick, and the cap gap between training and this run, so the
    operator reads all of it BEFORE the first live command.
    """
    from airhockey.deploy import TDMPC2Policy   # noqa: PLC0415

    try:
        policy = TDMPC2Policy(name, caps.speed_max, caps.accel_max,
                              plan_iterations=plan_iters, device=device,
                              shot_mode=shot_mode, ckpt=ckpt)
    except FileNotFoundError as e:
        raise SystemExit(f"no checkpoint for tdmpc2:{name} ({e})") from None
    print(policy.describe(caps.speed_max, caps.accel_max))
    if getattr(policy, "compiled", False):
        print("  compiling the planner into CUDA graphs (about 20 s, once)...")
    ms = policy.warm_up()
    budget = 1000.0 / cmd_hz
    if abs(cmd_hz - ACTION_HZ) > 1e-6:
        print(f"  NOTE: commanding at {cmd_hz:.0f} Hz; checkpoints trained since "
              f"2026-09-06 expect {ACTION_HZ:.0f} Hz (dynamics.ACTION_HZ). Older ones "
              f"(smooth6 and before) were trained at 100 Hz and want --cmd-hz 100.")
    verdict = ("fits" if ms < 0.5 * budget else
               "TIGHT" if ms < budget else "DOES NOT FIT -- use --plan 0")
    print(f"  cost: {ms:.2f} ms per decision against a {budget:.0f} ms tick "
          f"({verdict})")
    print(alignment_report(policy, caps, plan_iters, shot_mode, cmd_hz, puck_timeout))
    return policy


def neural_accel_alignment(policy) -> str:
    """The neural player's accel-limit line of the sim/real alignment.

    The session limit clips the commanded cap and the guard's braking; the
    checkpoint's inputs and other outputs keep their trained units. It
    matches training when it equals the limit the checkpoint's body trained
    under (the trainer's --body-accel, else its full cap).
    """
    session, trained, units = policy.accel, policy.trained_body_accel, policy.units_accel
    line = (f"  sim/real alignment: accel limit {session:g} m/s^2 (cap clipped, units {units:g}); "
            f"trained body limit: {trained:g} m/s^2")
    return line + ("" if math.isclose(session, trained) else "  <-- DEVIATION")


def neural_request_alignment(policy) -> str:
    """The neural player's shot-request line of the sim/real alignment.

    Training gave every possession an explicit request unless the run used
    `--free-request-share` (read from its run.json). A fixed request is a
    DEVIATION as it always was; `free` and `auto` are one for a checkpoint
    that never trained without a request -- the all-zero input is then out
    of distribution with the puck on the robot's side.
    """
    mode, share = policy.shot_mode, policy.free_request_share
    trained = (f"explicit {1 - share:.0%} / free {share:.0%} of possessions" if share
               else "explicit, drawn per possession")
    value = dict(mix="mix (uniform explicit per possession)", free="free (no request, the network's choice)").get(
        mode, f"fixed {mode}")
    if mode == "auto":
        s = policy.selector
        value = (f"auto (free; explicit under {s.floor:.0%} / over {s.ceiling:.0%} of last {s.window} shots, "
                 f"from {s.min_shots}; {s.explore:.0%} explicit anyway)")
    same = mode == "mix" or (mode in ("free", "auto") and share > 0)
    return (f"  sim/real alignment: shot request {value}; trained: {trained}"
            + ("" if same else "  <-- DEVIATION"))


def alignment_report(policy, caps: Caps, plan_iters: int, shot_mode: str,
                     cmd_hz: float, puck_timeout: float = DEFAULT_PUCK_TIMEOUT_S) -> str:
    """Sim vs table, line by line, before the first live command.

    Every setting the table can differ from training in, with what training
    used, and DEVIATION on any line that differs. The two inherent
    differences (the opponent, the relaunch) are named every time. The
    user's rule (2026-09-07): the table reproduces training unless an
    experiment says otherwise, and every difference is said out loud.
    """
    from airhockey.policy_loader import PLAN_ITERATIONS, trained_horizon, trained_limits   # noqa: PLC0415
    cfg = policy.agent.cfg
    trained_h = trained_horizon(Path(str(policy.ckpt)).parent)
    sim_v, sim_a = (v * 1000.0 for v in trained_limits(Path(str(policy.ckpt)).parent))
    import json  # noqa: PLC0415
    from airhockey.physics import TableConfig  # noqa: PLC0415

    meta_path = Path(str(policy.ckpt)).parent / "run.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    simulation = meta.get("simulation", {})
    trained_delay = simulation.get("command_delay_s", 0.0)
    trained_tangent = simulation.get("table_config", {}).get("wall_tangential", 0.66)

    def line(label, value, trained, same):
        return f"    {label:14s} {value:34s} trained: {trained:22s}" + ("" if same else "  <-- DEVIATION")
    rows = [
        line("planner", f"{plan_iters} MPPI iterations" if plan_iters else "policy prior only",
             f"{PLAN_ITERATIONS} iterations", plan_iters == PLAN_ITERATIONS),
        line("horizon", f"{cfg.horizon} steps", f"{trained_h} steps", cfg.horizon == trained_h),
        line("shot request", shot_mode, "mix (drawn per possession)", shot_mode == "mix"),
        line("speed cap", f"{caps.speed_max:.0f} mm/s", f"{sim_v:.0f} mm/s", caps.speed_max == sim_v),
        line("accel cap", f"{caps.accel_max:.0f} mm/s^2", f"{sim_a:.0f} mm/s^2", caps.accel_max == sim_a),
        line("accel floor", f"{caps.accel_min:.0f} mm/s^2", f"{Caps.accel_min:.0f} mm/s^2",
             caps.accel_min <= Caps.accel_min),
        line("command rate", f"{cmd_hz:.0f} Hz", f"{ACTION_HZ:.0f} Hz", abs(cmd_hz - ACTION_HZ) < 1e-6),
        line("command delay", "~12 ms inference + I/O (measured)", f"{trained_delay * 1000:g} ms modeled",
             abs(trained_delay - .012) < .003),
        line("side rail", f"{TableConfig.wall_tangential:g} tangential retention (fit)",
             f"{trained_tangent:g} retention", trained_tangent == TableConfig.wall_tangential),
        line("puck timeout", f"hold after {puck_timeout:.2f} s unseen",
             f"<= {SIM_MAX_UNSEEN_S:.1f} s unseen, ever", puck_timeout <= SIM_MAX_UNSEEN_S),
    ]
    inherent = [
        "    inherent      opponent: a person; trained against a copy of itself (60%),",
        "                  a scripted sniper (20%) and a weak goalie (20%)",
        "    inherent      no stuck-puck relaunch on the table; the sim relaunches a",
        "                  dead puck after 1.2 s unattended / 5 s attended (a turnover",
        "                  since 3.3-turnover)",
    ]
    n_dev = sum("DEVIATION" in r for r in rows)
    head = ("  sim/real alignment: reproduces training" if n_dev == 0
            else f"  sim/real alignment: {n_dev} DEVIATION(S) from training")
    return "\n".join([head] + rows + inherent)


def load_policy(spec: str, caps: Caps, plan_iters: int | None = None,
                device: str | None = None, shot_mode: str = "mix",
                cmd_hz: float = ACTION_HZ, puck_timeout: float = DEFAULT_PUCK_TIMEOUT_S,
                ckpt: str | Path | None = None, selector_options: dict | None = None):
    """Turn a --policy string into a callable(obs) -> Command or 4-tuple.

        heuristic:<name>   a bot from ai/airhockey/heuristics.py
        builtin:<name>     one of BUILTIN_BOTS, above
        tdmpc2:<run>       a checkpoint (runs/<run>, or `latest`), via
                           airhockey.deploy
        neural:<run/path>  explicit neural arrival checkpoint, via neural_deploy
        sac:<run>          NOT IMPLEMENTED -- see _load_sac
    """
    kind, _, name = spec.partition(":")
    if kind == "tdmpc2":
        from airhockey.policy_loader import PLAN_ITERATIONS   # noqa: PLC0415
        if plan_iters is None:
            plan_iters = PLAN_ITERATIONS
        return _load_tdmpc2(name, caps, plan_iters, device, shot_mode, cmd_hz, puck_timeout, ckpt)
    if kind == "neural":
        from airhockey.neural_deploy import NeuralPolicy
        if plan_iters is not None:
            raise ValueError("--plan applies only to tdmpc2; neural uses its actor directly")
        if not math.isclose(cmd_hz, 50.0):
            raise ValueError("neural arrival policies require --cmd-hz 50")
        # The GPU when there is one: the forward pass on the CPU stalls for
        # 15-20 ms whenever another program is hammering memory, at any
        # priority (airhockey.neural_deploy.inference_device). --device cpu
        # forces the CPU.
        policy = NeuralPolicy(ckpt or name, caps.speed_max, caps.accel_max,
                              shot_mode=shot_mode, device=device or "auto",
                              selector_options=selector_options)
        ms = policy.warm_up()
        print(f"neural checkpoint: {policy.ckpt}")
        print(f"single neural actor, {policy.net.obs_dim} inputs / 6 arrival outputs; "
              f"50 Hz; decoder + guard: {ms:.2f} ms median")
        print(f"network runs on: {policy.device} ({policy.device_reason})"
              + ("" if policy.device != "cpu" or device == "cpu" else
                 "  -- on the CPU a memory-heavy program on this PC can delay single ticks by 15-20 ms"))
        print(f"session caps: {caps.speed_max / 1000:g} m/s, "
              f"{caps.accel_max / 1000:g} m/s^2")
        print(neural_accel_alignment(policy))
        print(neural_request_alignment(policy))
        print("RMS: fresh drive telemetry with persistent model fallback for missing channels")
        return policy
    if kind == "sac":
        return _load_sac(name, caps)
    if kind == "builtin":
        if name not in BUILTIN_BOTS:
            raise SystemExit(f"no builtin bot {name!r}; have "
                             f"{sorted(BUILTIN_BOTS)}")
        return BUILTIN_BOTS[name](caps)
    if kind != "heuristic":
        raise SystemExit(f"unknown policy kind {kind!r} "
                         "(heuristic: / builtin: / tdmpc2: / neural: / sac:)")

    # Imported lazily so that --selftest, and therefore `pytest ai`, does not
    # depend on the heuristics module loading.
    from airhockey import heuristics       # noqa: PLC0415

    try:
        return heuristics.make_bot(name, _bot_config(caps))
    except ValueError as e:
        raise SystemExit(str(e)) from None


def list_heuristics() -> list[str]:
    from airhockey import heuristics       # noqa: PLC0415
    return sorted(heuristics.BOTS)


def _load_sac(run: str, caps: Caps):
    """STUB. Deliberately not implemented here.

    Everything needed already exists and none of it is in this file:

      airhockey.policy_loader.load_agent(run)   rebuilds the checkpoint
      airhockey.dynamics.table_mm_to_sim(...)   mm -> the sim frame, with
                                                the axis swap the table needs
      airhockey.dynamics.sim_to_table_mm(...)   its exact, UNCLAMPED inverse,
                                                for the action coming back.
                                                Use this rather than a local
                                                conversion: the two compose
                                                to the identity everywhere,
                                                and the clamp belongs to
                                                clamp_action() above, once.
      airhockey.batch_env.BatchAirHockeyEnv     defines OBS_DIM and the
                                                order of the observation
      airhockey.heuristic_bridge.SimBridge      the SAME translation in the
                                                other direction, already
                                                written and round-trip
                                                tested. Read it first; the
                                                cap-band constants an action
                                                encodes are there.

    The work is an adapter with exactly one job: turn the mm report above
    into the observation vector the checkpoint was TRAINED on, and turn the
    agent's normalised [-1, 1] action back into a target in mm plus caps.
    Two things make that more than a unit conversion and are why it is not
    stubbed in as a guess:

      * the observation layout is a property of the checkpoint, and TD-MPC2
        checkpoints do not carry their hyperparameters (see policy_loader);
        building it from the wrong assumption produces plausible motion
        rather than an error.
      * whether the agent emits caps depends on the checkpoint's action
        mode: TD-MPC2 runs emit a target POSITION only (caps must come from
        a flag or the training config), while SAC runs trained with
        action_mode="profile_v" emit (x, y, speed_frac, accel_frac) -- four
        dims, caps as fractions of the machine's. Feed the wrong assumption
        and you get plausible motion at the wrong caps, not an error.

    One concrete inherited limitation, so the adapter's author meets it
    here rather than on the rig: a policy trained on the history obs
    carries its lag set's residual bounce blindness (batch_env
    HISTORY_PUCK_LAGS comment: worst case ~22% vy error for under one
    decision tick, bounce aged ~45 ms). Expect occasional mis-timed play
    in the first tick after rail contact and only then -- that is the
    observation, not the adapter, and densifying the lags before a
    training run is the fix if it matters on the table.
    """
    raise NotImplementedError(
        f"--policy sac:{run} is not implemented. See _load_sac() in "
        f"{__file__} for the three pieces it needs and why the observation "
        f"layout cannot be guessed.")


# ── Session log ─────────────────────────────────────────────────────────
#
# Two files per session under --log-dir (default logs/run_policy/):
#
#   <stamp>.log        everything printed, plus the startup context (args,
#                      checkpoint, git commit) -- the terminal, kept.
#   <stamp>.ticks.csv  one row per command tick: what the policy was SHOWN
#                      (puck fix and history depth, own mallet and where it
#                      came from, opponent, the encoded observation when the
#                      policy is a checkpoint), what it ASKED for, what was
#                      SENT after the clamp, the caps in force, the lag and
#                      the tick's cost breakdown.
#
# The point of the second file: a bad move on the table is either a bad
# observation or a bad decision, and without the observation as the policy
# saw it there is no telling which. 100 rows a second, ~1 MB a minute.
# The master keeps its own logs/cdpr_master.log.


class _Tee:
    """stdout that also lands in a file. Line-flushed to the file so a
    crash keeps everything up to the line before it."""

    def __init__(self, stream, fh):
        self._s, self._f = stream, fh

    def write(self, data):
        self._s.write(data)
        self._f.write(data)
        if "\n" in data:
            self._f.flush()
        return len(data)

    def flush(self):
        self._s.flush()
        self._f.flush()

    def __getattr__(self, name):
        return getattr(self._s, name)


TICK_COLUMNS = [
    "t_cam", "t_wall", "lag_ms", "skipped", "blind",
    "puck_x", "puck_y", "puck_n", "puck_age_ms",
    "mallet_x", "mallet_y", "mallet_src",
    # Both views of the own mallet, always: the controller's is step counts
    # through the cable model, the camera's is measured, and the gap between
    # them is the only evidence of the belief parting company with the
    # paddle (it read 2023 mm, past the rail, at 60 m/s^2).
    "ctl_mallet_x", "ctl_mallet_y", "ctl_age_ms", "cam_mallet_x", "cam_mallet_y",
    "opp_x", "opp_y",
    *[f"obs{k}" for k in range(17)],
    "raw_x", "raw_y", "raw_speed", "raw_accel",
    "cmd_x", "cmd_y", "cmd_speed", "cmd_accel", "flags",
    "limits_speed", "limits_accel",
    "track_ms", "io_ms", "policy_ms",
    "neural_obs", "neural_action", "neural_load_fresh", "neural_state_source", "neural_state_age_ms",
    # The request the actor was given this tick (none / left / right /
    # straight) and, on the tick a robot shot resolves, its realised route
    # (shot_selector.RouteClassifier: route or the reason it was dropped).
    "shot_request", "shot_route",
]


class SessionLog:
    def __init__(self, log_dir: Path, stamp: str | None = None):
        import datetime                    # noqa: PLC0415

        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = stamp or datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = log_dir / f"{stamp}.log"
        self.ticks_path = log_dir / f"{stamp}.ticks.csv"
        self._fh = open(self.path, "w")
        self._ticks = open(self.ticks_path, "w")
        self._ticks.write(",".join(TICK_COLUMNS) + "\n")
        self.n_rows = 0
        self._prev_stdout = None
        self.replay = None

    def capture_stdout(self) -> None:
        self._prev_stdout = sys.stdout
        sys.stdout = _Tee(sys.stdout, self._fh)

    def context(self, args) -> None:
        import subprocess                  # noqa: PLC0415
        from airhockey.replay_log import ReplayLog

        replay_path = self.path.with_suffix('.replay.jsonl')
        self.replay = ReplayLog(replay_path, args)
        print(f"[log] full camera replay -> {replay_path}")

        try:
            rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                 capture_output=True, text=True, cwd=ROOT,
                                 timeout=5).stdout.strip()
        except Exception:                  # noqa: BLE001
            rev = "?"
        print(f"[log] {self.path}")
        print(f"[log] ticks -> {self.ticks_path}")
        print(f"[log] git {rev}   args {vars(args)}")

    def tick(self, row: dict) -> None:
        vals = []
        for c in TICK_COLUMNS:
            v = row.get(c)
            if v is None:
                vals.append("")
            elif isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(str(v))
        self._ticks.write(",".join(vals) + "\n")
        self.n_rows += 1
        if self.n_rows % 100 == 0:
            self._ticks.flush()

    def close(self) -> None:
        if self.replay is not None:
            try:
                self.replay.close()
            except OSError:
                pass
        if self._prev_stdout is not None:
            sys.stdout = self._prev_stdout
            self._prev_stdout = None
        for fh in (self._fh, self._ticks):
            try:
                fh.flush()
                fh.close()
            except Exception:              # noqa: BLE001
                pass


# ── The tick ────────────────────────────────────────────────────────────


def plan(policy, report: ReportBuilder, t: float, caps: Caps,
         prev: tuple[float, float] | None):
    """One command decision. No I/O, so the tests can call it directly."""
    action, flags, _raw = plan_detail(policy, report, t, caps, prev)
    return action, flags


def plan_detail(policy, report: ReportBuilder, t: float, caps: Caps,
                prev: tuple[float, float] | None, lag_s: float = 0.0):
    """plan(), plus what the policy asked for BEFORE the clamp."""
    raw = policy(report.observation(t, mallet_fallback=prev, lag_s=lag_s))
    # heuristics bots return a Command; the builtins and anything simpler
    # return the same four numbers as a tuple.
    as_tuple = getattr(raw, "as_tuple", None)
    if callable(as_tuple):
        raw = as_tuple()
    if not (isinstance(raw, (tuple, list)) and len(raw) == 4):
        raise TypeError(f"policy returned {raw!r}; expected a 4-tuple "
                        "(x_mm, y_mm, speed_mm_s, accel_mm_s2) or a "
                        "heuristics.Command")
    asked = Action(*(float(v) for v in raw))
    action, flags = clamp_action(asked, caps, prev)
    flags.extend(getattr(policy, "last_flags", []))
    return action, flags, asked


# ── Selftest ────────────────────────────────────────────────────────────


def _synthetic_puck(duration_s: float = 2.0, fps: float = 200.0):
    """A puck crossing the table and bouncing off one side rail.

    Straight lines with a specular bounce -- the point is not physical
    fidelity (batch_physics does that) but to sweep the report through a
    velocity reversal and drive the policy across the workspace, so that the
    clamp and the cap committer are exercised on a moving target rather than
    on a stationary one.

    Yields (t, x_mm, y_mm) at the camera's frame rate.

    Aimed THROUGH the middle of the table on purpose: that is where the IR
    ring's reflection blinds the tracker, so this is the trajectory that
    makes the caller's dropout branch run. A puck that misses the patch
    tests the easy half only.
    """
    x, y = 200.0, 900.0
    vx, vy = 3000.0, -1559.0         # mm/s, through table centre at t~0.27s
    dt = 1.0 / fps
    lo = geom.RAIL_MIN_Y + geom.PUCK_RADIUS_MM
    hi = geom.RAIL_MAX_Y - geom.PUCK_RADIUS_MM
    n = int(duration_s * fps)
    for k in range(n):
        x += vx * dt
        y += vy * dt
        if y > hi:
            y = 2 * hi - y
            vy = -vy
        elif y < lo:
            y = 2 * lo - y
            vy = -vy
        if x > geom.RAIL_MAX_X - geom.PUCK_RADIUS_MM:
            vx = -abs(vx)
        elif x < geom.RAIL_MIN_X + geom.PUCK_RADIUS_MM:
            vx = abs(vx)
        yield k * dt, x, y


class _Hostile:
    """A bot that asks for things it must not be given.

    The clamp is the only thing between a policy and the machine, so it is
    tested against a policy that is actively wrong rather than only against
    one that is merely imperfect. Cycles through: far outside the workspace
    on each axis, a speed and accel well over the caps, negative caps, and a
    NaN target -- the one case min/max cannot bound.
    """

    def __init__(self, caps: Caps):
        self.caps = caps
        self.k = 0

    def __call__(self, obs):
        self.k += 1
        bad = [
            (1e6, 1e6, 1e6, 1e6),
            (-1e6, -1e6, -1.0, -1.0),
            (geom.WS_MAX_X + 500.0, geom.WS_MIN_Y - 500.0, 0.0, 0.0),
            (float("nan"), 400.0, float("inf"), float("nan")),
        ]
        if self.k % 5 == 0:
            return bad[(self.k // 5) % len(bad)]
        hist = obs[OBS_PUCK]
        y = hist[0][1] if hist else geom.HOME_Y
        # A target that legitimately sweeps the workspace, so the committer
        # sees real cap changes rather than a constant.
        speed = 1000.0 + 6000.0 * (0.5 + 0.5 * math.sin(self.k * 0.05))
        return (geom.WS_MAX_X, y, speed, 0.6 * speed * 4.0)


def selftest(verbose: bool = True) -> dict:
    """The whole chain on a synthetic puck. No camera, no robot, no cv2.

    Returns a stats dict so a test can assert on it; raises AssertionError
    on anything that would have been unsafe on the rig.
    """
    caps = Caps()
    fps, cmd_hz = 200.0, ACTION_HZ  # the rig's real rates
    results = {}

    policies = [("builtin:hold", HoldCentre(caps)),
                ("builtin:tracky", TrackY(caps)),
                ("hostile", _Hostile(caps))]
    # Every REAL bot too. This is the part that proves the deployment path:
    # that the dict above is what TrackerReport.coerce accepts, and that the
    # Command coming back is unwrapped and clamped like anything else. A
    # selftest that only ran the builtins would pass while the one interface
    # that matters was broken.
    try:
        policies += [(f"heuristic:{n}", load_policy(f"heuristic:{n}", caps))
                     for n in list_heuristics()]
    except ImportError:
        print("  (airhockey.heuristics not importable — builtins only)")

    for label, policy in policies:
        report = ReportBuilder()
        committer = CapCommitter(client=None)
        prev: tuple[float, float] | None = None
        next_cmd, period = 0.0, 1.0 / cmd_hz
        cmds: list[Action] = []
        flagged = 0

        for t, x, y in _synthetic_puck(fps=fps):
            report.frame()
            # A dropout wherever the IR ring blinds the tracker: the puck is
            # simply not added, exactly as the real loop does it.
            if not (abs(x - geom.GRID_X_MM / 2) < 46.0
                    and abs(y - geom.GRID_Y_MM / 2) < 51.5):
                report.add_puck(t, x, y)
            report.add_mallet(t, geom.HOME_X, geom.HOME_Y)

            if t < next_cmd:
                continue
            next_cmd = t + period
            action, flags = plan(policy, report, t, caps, prev)
            if flags:
                flagged += 1
            committer.maybe_commit(t, action.speed_mm_s, action.accel_mm_s2)
            prev = (action.x_mm, action.y_mm)
            cmds.append(action)

        assert cmds, f"{label}: no commands produced"
        assert report.n_puck < report.n_frames, \
            f"{label}: the puck was seen on every frame — the synthetic " \
            "trajectory missed the glare patch, so the dropout branch of " \
            "the report never ran"
        for a in cmds:
            assert math.isfinite(a.x_mm) and math.isfinite(a.y_mm), \
                f"{label}: non-finite target {a}"
            assert geom.in_workspace(a.x_mm, a.y_mm), \
                f"{label}: target outside the workspace: {a}"
            assert caps.speed_min <= a.speed_mm_s <= caps.speed_max, \
                f"{label}: speed cap out of range: {a}"
            assert caps.accel_min <= a.accel_mm_s2 <= caps.accel_max, \
                f"{label}: accel cap out of range: {a}"

        # History must stay newest-first and inside its window, or a bot
        # reading hist[0] as "now" is reading something else.
        hist = report.observation(report.t_puck)[OBS_PUCK]
        ts = [s[2] for s in hist]
        assert ts == sorted(ts, reverse=True), f"{label}: history not newest-first"
        assert not ts or ts[0] - ts[-1] <= HISTORY_S + 1e-9, \
            f"{label}: history spans {ts[0] - ts[-1]:.3f}s > {HISTORY_S}"

        # The committer's whole job: LIMITS must not track the command rate.
        span = cmds and (len(cmds) / cmd_hz) or 1.0
        assert committer.n_commits <= math.ceil(
            span / committer.min_interval_s) + 1, \
            f"{label}: {committer.n_commits} LIMITS in {span:.2f}s — " \
            "rate limit is not holding"

        results[label] = {
            "commands": len(cmds),
            "clamped": flagged,
            "limits": committer.n_commits,
            "limits_suppressed": committer.n_suppressed,
            "puck_seen": report.n_puck,
            "frames": report.n_frames,
        }
        if verbose:
            r = results[label]
            print(f"  {label:16s} {r['commands']:4d} cmds  "
                  f"{r['clamped']:3d} clamped  "
                  f"{r['limits']:2d} LIMITS "
                  f"({r['limits_suppressed']:4d} suppressed)  "
                  f"puck seen {100 * r['puck_seen'] / r['frames']:3.0f}%")

    assert results["hostile"]["clamped"] > 0, \
        "the hostile bot was never clamped — the clamp is not being reached"

    results["watchdog"] = _watchdog_scenario(caps, fps, cmd_hz, verbose)

    if verbose:
        print("selftest PASSED — every command inside the workspace and the "
              "caps, including the ones the policy got wrong")
    return results


def _watchdog_scenario(caps: Caps, fps: float, cmd_hz: float,
                       verbose: bool) -> dict:
    """Feed a puck, cut it, feed it again. Commands must freeze in the middle.

    The scenario the watchdog exists for is not a dropout -- the loop above
    already covers those -- it is the feed simply stopping while everything
    else keeps running. That is what a puck knocked off the table looks like,
    and what a dead tracker looks like, and in both cases the bot goes on
    producing targets from a history that empties out under it.

    The policy is not called while blind; the hold captures the current
    paddle position, just as the live runner does.
    """
    policy = load_policy("builtin:tracky", caps)
    watchdog = PuckWatchdog(DEFAULT_PUCK_TIMEOUT_S)
    report = ReportBuilder()
    prev: tuple[float, float] | None = None
    next_cmd, period = 0.0, 1.0 / cmd_hz

    # 1.0 s of puck, 3.0 s of nothing, 1.0 s of puck again.
    feed_gap = (1.0, 4.0)
    during_blind: list[tuple[float, float]] = []
    after: list[tuple[float, float]] = []
    trip_target: tuple[float, float] | None = None
    events = []

    for t, x, y in _synthetic_puck(duration_s=5.0, fps=fps):
        report.frame()
        if not feed_gap[0] <= t < feed_gap[1]:
            report.add_puck(t, x, y)
            watchdog.observe(t, x, y)
        report.add_mallet(t, geom.HOME_X, geom.HOME_Y)

        if t < next_cmd:
            continue
        next_cmd = t + period

        was_blind = watchdog.blind
        event = watchdog.update(t - report.t_puck)
        if event:
            events.append((t, event))
        if watchdog.blind:
            if not was_blind:
                trip_target = puck_hold_target(report, t) if prev is not None else None
                prev = trip_target
            if prev is not None:
                during_blind.append(prev)
            continue

        action, _flags = plan(policy, report, t, caps, prev)
        prev = (action.x_mm, action.y_mm)
        if t > feed_gap[1]:
            after.append(prev)

    assert watchdog.n_trips == 1, \
        f"watchdog tripped {watchdog.n_trips} times, expected exactly 1"
    assert len(events) == 2, f"expected a trip and a recovery, got {events}"
    assert not watchdog.blind, "watchdog never recovered after the puck came back"

    # THE ASSERTION THAT MATTERS: nothing moved while blind.
    assert during_blind, "the blind window produced no ticks at all"
    assert trip_target is not None
    assert all(c == trip_target for c in during_blind), \
        f"commands changed while the puck was gone: {set(during_blind)}"

    # And it really did resume, rather than staying frozen for ever.
    assert len(set(after)) > 1, \
        "commands never varied again after the puck came back"

    if verbose:
        print(f"  {'watchdog':16s} tripped at {events[0][0]:.2f}s, held "
              f"{len(during_blind):4d} ticks at "
              f"({trip_target[0]:.0f},{trip_target[1]:.0f}), recovered at "
              f"{events[1][0]:.2f}s")
    return {
        "trips": watchdog.n_trips,
        "held_ticks": len(during_blind),
        "trip_target": trip_target,
        "resumed_targets": len(set(after)),
    }


# ── Live / dry-run loop ─────────────────────────────────────────────────

_stop = False


def _sig(_s, _f):
    global _stop
    _stop = True



def take_up_slack(client, stopped, poll_s: float = 0.1) -> dict:
    """cdpr_master's TAKEUP, interruptible.

    The command blocks for as long as the cables take (up to two minutes),
    and Ctrl-C here only sets a flag, so the request runs on a thread while
    this one watches the flag. Stopping closes the socket, which the master
    reads as "stop": it disables the drives. Raises KeyboardInterrupt then.
    """
    import threading    # noqa: PLC0415
    out: dict = {}

    def work():
        try:
            out["result"] = client.take_up_slack()
        except Exception as e:      # noqa: BLE001
            out["error"] = e

    worker = threading.Thread(target=work, daemon=True)
    worker.start()
    while worker.is_alive():
        worker.join(poll_s)
        if worker.is_alive() and stopped():
            client.abort()
            worker.join(5.0)
            raise KeyboardInterrupt
    if "error" in out:
        raise out["error"]
    return out["result"]


def run(args) -> int:
    """The real loop. Imports the camera only here, so --selftest need not."""
    sys.path.insert(0, str(ROOT / "vision" / "bin"))
    from mallet_stream import MalletTracker      # noqa: PLC0415
    from puck_stream import BlobStream, PuckTracker  # noqa: PLC0415
    import track_mallet as tm                    # noqa: PLC0415

    caps = session_caps(args)
    # getattr: the tests drive run() with a hand-built Namespace.
    log_dir = getattr(args, "log_dir", None)
    slog = SessionLog(Path(log_dir)) if log_dir else None
    if slog is not None:
        slog.capture_stdout()
        slog.context(args)
    print(f"Camera: {args.exposure:g} us, {args.gain:g} dB, "
          f"threshold {args.threshold}, {args.fps:g} Hz")
    policy = load_policy(args.policy, caps, getattr(args, "plan", None),
                         getattr(args, "device", None),
                         shot_mode=getattr(args, "shot_type", "none"),
                         cmd_hz=float(getattr(args, "cmd_hz", ACTION_HZ)),
                         puck_timeout=float(getattr(args, "puck_timeout", DEFAULT_PUCK_TIMEOUT_S)),
                         ckpt=getattr(args, "resolved_checkpoint", None),
                         selector_options=selector_options(args))

    from airhockey.camera_handoff import release_preview_camera
    try:
        if release_preview_camera():
            print("Stopped web UI camera preview; camera handed to policy.")
    except RuntimeError as e:
        sys.exit(f"camera handoff failed ({e}). No hardware was enabled.")

    client = None
    if args.live:
        print("\n" + "!" * 68)
        print("!!  --live: THE ROBOT WILL MOVE. Stand clear of the table.")
        print(f"!!  policy {args.policy}   caps <= {args.speed:.0f} mm/s, "
              f"{args.accel:.0f} mm/s^2"
              + (f"   accel floor {caps.accel_min:.0f} mm/s^2" if caps.accel_min > Caps.accel_min else ""))
        print("!!  ctrl-C stops it and brakes the paddle where it stands.")
        print("!" * 68 + "\n")

        from airhockey.hardware import CDPRClient   # noqa: PLC0415
        client = CDPRClient()
        try:
            client.connect()
        except OSError as e:
            sys.exit(f"cannot reach cdpr_master on 8421 ({e}) — is it "
                     "running?\n  sw/build/cdpr_master\n"
                     "Run that ALONE — not alongside sw/build/activate, "
                     "which opens the same USB port.")

        if _stop:
            # Ctrl-C during the load or the compile only sets the flag; the
            # first live run of retrain40 enabled the drives on the way out
            # and left the Teensy's timer running for the next session.
            print("stopped before enabling -- nothing was commanded")
            client.close()
            return 0
        if slog is not None and slog.replay is not None:
            # One cached metadata query before enabling, never motor SDK I/O
            # inside the policy tick. Master logging continues independently.
            try:
                source = client.get_motor_load(metadata_only=True)
                slog.replay.motor_load_source(source)
                print(f"[log] motor load -> {source['path']}")
            except (RuntimeError, ValueError, KeyError) as e:
                # Older masters do not implement LOADMETA. A broken connection
                # is intentionally not swallowed; enabling must not follow it.
                print(f"[log] motor-load metadata unavailable: {e}")
        if hasattr(policy, 'workspace_bounds_mm'):
            from airhockey.neural_deploy import verify_firmware_workspace
            try:
                actual_bounds = client.get_workspace()
                verify_firmware_workspace(policy.workspace_bounds_mm, actual_bounds)
                print(f"Firmware workspace verified: {actual_bounds} mm")
            except Exception:
                client.close()
                raise
        if not args.no_enable and not getattr(args, "no_takeup", False):
            # Before the paddle is measured: winding in slack can slide it.
            print("taking up cable slack (spools turn slowly; the drives "
                  "energize, wind in until each feels its cable, de-energize)...")
            try:
                took = take_up_slack(client, lambda: _stop)
                print("  wound in " + " ".join(f"{v:.1f}" for v in took["wound_mm"])
                      + " mm; holding currents "
                      + " ".join(f"{v:+.2f}" for v in took["amps"]) + " A")
            except KeyboardInterrupt:
                print("stopped during slack take-up -- the master disabled the "
                      "drives; nothing else was commanded")
                return 0
            except Exception as e:      # noqa: BLE001
                if "disable hardware before" in str(e):
                    # Someone enabled the drives already; they are holding.
                    print("  skipped: the drives are already enabled")
                else:
                    try:
                        client.close()
                    except Exception:   # noqa: BLE001
                        pass
                    sys.exit(f"slack take-up failed: {e}\n"
                             "  Nothing else was commanded. --no-takeup skips this step.")

        # Measure the paddle BEFORE opening the tracker: one process at a
        # time can hold the Spinnaker device, and ENABLE needs this position
        # -- it is the reference every later cable length is measured from,
        # so an error here offsets the whole session.
        print("measuring the paddle for the enable reference...")
        try:
            mx, my = tm.measure(exposure=args.exposure, gain=args.gain,
                                threshold=args.threshold)[:2]
        except Exception as e:      # noqa: BLE001
            client.close()
            sys.exit(f"could not measure the paddle ({e}).\n"
                     "  The web preview was checked before acquisition. "
                     "Check for another camera process or a USB/camera stall.")
        print(f"  paddle at ({mx:.1f}, {my:.1f}) mm")

        if _stop:
            print("stopped before enabling -- the drives are not energized")
            client.close()
            return 0
        if not args.no_enable:
            print("ENABLING the drives (they will hold position, not move)...")
            try:
                client.enable(mx, my)
            except Exception as e:      # noqa: BLE001
                sys.exit(f"enable failed: {e}")
            print("  enabled")
        client.set_ramp(args.ramp)

    tracker = PuckTracker()
    own = MalletTracker(tracker, markers=3)
    opp = MalletTracker(tracker, markers=1) if args.opponent else None
    report = ReportBuilder()
    committer = CapCommitter(client, min_interval_s=args.limits_interval)
    lag = LagMonitor()
    watchdog = PuckWatchdog(args.puck_timeout)
    # Opt-in: with the ceilings set to the sim body's, a governor that trims
    # them whenever the paddle lags would quietly run a different machine
    # than the one asked for.
    governor = (FollowGovernor(caps, tol_mm=getattr(args, "follow_tol", 40.0))
                if getattr(args, "governor", False) else None)

    stream = BlobStream(fps=args.fps, exposure=args.exposure, gain=args.gain,
                        threshold=args.threshold)
    tag = "" if args.live else "  [DRY RUN — commanding nothing]"
    print(f"tracking {stream.width}x{stream.height} at {args.fps:.0f} Hz, "
          f"commanding at {args.cmd_hz:.0f} Hz{tag} — ctrl-C to stop\n")

    period = 1.0 / args.cmd_hz
    next_cmd = 0.0
    prev: tuple[float, float] | None = None
    hold_target: tuple[float, float] | None = None
    idle_return = PuckIdleReturn()
    action = None
    flags: list[str] = []
    n_clamped = 0
    last_print = 0.0
    next_load = 0.0
    load_warning = False
    warned_disagree = False
    t_wall = time.time()
    # Where the tick goes, so a loop that falls behind the camera says WHY:
    # tracking per frame, the master round trips per tick, the policy per
    # tick. Windowed per status line.
    cost = {"track": 0.0, "io": 0.0, "policy": 0.0, "frames": 0, "ticks": 0}
    shedder = FrameShedder(period)
    try:
        for batch in _batches(stream):
            if _stop:
                break
            # Track EVERY frame that arrived (the estimators want them all,
            # and tracking is cheap); decide once, on the newest, below.
            w0 = time.perf_counter()
            if slog is not None and slog.replay is not None:
                slog.replay.sync(batch[-1][1], time.monotonic())
            for _seq, t, blobs in batch:
                report.frame()
                puck = tracker.update(t, blobs)
                # n_markers is 0 on a coasted frame. Only a real fix is
                # history; see ReportBuilder for why the coast must not be.
                if puck is not None and tracker.n_markers > 0:
                    report.add_puck(t, puck[0], puck[1])
                    watchdog.observe(t, puck[0], puck[1])
                got = own.update(blobs)
                if got is not None:
                    report.add_mallet(t, got[0], got[1])
                    report.mallet_theta = getattr(own, "theta", None)
                if opp is not None:
                    got = opp.update(blobs)
                    if got is not None:
                        report.add_opponent(t, got[0], got[1])
                if slog is not None and slog.replay is not None:
                    slog.replay.frame(t, report)
                    slog.replay.tracking_diagnostics(t, tracker, blobs, report)
            cost["track"] += time.perf_counter() - w0
            cost["frames"] += len(batch)
            t = batch[-1][1]
            now = time.time()
            lag.update(t, now)
            msg = lag.warn_once()
            if msg:
                print(msg)
            msg = shedder.note_batch([f[1] for f in batch], lag.lag, now)
            if msg:
                print(msg)

            if t < next_cmd:
                continue
            next_cmd = t + period
            cost["ticks"] += 1
            # The controller sample is labelled with camera tick t below.
            # Keep its host-clock anchor so command delivery includes all work
            # after that query, including LOAD, planning, and LIMITS round trips.
            state_sampled_at = time.monotonic()

            # The CONTROLLER's own position, preferred over the camera for
            # the report's `mallet`. Cheap enough to do every tick: the
            # master answers POS straight out of its cached status under a
            # mutex (cdpr_master.cpp:387) without touching the Teensy, so
            # unlike CMD and LIMITS this is a localhost round trip with no
            # serial in it at all.
            if client is not None:
                w0 = time.perf_counter()
                try:
                    px, py, _vx, _vy, sample_age = client.get_position_sample()
                    state_sampled_at = time.monotonic()
                    report.set_controller_mallet(t, px, py, age_s=sample_age, velocity=(_vx, _vy))
                    if slog is not None and slog.replay is not None:
                        slog.replay.controller(t, px, py, _vx, _vy, sample_age)
                except Exception:      # noqa: BLE001
                    pass               # no status yet; the camera covers it
                cost["io"] += time.perf_counter() - w0
                if hasattr(policy, "update_motor_load") and time.monotonic() >= next_load:
                    w0 = time.perf_counter()
                    next_load = time.monotonic() + 0.1
                    try:
                        snapshot = client.get_motor_load()
                        policy.update_motor_load(snapshot, time.monotonic())
                    except (RuntimeError, ValueError, OSError) as e:
                        if not load_warning:
                            print(f"RMS telemetry unavailable; using persistent load model: {e}")
                            load_warning = True
                    cost["io"] += time.perf_counter() - w0
                d = report.mallet_disagreement(t)
                if d is not None and d > MALLET_DISAGREE_WARN_MM \
                        and not warned_disagree:
                    warned_disagree = True
                    print(f"WARNING: camera and controller disagree about the "
                          f"mallet by {d:.0f} mm. The controller's position "
                          f"comes from step counts through the cable model, "
                          f"the camera's is measured. Different sample times "
                          f"can contribute; compare the timestamped replay "
                          f"before interpreting this as following error.")

            was_blind = watchdog.blind
            event = watchdog.update(t - report.t_puck)
            if event:
                print(("" if args.live else "[DRY RUN] ") + event)
                if slog is not None and slog.replay is not None:
                    slog.replay.puck_watchdog(t, watchdog.blind, watchdog.reason)

            restore_caps = was_blind and not watchdog.blind and idle_return.returning
            if was_blind and not watchdog.blind:
                hold_target = None
                idle_return = PuckIdleReturn()
                reset = getattr(policy, "reset", None)
                if callable(reset):
                    reset()
                # Do not fit a new serve's velocity through the old goal.
                while report.puck and report.puck[-1][2] < watchdog.reacquired_since:
                    report.puck.pop()

            if watchdog.blind:
                # Capture the CURRENT position once, then keep that target
                # fixed. The old target may be a full swing away. Re-reading
                # position every tick would chase camera/controller noise.
                hold_io = 0.0
                try:
                    was_returning = idle_return.returning
                    hold_target = idle_return.update(report, t, reason=watchdog.reason)
                    if idle_return.returning and not was_returning:
                        dest = ("goal crease (center blind spot)"
                                if idle_return.center_blind else "slowly to center")
                        print(("" if args.live else "[DRY RUN] ") +
                              f"puck unseen for {PUCK_HOME_TIMEOUT_S:g}s — returning {dest}")
                    if prev is not None or idle_return.returning:
                        prev = hold_target
                        w0 = time.perf_counter()
                        sent_at = time.monotonic()
                        if idle_return.returning:
                            ret_speed, ret_accel = idle_return.return_caps(caps)
                            action = Action(*hold_target, ret_speed, ret_accel)
                            # Lower caps only after the full-authority brake
                            # has settled and fresh controller velocity is slow.
                            committer.maybe_commit(t, action.speed_mm_s, action.accel_mm_s2,
                                                   force=not was_returning)
                        if client is not None:
                            # Zero leaves both braking caps unchanged.
                            client.command_position(*hold_target, 0.0)
                        action = Action(*hold_target, committer.speed, action.accel_mm_s2)
                        if hasattr(policy, "on_command"):
                            policy.on_command(t, action,
                                              delivery_delay=max(0.0, (sent_at+time.monotonic())/2-state_sampled_at))
                        hold_io = time.perf_counter() - w0
                        cost["io"] += hold_io
                        if slog is not None and slog.replay is not None:
                            slog.replay.command(*prev, committer.speed,
                                                action.accel_mm_s2, sent_at)
                except Exception as e:      # noqa: BLE001
                    print(f"command failed: {e}")
                    break
                flags = [("puck_guard_crease" if idle_return.center_blind else "puck_return_home")
                         if idle_return.returning else "puck_hold"]
                if slog is not None and action is not None:
                    slog.tick(_tick_row(t, report, lag, watchdog, policy, action,
                                        action, flags, committer, cost,
                                        hold_io, 0.0, shedder.take_pending()))
                if t - last_print > 0.5:
                    last_print = t
                    _status(t, report, action, committer, flags, n_clamped,
                            report.n_frames / max(time.time() - t_wall, 1e-9),
                            args.live, lag, watchdog, _cost_line(cost),
                            shedder.skipped)
                continue

            w0 = time.perf_counter()
            action, flags, asked = plan_detail(policy, report, t, caps, prev,
                                               lag_s=lag.lag)
            tick_policy = time.perf_counter() - w0
            cost["policy"] += tick_policy
            if flags:
                n_clamped += 1
            if governor is not None:
                gap = report.mallet_disagreement(t)
                moving = prev is not None and math.hypot(
                    action.x_mm - prev[0], action.y_mm - prev[1]) > 5.0
                msg = governor.update(t, gap, moving)
                if msg:
                    print(("" if args.live else "[DRY RUN] ") + msg)
                action = governor.clamp(action)
            prior_target = prev
            prev = (action.x_mm, action.y_mm)
            w0 = time.perf_counter()
            sent_at = time.monotonic()
            committed = committer.maybe_commit(t, action.speed_mm_s, action.accel_mm_s2,
                                               force=restore_caps)
            if committed and prior_target is not None and slog is not None and slog.replay is not None:
                # LIMITS applies to the previous target before CMD arrives.
                slog.replay.command(*prior_target, committer.speed, committer.accel, sent_at)
            sent_at = time.monotonic()
            if client is not None:
                try:
                    # The committed speed rides along: the master re-sends
                    # SPEED to the Teensy only when it changes, so in steady
                    # state this costs nothing and after a LIMITS it costs
                    # one redundant round trip at most 5 times a second.
                    # The accel rides on the CMD too (forwarded only when
                    # it changes): a policy that commands its accel per
                    # move needs it applied THIS tick, not at the
                    # committer's 5 Hz.
                    client.command_position(action.x_mm, action.y_mm,
                                            committer.speed, action.accel_mm_s2)
                except Exception as e:      # noqa: BLE001
                    print(f"command failed: {e}")
                    break
            if hasattr(policy, "on_command"):
                policy.on_command(t, Action(action.x_mm, action.y_mm,
                                          committer.speed, action.accel_mm_s2),
                                  delivery_delay=max(0.0, (sent_at+time.monotonic())/2-state_sampled_at))
            tick_io = time.perf_counter() - w0
            cost["io"] += tick_io

            if slog is not None:
                if slog.replay is not None:
                    slog.replay.command(*prev, committer.speed, action.accel_mm_s2, sent_at)
                slog.tick(_tick_row(t, report, lag, watchdog, policy, asked,
                                    action, flags, committer, cost, tick_io,
                                    tick_policy, shedder.take_pending()))

            if t - last_print > 0.5:
                last_print = t
                _status(t, report, action, committer, flags, n_clamped,
                        report.n_frames / max(time.time() - t_wall, 1e-9),
                        args.live, lag, watchdog, _cost_line(cost),
                        shedder.skipped)
    finally:
        stream.close()
        if slog is not None and slog.replay is not None:
            try:
                slog.replay.end()
            except OSError:
                # A full disk must not prevent the existing braking path.
                pass
        _shutdown(client, args, prev)
        if hasattr(policy, "selector"):
            import json  # noqa: PLC0415
            print(f"[shots] {json.dumps(policy.selector.stats())}")
        if slog is not None:
            print(f"[log] {slog.n_rows} ticks -> {slog.ticks_path}")
            slog.close()
    return 0


def _tick_row(t, report: ReportBuilder, lag, watchdog, policy, asked: Action,
              action: Action, flags, committer, cost, tick_io, tick_policy,
              skipped: int = 0):
    st = report.staleness(t)
    hist = report.observation(t)[OBS_PUCK]
    # The same choice _own_mallet makes, so the column says what the policy
    # was actually given (it used to say "controller" whenever one was fresh).
    m = report.observation(t, lag_s=lag.lag)[OBS_MALLET]
    if report.controller_mallet is not None and tuple(m) == tuple(report.controller_mallet):
        src = "controller"
    elif report.mallet is not None and tuple(m) == tuple(report.mallet):
        src = "camera"
    else:
        src = "fallback"
    opp = report.opponent if t - report.t_opponent <= STALE_S else (None, None)
    row = {
        "t_cam": t, "t_wall": time.time(), "lag_ms": 1000.0 * lag.lag,
        "skipped": skipped,
        "blind": int(watchdog.blind),
        "puck_x": hist[0][0] if hist else None,
        "puck_y": hist[0][1] if hist else None,
        "puck_n": len(hist),
        "puck_age_ms": None if math.isinf(st["puck"]) else 1000.0 * st["puck"],
        "mallet_x": m[0], "mallet_y": m[1], "mallet_src": src,
        "ctl_mallet_x": report.controller_mallet[0] if report.controller_mallet else None,
        "ctl_mallet_y": report.controller_mallet[1] if report.controller_mallet else None,
        "ctl_age_ms": (1000.0 * (t - report.t_controller)
                       if math.isfinite(report.t_controller) else None),
        "cam_mallet_x": report.mallet[0] if report.mallet else None,
        "cam_mallet_y": report.mallet[1] if report.mallet else None,
        "opp_x": opp[0], "opp_y": opp[1],
        "raw_x": asked.x_mm, "raw_y": asked.y_mm,
        "raw_speed": asked.speed_mm_s, "raw_accel": asked.accel_mm_s2,
        "cmd_x": action.x_mm, "cmd_y": action.y_mm,
        "cmd_speed": action.speed_mm_s, "cmd_accel": action.accel_mm_s2,
        "flags": "+".join(flags),
        "limits_speed": committer.speed, "limits_accel": committer.accel,
        "track_ms": 1000.0 * cost["track"] / max(cost["frames"], 1),
        "io_ms": 1000.0 * tick_io, "policy_ms": 1000.0 * tick_policy,
    }
    obs = None if watchdog.blind else getattr(policy, "last_obs", None)
    if obs is not None and hasattr(policy, "loads"):
        row["neural_obs"] = "|".join(f"{float(v):.8g}" for v in obs)
        row["neural_action"] = "|".join(f"{float(v):.8g}" for v in policy.last_action)
        row["neural_load_fresh"] = "|".join(str(int(v)) for v in policy.loads.fresh.ravel())
        row["neural_state_source"] = getattr(policy, "state_source", "")
        row["neural_state_age_ms"] = 1000 * getattr(policy, "state_age", 0.0)
        row.update(_shot_columns(policy))
    if obs is not None:
        for k, v in enumerate(obs[:17]):
            row[f"obs{k}"] = float(v)
    return row


def _shot_columns(policy) -> dict:
    """The request the neural actor was given this tick and, when one of
    the robot's shots has just resolved, its realised route or why it was
    dropped (shot_selector.RouteClassifier)."""
    if not hasattr(policy, "selector"):
        return {}
    from airhockey.shot_selector import ROUTE_NAMES   # noqa: PLC0415
    row = {"shot_request": ROUTE_NAMES[policy.shot]}
    shot = policy.last_shot
    if shot is not None:
        row["shot_route"] = ROUTE_NAMES[shot["route"]] if shot["route"] else shot["how"]
    return row


def _cost_line(cost: dict) -> str:
    """Per-frame tracking and per-tick I/O and policy cost over the window,
    then reset the window. Against a 5 ms frame and a 10 ms tick."""
    f, k = max(cost["frames"], 1), max(cost["ticks"], 1)
    line = (f"track {1000 * cost['track'] / f:.2f}ms/frame  "
            f"io {1000 * cost['io'] / k:.2f}  policy {1000 * cost['policy'] / k:.2f}ms/tick")
    for key in ("track", "io", "policy"):
        cost[key] = 0.0
    cost["frames"] = cost["ticks"] = 0
    return line


def _status(t, report, action, committer, flags, n_clamped, rate, live, lag,
            watchdog, cost_line: str = "", skipped: int = 0):
    st = report.staleness(t)
    # Through observation() rather than off the deque, so the operator is
    # shown exactly the history a policy would be given -- expired the same
    # way. On a blind tick the policy is never called, so reading the raw
    # deque here would keep printing samples that have already aged out.
    hist = report.observation(t)[OBS_PUCK]
    puck = (f"({hist[0][0]:6.0f},{hist[0][1]:5.0f}) n={len(hist):2d}"
            if hist else "--                 ")
    age = "  ".join(
        f"{k} {'  --' if math.isinf(v) else f'{1000 * v:4.0f}ms'}"
        for k, v in st.items())
    # `action` is None until the first unblinded tick — a session that starts
    # with no puck in frame is held by the watchdog before it ever plans.
    if watchdog.blind:
        target = "HOLDING            " if action is None else \
            f"HOLD ({action.x_mm:6.0f},{action.y_mm:5.0f})"
    else:
        target = f"({action.x_mm:6.0f},{action.y_mm:5.0f})"
    caps = ("    --/    --" if committer.speed is None
            else f"{committer.speed:5.0f}/{committer.accel:6.0f}")
    print(f"{rate:6.1f} Hz  lag {1000 * lag.lag:4.0f}ms  puck {puck}  {age}"
          f"  -> {target} @ {caps}"
          f"  {'' if live else 'WOULD SEND  '}"
          f"clamped {n_clamped}"
          + (f"  shed {skipped}" if skipped else "")
          + (f"  badfix {report.n_implausible}" if report.n_implausible else "")
          + (f"  [{','.join(flags)}]" if flags else "")
          + (f"  | {cost_line}" if cost_line else ""))


# A stop from the 8000 mm/s cap at the 24000 mm/s^2 one takes v/a = 0.33 s,
# plus the jerk ramp. Half a second covers it with margin.
BRAKE_SETTLE_S = 0.5
# --park home: how often the traverse is checked, and what counts as there.
PARK_POLL_S = 0.05
PARK_ARRIVED_MM = 3.0
PARK_ARRIVED_MM_S = 20.0


def _shutdown(client, args, prev):
    """Brake the paddle, then let go of the master.

    BRAKES AT WHATEVER CAPS ARE ALREADY SET, and does not lower them first.
    That looks backwards and is the important detail here: stopping distance
    is v^2/2a, so dropping the accel cap on the way into a stop LENGTHENS it.
    From 8000 mm/s, braking at 24000 mm/s^2 needs 1.3 m; at a "gentle" 2000
    it would need 16 m, which is eight times the table. A shutdown that set
    soft limits before commanding the stop would be the one that drove the
    paddle into the rail.

    Stopping in place rather than driving home, for a related reason: HOME is
    a full-speed traverse across the table, begun at the moment the operator
    pressed ctrl-C and is least expecting the machine to set off somewhere.
    --park home still does it, but only AFTER the brake has settled, so the
    traverse starts from rest and the soft caps then apply to a move that is
    actually slow.

    The drives are left as they were, exactly as goalie_demo does it: this
    process did not energize them beyond ENABLE, and de-energizing drops the
    paddle's cable tension.
    """
    if client is None:
        return
    try:
        # Where it is NOW. Commanding the current position is what makes the
        # firmware's braking curve run; commanding the last target would let
        # it carry on there.
        try:
            bx, by, _vx, _vy = client.get_position()
            bx, by = geom.clamp_to_workspace(bx, by)
        except Exception:      # noqa: BLE001
            bx, by = prev if prev is not None else (geom.HOME_X, geom.HOME_Y)
        try:
            client.command_position(bx, by, 0.0)   # 0 = leave the cap alone
        except RuntimeError as e:
            if "fault" in str(e):
                # The master already stopped the Teensy and dropped every
                # drive; there is nothing left to brake.
                print(f"\n{e}\n  The master has disabled all drives. "
                      "Nothing is moving. Re-ENABLE after the drive cools.")
                client.close()
                return
            raise
        time.sleep(BRAKE_SETTLE_S)
        where = f"({bx:.0f}, {by:.0f})"

        if args.park == "home":
            client.set_limits(args.park_speed, args.park_accel)
            client.command_position(geom.HOME_X, geom.HOME_Y, args.park_speed)
            # Stay connected until it is there. Whoever started this session
            # (play.sh stopping its master, the web UI's Stop AI) de-energizes
            # the drives as soon as it exits, and before 2026-11-18 this
            # returned after 0.3 s: the traverse was cut short wherever the
            # mallet happened to be.
            distance = math.hypot(geom.HOME_X - bx, geom.HOME_Y - by)
            limit_s = (distance / max(args.park_speed, 1.0)
                       + args.park_speed / max(args.park_accel, 1.0) + 1.5)
            where = f"HOME ({geom.HOME_X:.0f}, {geom.HOME_Y:.0f})"
            for _ in range(max(1, int(limit_s / PARK_POLL_S))):
                time.sleep(PARK_POLL_S)
                try:
                    x, y, vx, vy = client.get_position()
                except Exception:      # noqa: BLE001
                    break
                if (math.hypot(x - geom.HOME_X, y - geom.HOME_Y) <= PARK_ARRIVED_MM
                        and math.hypot(vx, vy) <= PARK_ARRIVED_MM_S):
                    break
            else:
                where = (f"({x:.0f}, {y:.0f}), still short of HOME after "
                         f"{limit_s:.1f} s")

        client.close()
        print(f"\nparked at {where}, disconnected "
              "(drives left as they were)")
    except Exception as e:      # noqa: BLE001
        print(f"\nshutdown command failed: {e}\n"
              "  The paddle may still be moving toward its last target. "
              "Ctrl-C cdpr_master.")


def selector_options(args) -> dict:
    """--shot-type auto's governor flags as ShotSelector keywords (defaults when absent)."""
    from airhockey.shot_selector import DEFAULTS   # noqa: PLC0415
    return {key: getattr(args, "shot_" + key, None) if getattr(args, "shot_" + key, None) is not None else value
            for key, value in DEFAULTS.items()}


def session_caps(args) -> Caps:
    floor = Caps.accel_min
    if args.policy.startswith("neural:"):
        floor = min(floor, 0.05 * args.accel)
    return Caps(speed_max=args.speed, accel_max=args.accel,
                accel_min=max(floor, getattr(args, "accel_floor", None) or 0.0))


def resolve_limits(args) -> tuple[float, float]:
    """Cap ceilings: explicit flag > --gentle > checkpoint > legacy default.

    --speed/--accel default to None rather than to a number so that "the
    user asked for this" and "nobody said" are distinguishable. Without that
    --gentle would have to either lose to a default the user never typed, or
    silently override a value they did.
    """
    default_speed, default_accel = Caps.speed_max, Caps.accel_max
    kind, _, name = getattr(args, "policy", "").partition(":")
    if kind == "tdmpc2":
        from airhockey.policy_loader import resolve_checkpoint, trained_limits  # noqa: PLC0415

        # Pin latest once so metadata and weights always refer to the same run.
        args.resolved_checkpoint = str(resolve_checkpoint(name))
        default_speed, default_accel = (
            v * 1000.0 for v in trained_limits(Path(args.resolved_checkpoint).parent))
    if kind == "neural":
        from airhockey.neural_deploy import resolve_neural_checkpoint, neural_limits
        args.resolved_checkpoint = str(resolve_neural_checkpoint(name))
        default_speed, units_accel = (
            v * 1000 for v in neural_limits(args.resolved_checkpoint))
        # The default is the limit the checkpoint's body trained under (its
        # difficulty); anything up to its coordinate units is accepted and
        # reported as a deviation.
        from airhockey.neural_deploy import neural_body_accel  # noqa: PLC0415
        default_accel = neural_body_accel(args.resolved_checkpoint) * 1000
    speed = args.speed
    if speed is None:
        speed = GENTLE_SPEED if args.gentle else default_speed
    accel = args.accel
    if accel is None:
        accel = GENTLE_ACCEL if args.gentle else default_accel
    if not all(math.isfinite(v) and v > 0 for v in (speed, accel)):
        raise ValueError("speed and acceleration ceilings must be finite and positive")
    if kind == "neural":
        if speed > default_speed or accel > units_accel:
            raise ValueError("neural session caps cannot exceed checkpoint training limits")
        if not math.isclose(getattr(args, "ramp", 3.0), 3.0):
            raise ValueError("neural arrival policies require the trained --ramp 3")
        if getattr(args, "governor", False):
            raise ValueError("neural arrival policies already choose per-tick acceleration; omit --governor")
        if (getattr(args, "accel_floor", None) or 0.0) > 0.05 * accel:
            raise ValueError("neural accel floor must not exceed 5% of the session cap")
    return speed, accel


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true",
                    help="COMMAND THE ROBOT. Without this nothing is sent.")
    ap.add_argument("--selftest", action="store_true",
                    help="synthetic puck through the whole chain; no camera, "
                         "no robot")
    ap.add_argument("--check-policy", action="store_true",
                    help="load and warm up the selected policy offline, then exit; no camera or hardware")
    ap.add_argument("--policy", default="builtin:hold",
                    help="heuristic:<name> | builtin:<name> | tdmpc2:<run> "
                         "| tdmpc2:latest | neural:<run-or-checkpoint>. --list shows the names. The "
                         "default sits still on purpose.")
    ap.add_argument("--plan", type=int, default=None,
                    help="tdmpc2 only: MPPI iterations per decision. Default: "
                         "what training used (policy_loader.PLAN_ITERATIONS, "
                         "~6 ms on the GPU under CUDA graphs against the "
                         f"{1000.0 / ACTION_HZ:.0f} ms tick). 0 = the policy "
                         "prior alone (~0.1 ms, CPU) -- a DEVIATION")
    ap.add_argument("--shot-type", default="mix",
                    choices=["none", "left", "right", "straight", "mix", "free", "auto"],
                    help="learned policies: the shot the policy is asked for "
                         "(TD inputs 18:21; neural current request). Default mix = a fresh draw "
                         "each time the puck enters the robot's half, as in "
                         "training; a fixed request is a DEVIATION. neural only: free = no "
                         "request, the network picks the route; auto = free, with an explicit "
                         "request whenever a route's share of the last shots leaves the band "
                         "(airhockey/shot_selector.py). Both are DEVIATIONS for a checkpoint "
                         "not trained with --free-request-share")
    ap.add_argument("--shot-window", type=int, default=None,
                    help="--shot-type auto: completed robot shots the governor looks back over (default 30)")
    ap.add_argument("--shot-floor", type=float, default=None,
                    help="--shot-type auto: a route under this share of the window is requested (default 0.15)")
    ap.add_argument("--shot-ceiling", type=float, default=None,
                    help="--shot-type auto: a route over this share has another requested (default 0.60)")
    ap.add_argument("--shot-min-shots", type=int, default=None,
                    help="--shot-type auto: shots in the window before the band applies (default 9)")
    ap.add_argument("--shot-explore", type=float, default=None,
                    help="--shot-type auto: probability of a uniform explicit request anyway (default 0.15)")
    ap.add_argument("--device", default=None,
                    help="torch device (neural: the GPU when CUDA works, else cpu; "
                         "tdmpc2: cpu for the prior, cuda for planning when available)")
    ap.add_argument("--list", action="store_true",
                    help="print the available policies and exit")
    ap.add_argument("--opponent", action="store_true",
                    help="also track the human's single-dot mallet")
    from tracking_defaults import add_tracking_arguments
    add_tracking_arguments(ap)
    ap.add_argument("--cmd-hz", type=float, default=ACTION_HZ,
                    help="command rate to the Teensy; tracking stays at --fps")
    ap.add_argument("--gentle", action="store_true",
                    help=f"first-live-run preset: {GENTLE_SPEED:.0f} mm/s, "
                         f"{GENTLE_ACCEL:.0f} mm/s^2. USE THIS FOR THE FIRST "
                         "LIVE RUN OF ANY NEW POLICY. An explicit --speed or "
                         "--accel still wins.")
    ap.add_argument("--speed", type=float, default=None,
                    help=f"CEILING on the speed cap a policy may ask for, "
                         f"mm/s (default: checkpoint training cap; legacy/builtin {Caps.speed_max:.0f})")
    ap.add_argument("--accel", type=float, default=None,
                    help=f"CEILING on the accel cap a policy may ask for, "
                         f"mm/s^2 (default: checkpoint training cap; legacy/builtin {Caps.accel_max:.0f})")
    ap.add_argument("--accel-floor", type=float, default=None,
                    help=f"FLOOR on the accel cap a policy may ask for, mm/s^2 "
                         f"(default {Caps.accel_min:.0f}, the sim's). A "
                         "DEVIATION from training: the accel-taxed policies "
                         "idle at ~3000 by choice, on the table as in the sim")
    ap.add_argument("--puck-timeout", type=float,
                    default=DEFAULT_PUCK_TIMEOUT_S,
                    help="seconds without a puck fix before the policy is "
                         "paused and the paddle holds. Not the dropout "
                         "window (see STALE_S); this is for a puck that has "
                         "gone away rather than blinked.")
    ap.add_argument("--ramp", type=float, default=3.0,
                    help="jerk-limit ramp, ms")
    ap.add_argument("--limits-interval", type=float,
                    default=CapCommitter.MIN_INTERVAL_S,
                    help="minimum seconds between LIMITS round trips. Each "
                         "costs ~2-6 ms of the command tick; see CapCommitter.")
    ap.add_argument("--park", choices=("stop", "home"), default="stop",
                    help="on exit: brake in place, or brake and THEN traverse "
                         "to HOME. Both brake first; see _shutdown for why "
                         "the brake cannot be the gentle one.")
    ap.add_argument("--park-speed", type=float, default=500.0,
                    help="--park home only: speed for the traverse, mm/s")
    ap.add_argument("--park-accel", type=float, default=2000.0,
                    help="--park home only: accel for the traverse, mm/s^2. "
                         "NOT used for the brake — a low cap there would "
                         "lengthen the stop, not shorten it.")
    ap.add_argument("--no-enable", action="store_true",
                    help="assume the drives are already energized")
    ap.add_argument("--no-takeup", action="store_true",
                    help="skip the slack take-up before ENABLE (cdpr_master's "
                         "TAKEUP: wind each cable in until its drive feels it)")
    ap.add_argument("--governor", action="store_true",
                    help="trim the caps when the paddle falls behind the "
                         "controller (see FollowGovernor); off by default so "
                         "the caps asked for are the caps run")
    ap.add_argument("--follow-tol", type=float, default=40.0,
                    help="--governor: camera-vs-controller paddle gap, mm, "
                         "above which the caps are cut")
    ap.add_argument("--log-dir", default=str(ROOT / "logs" / "run_policy"),
                    help="session logs go here (a .log of everything printed "
                         "and a .ticks.csv of what the policy saw and did, "
                         "one row per tick). See SessionLog.")
    ap.add_argument("--no-log", action="store_true", help="write no session log")
    args = ap.parse_args()
    if args.shot_type in ("free", "auto") and not args.policy.startswith("neural:"):
        ap.error("--shot-type free / auto apply to neural: policies only")
    if args.no_log:
        args.log_dir = None

    if args.list:
        for n in sorted(BUILTIN_BOTS):
            print(f"  builtin:{n}")
        for n in list_heuristics():
            print(f"  heuristic:{n}")
        print("  tdmpc2:<run>       a checkpoint under runs/ (or tdmpc2:latest)")
        print("  neural:<run-or-checkpoint>   single neural arrival actor (explicit selection)")
        print("  sac:<run>          not implemented — see _load_sac()")
        return 0

    if args.selftest:
        selftest()
        return 0

    args.speed, args.accel = resolve_limits(args)
    if args.check_policy:
        load_policy(args.policy, session_caps(args),
                    args.plan, args.device, args.shot_type, args.cmd_hz,
                    args.puck_timeout, getattr(args, "resolved_checkpoint", None),
                    selector_options(args))
        return 0
    if args.gentle:
        print(f"--gentle: caps held to {args.speed:.0f} mm/s, "
              f"{args.accel:.0f} mm/s^2")

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
