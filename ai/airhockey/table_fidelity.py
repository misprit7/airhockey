"""Named simulator profiles that reproduce what the table did; no hardware I/O.

The sim the neural player trained in was kinder than the table in four
measured ways. Each is an OPT-IN model, off by default, and this module is
the one place that turns a profile name into NeuralTrainingEnv keyword
arguments, so a trainer and every evaluator ask for the same table:

    env = NeuralTrainingEnv(n, **options, **table_fidelity("table-20261029"))

"table-20261029" is the calibration from the 13 table sessions of
runs/teacher-calm-20261018-v4 (2026-10-19, 10-29 and 11-08, standard paddle):

  contact   speed_restitution + paddle_tangential_range. Robot-mallet
            restitution about 0.50 below 3 m/s of closing speed falling to
            0.33 above 9, tangential retention 0.70-0.90, per-contact
            scatter 0.10 (batch_physics.SpeedRestitution). Training used
            0.60-0.95, frictionless.
  lift      mallet_lift. A 6-8 m/s puck passes under a mallet that is
            braking hard, keeping 45-95% of its speed and its heading
            (batch_physics.MalletLift). Off in a quarter of episodes.
            Events are counted in info["lift_events"] /
            info["opponent_lift_events"] per step and cumulatively in
            engine.lift_events[body].
  sensing   table_sensing. The larger centre glare hole, the blind bands at
            both ends, flicker anywhere, and the opponent's mallet hidden
            and reported as the runner reports it (perception.TableSensing).
            The base env's fuzz_p windows are drawn over the episode length
            and never open in a NeuralTrainingEnv, whose base episode does
            not end; these are per-frame hazards instead.
  actuator  command_delay_range + late_command_probability. Commands take
            9-19 ms per episode instead of exactly the 15 ms the decoder
            plans with, and 0.1-2.8% of them land a tick late
            (BatchAirHockeyEnv.enable_command_jitter).

BOTH SEATS. A far side on the robot's body (self-play, the scripted kinds
that drive it) is a copy of the same machine: it shares the episode's contact
and lift parameters, lifts by the same rule, sees the puck through the same
dropouts, loses the agent's mallet in the same spells and gets the same
command latency with its own late ticks. A free body -- the human proxy, the
sniper, the weak goalie -- is not the machine: its mallet keeps
engine.paddle_restitution (and the shared tangential retention), never lifts,
and the human proxy keeps the view it was calibrated on (the legacy tracker
model, on ring columns of its own), because a person watches the table, not
the camera. HumanProxy.ASSUMED_RESTITUTION therefore stays as it is.

EVALUATORS take the profile as `--sim-profile <name>` (profile_options: a
name, or `name:contact,lift` for some of its parts; absent = the historical
sim), record it in their JSON and report LiftTally: pucks that went under each
robot mallet, and the goals that followed within a second.

Profile table-20261118 adds `compliance`: the mallet as a mass on elastic
cables that lags the motion profile and rings (enable_mallet_compliance).
Profile table-20261119 is the same with the compliance calibrated on the
table's rebounds off a block (about twice as soft; see PROFILES).

Profile table-20261119-posts adds `posts`: the goal mouth's ends are the end
rail's corners and a puck has to fit between them (engine.goal_posts). In
every other profile a puck scores whenever its centre is inside the mouth.

Profile table-20261211-posts calibrates the livelier 40 g puck (vs 15 g
quieter puck) with the 240 g mallet (vs 170 g) and fixed drive gains from
sessions 20261211-222923 and 20261211-223049 (cross-checked against
20261209-221028), adding `puck` (rail restitution/tangential, ~2.3x lower
aerodynamic drag, puck/mallet mass) and a stiffer mallet with explicit pure
servo lag. All earlier profiles stay unchanged for the quieter 15 g puck.

NOT modelled: the 220-400 mm strike-and-return position losses,
and the runner's goal watchdog pausing the policy.
"""

from __future__ import annotations

from typing import Any

import numpy as np

PROFILES = {
    "table-20261029": {
        "contact": {"speed_restitution": True, "paddle_tangential_range": (0.70, 0.90)},
        "lift": {"mallet_lift": True},
        "sensing": {"table_sensing": True},
        "actuator": {"command_delay_range": (0.009, 0.019),
                     "late_command_probability": (0.001, 0.028)},
    },
}
# 2026-11-18: the same table plus the mallet as a compliant body on its
# cables (BatchAirHockeyEnv.enable_mallet_compliance). A new name, so every
# number reported under table-20261029 keeps meaning what it meant.
PROFILES["table-20261118"] = dict(PROFILES["table-20261029"], compliance={"mallet_compliance": True})
# 2026-11-19: the compliance CALIBRATED on what the table does after v4.1.2
# blocks a shot of 4 m/s or more (37 min, sessions 2026-11-17 and 11-18): the
# puck leaves the mallet at 1.06 / 1.74 / 2.91 m/s (quartiles) and 34% of the
# rebounds under 2 m/s are recovered. The same model gives 0.55 / 0.90 / 2.00
# and 70% with a rigid mallet, 0.77 / 1.36 / 2.44 and 56% under table-20261118
# (gain 0.5-1.5), and 1.14 / 1.96 / 3.14 and 47% at gain 1.5-3.0. A static
# gain of 2.3 is 18 mm of lag at 100 m/s^2 and 18 Hz. CAVEAT: those sessions
# predate the camera recalibration of 2026-11-18 21:53 (the markers had
# drifted 13-18 mm), so part of this gain stands in for a puck seen in the
# wrong place, and the table as it is now may sit nearer table-20261118.
PROFILES["table-20261119"] = dict(PROFILES["table-20261029"], compliance={"mallet_compliance": {
    "gain": (1.0, 3.5), "frequency_hz": (8.0, 26.0), "damping": (0.02, 0.15)}})
# 2026-11-19: GOAL POSTS. The sim counted a goal whenever the puck's CENTRE
# was inside the 380 mm mouth, i.e. a goal one puck diameter (81 mm, 27%)
# wider than the slot a puck fits through. On the table (puck arrivals at
# either end rail with the defender's mallet away, all logged sessions) a puck
# arriving 149-170 mm from the goal's centre goes in 0.55 times as often as a
# clean one and at 170-190 mm 0.26 times; the corner model here turns a straight
# shot in up to 159 mm and back out beyond. Found because a run paid for goals only
# (v4.4.1) moved its aim out to the edge: shots that fit fell from 69% to
# 55%, the post band rose from 7% to 12% and wide misses from 24% to 34%.
PROFILES["table-20261119-posts"] = dict(PROFILES["table-20261119"], posts={"goal_posts": True})
# 2026-12-11: LIVELIER 40 g PUCK + 240 g MALLET + FIXED MOTOR GAINS.
# Measured apples-to-apples on 20261211-222923 + 20261211-223049 (neural:v4.6.4,
# after 58a3207 restored the standard drive gains; cross-checked on 20261209-221028)
# vs the 13 quieter-puck 2026-10-19/10-29/11-08 sessions with the same extractor:
#
#   puck/rails  40 g puck (vs 15 g quieter puck, 2.67x heavier) scales air drag
#               b ~ 1/m: measured fixed-mu OLS drag_b = 0.0130, fast (v >= 2.5)
#               median 0.0156 (n=625 chunks; old 0.0290 OLS / 0.0334 fast med,
#               TableConfig 0.0348, DR 0.030-0.040). Side-rail bounces (n=217):
#               wall_restitution med 0.829 / mean 0.831 (old 0.806 / 0.801,
#               TableConfig 0.785), wall_tangential med 0.928 (n=124; old 0.908,
#               TableConfig 0.90). End rails (n=5) keep the existing DR.
#   contact     Accel-corrected robot-mallet contacts (n=152, kinematic frame
#               matching BatchPhysicsEngine._collide_paddle): vc [1,3) med 0.453
#               (old 0.507), [3,5) 0.422 (old 0.434), [5,7) 0.361 (old 0.366),
#               MAD scatter 0.095; tangential med 0.747 / mean 0.769 (IQR 0.68-0.89,
#               old 0.799). Slightly lower low-speed kinematic e despite bouncier
#               rails matches the larger mass ratio m_p/m_m = 40/240 (0.167 vs
#               15/170 = 0.088). Closing speeds > 7 m/s had 0 samples, so e_hi
#               stays wide (0.24-0.38, nominal 0.30).
#   compliance  After removing 7.7 ms camera delay, cam_mallet lags ctl_mallet
#               by 6.0-6.5 ms pure servo delay (fast-swing RMS 16.3 -> 5.6 mm,
#               p50 11.8 -> 3.7 mm, p90 26.4 -> 8.5 mm) PLUS ~9-10 mm per
#               100 m/s^2 elastic compliance (f ~ 14-18 Hz, gain ~ 0.7-1.3 ->
#               RMS 4.4-4.7 mm, p50 2.6 mm, p90 6.7-7.1 mm), much stiffer than
#               table-20261119's gain 1.0-3.5.
#   actuator    Host + ack is ~5-12 ms (track 0.6 + policy 1.7 + ack 2.1 + USB;
#               late ticks 0.07%); combined with the explicit 6.5 ms servo delay
#               in compliance, total command-to-physical-mallet latency stays
#               centred on the decoder's 15 ms (8.5 + 6.5 ms) without double-counting.
PROFILES["table-20261211-posts"] = {
    "puck": {"puck_physics": {
        "drag_b_range": (0.011, 0.019),
        "wall_restitution_range": (0.77, 0.89),
        "wall_tangential_range": (0.86, 0.98),
        "puck_mass_range": (0.036, 0.044),
        "paddle_mass": 0.240,
    }},
    "contact": {
        "speed_restitution": {
            "e_lo": (0.38, 0.54),
            "e_hi": (0.24, 0.38),
            "nominal": (0.46, 0.30),
            "scatter": 0.10,
        },
        "paddle_tangential_range": (0.66, 0.88),
    },
    "lift": {"mallet_lift": True},
    "sensing": {"table_sensing": True},
    "actuator": {
        "command_delay_range": (0.005, 0.012),
        "late_command_probability": (0.001, 0.015),
    },
    "compliance": {"mallet_compliance": {
        "delay_s": (0.004, 0.009),
        "gain": (0.6, 1.4),
        "frequency_hz": (12.0, 24.0),
        "damping": (0.05, 0.25),
    }},
    "posts": {"goal_posts": True},
}
DEFAULT_PROFILE = "table-20261029"


def table_fidelity(profile: str = DEFAULT_PROFILE, *, contact: bool = True,
                   lift: bool = True, sensing: bool = True, actuator: bool = True,
                   compliance: bool = True, posts: bool = True, puck: bool = True,
                   **overrides: Any) -> dict[str, Any]:
    """NeuralTrainingEnv keyword arguments for a named table profile.

    contact/lift/sensing/actuator/compliance/posts/puck drop a part of the
    profile (for ablations and for telling the parts' effects apart).
    `overrides` replace individual keyword arguments, e.g.
    mallet_lift={"off_probability": 0.0} for a table whose mallet always can
    lift, or speed_restitution={"scatter": 0.0}; None removes one. sensing
    needs realistic=True (the env's default).
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown table profile {profile!r}; known: {sorted(PROFILES)}")
    parts = PROFILES[profile]
    options: dict[str, Any] = {}
    for name, wanted in (("contact", contact), ("lift", lift),
                         ("sensing", sensing), ("actuator", actuator), ("compliance", compliance),
                         ("posts", posts), ("puck", puck)):
        if wanted and name in parts:
            options.update(parts[name])
    known = {key for part in parts.values() for key in part}
    unknown = set(overrides) - known
    if unknown:
        raise ValueError(f"not table-fidelity arguments: {sorted(unknown)}")
    options.update(overrides)
    return {key: value for key, value in options.items() if value is not None}


PARTS = ("contact", "lift", "sensing", "actuator", "compliance", "posts", "puck")


def profile_options(spec: str | None) -> dict[str, Any]:
    """An evaluator's --sim-profile value -> NeuralTrainingEnv keyword arguments.

    None (the flag absent) is the historical simulator: no arguments. A
    profile name is the whole profile; "name:contact,lift,sensing" keeps only
    the named parts.
    """
    if spec is None:
        return {}
    name, _, wanted = str(spec).partition(":")
    parts = [part for part in wanted.split(",") if part] if wanted else list(PARTS)
    unknown = set(parts) - set(PARTS)
    if unknown:
        raise ValueError(f"not parts of a table profile: {sorted(unknown)}; known: {list(PARTS)}")
    return table_fidelity(name, **{part: part in parts for part in PARTS})


class LiftTally:
    """Evaluator bookkeeping for mallet_lift, from engine truth. Never feeds a player.

    Body 0 is the candidate's seat, 1 the far side's. A goal is "through a
    lifted mallet" when it is scored on a body within WINDOW_S of a puck
    passing under that body's mallet. Call after_step once per env step with
    the goals of that step; with lift off everything stays zero.
    """

    WINDOW_S = 1.0

    def __init__(self, env):
        self.engine = getattr(env, "engine", env)
        self.enabled = self.engine.mallet_lift is not None
        self._seen = self.engine.lift_events.copy()
        self.events = np.zeros_like(self._seen)
        self.since = np.full(self._seen.shape, np.inf)
        self.goals = np.zeros_like(self._seen)

    def after_step(self, conceded, scored=None, dt=0.02):
        new = self.engine.lift_events - self._seen
        self._seen = self.engine.lift_events.copy()
        self.events += new
        self.since = np.where(new > 0, 0.0, self.since + dt)
        self.goals[0] += (np.asarray(conceded) > 0) & (self.since[0] <= self.WINDOW_S)
        if scored is not None:
            self.goals[1] += (np.asarray(scored) > 0) & (self.since[1] <= self.WINDOW_S)
        return new

    def report(self):
        return dict(enabled=bool(self.enabled), window_s=self.WINDOW_S,
                    lift_events=int(self.events[0].sum()), opponent_lift_events=int(self.events[1].sum()),
                    goals_conceded_through_lift=int(self.goals[0].sum()),
                    goals_scored_through_opponent_lift=int(self.goals[1].sum()))
