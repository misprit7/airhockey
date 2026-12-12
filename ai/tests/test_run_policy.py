"""The deployment runner's safety layer, without a camera or a robot.

ai/bin/run_policy.py is the only thing between a policy and the machine, so
what is tested here is not that a good policy produces good motion -- it is
that a BAD one cannot produce a command that would hurt the rig. Every case
below is about the clamp, the cap committer, or the report contract the
policy reads.

Imported by path because ai/bin is not a package (executables live next to
the code they belong to, per the repo layout) and because running the
selftest through subprocess would test the CLI rather than the logic.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "shared"))
import cdpr_geometry as geom  # noqa: E402


def _load():
    path = _ROOT / "ai" / "bin" / "run_policy.py"
    spec = importlib.util.spec_from_file_location("run_policy", path)
    mod = importlib.util.module_from_spec(spec)
    # Registered BEFORE exec: @dataclass resolves annotations by looking the
    # defining module up in sys.modules, and finds None if it is not there.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


rp = _load()


def test_cli_camera_defaults_match_preview_stream_and_startup_measurement(monkeypatch):
    import inspect
    from airhockey.vision_service import VisionService
    from puck_stream import BlobStream
    import track_mallet
    captured = []
    monkeypatch.setattr(sys, 'argv', ['run_policy.py', '--no-log'])
    monkeypatch.setattr(rp, 'run', lambda args: captured.append(args) or 0)
    monkeypatch.setattr(rp.signal, 'signal', lambda *args: None)
    assert rp.main() == 0  # Parse the real CLI, without opening any hardware.
    args = captured[0]
    settings = VisionService().status()['settings']
    for option, key in [('exposure', 'exposure_us'), ('gain', 'gain_db'),
                        ('threshold', 'threshold')]:
        value = getattr(args, option)
        assert value == settings[key]
        assert value == inspect.signature(BlobStream).parameters[option].default
        assert value == inspect.signature(track_mallet.measure).parameters[option].default
    assert args.fps == inspect.signature(BlobStream).parameters['fps'].default

    monkeypatch.setattr(sys, 'argv', ['run_policy.py', '--no-log',
                        '--exposure', '450', '--gain', '6', '--threshold', '170'])
    assert rp.main() == 0
    assert (captured[-1].exposure, captured[-1].gain, captured[-1].threshold) == (450, 6, 170)
    assert VisionService().status()['settings'] == settings  # Overrides stay local.


# ── The end-to-end selftest ─────────────────────────────────────────────


def test_selftest_passes():
    """The whole report -> policy -> clamp -> command chain, every policy."""
    stats = rp.selftest(verbose=False)
    assert {"builtin:hold", "builtin:tracky", "hostile"} <= set(stats)
    # And every real bot, which is the path that actually ships.
    assert {f"heuristic:{n}" for n in rp.list_heuristics()} <= set(stats)
    # "watchdog" is a scenario, not a policy, and carries different keys.
    for label, s in ((k, v) for k, v in stats.items() if k != "watchdog"):
        # 2 s of synthetic play at the control rate, less start-up.
        assert s["commands"] > 0.8 * 2.0 * rp.ACTION_HZ, \
            f"{label}: only {s['commands']} commands"
        # LIMITS must not track the command rate; that is the point of the
        # committer. The hostile bot re-caps every 200 ms at most, so over
        # 2 s that is ~10 LIMITS whatever the tick -- and far fewer than
        # the commands at any rate worth running.
        assert s["limits"] <= 12, \
            f"{label}: {s['limits']} LIMITS in 2 s -- tracking the tick, not time"
        assert s["limits"] < s["commands"] / 4, \
            f"{label}: {s['limits']} LIMITS against {s['commands']} commands"
    assert stats["hostile"]["clamped"] > 0
    assert stats["builtin:hold"]["clamped"] == 0, \
        "a bot sitting at HOME should never need clamping"


# ── Clamp ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("x,y", [
    (geom.WS_MAX_X + 500.0, geom.HOME_Y),
    (geom.WS_MIN_X - 500.0, geom.HOME_Y),
    (geom.HOME_X, geom.WS_MAX_Y + 500.0),
    (geom.HOME_X, geom.WS_MIN_Y - 500.0),
    (1e9, -1e9),
])
def test_clamp_pulls_target_into_workspace(x, y):
    caps = rp.Caps()
    a, flags = rp.clamp_action(rp.Action(x, y, 1000.0, 5000.0), caps)
    assert geom.in_workspace(a.x_mm, a.y_mm)
    assert "workspace" in flags


def test_clamp_leaves_a_legal_target_alone():
    caps = rp.Caps()
    a, flags = rp.clamp_action(
        rp.Action(geom.HOME_X, geom.HOME_Y, 1000.0, 5000.0), caps)
    assert (a.x_mm, a.y_mm) == (geom.HOME_X, geom.HOME_Y)
    assert flags == []


def test_nan_target_is_rejected_not_clamped():
    """min/max propagate NaN, so this is the one input a clamp cannot bound.

    It must fall back to the previous target rather than reaching the wire,
    where the firmware's own comparisons against NaN are all false and would
    let it straight through.
    """
    caps = rp.Caps()
    prev = (geom.HOME_X + 10.0, geom.HOME_Y - 10.0)
    a, flags = rp.clamp_action(
        rp.Action(float("nan"), float("inf"), 1000.0, 5000.0), caps, prev)
    assert (a.x_mm, a.y_mm) == prev
    assert "nonfinite-target" in flags
    assert math.isfinite(a.x_mm) and math.isfinite(a.y_mm)


def test_nan_target_with_no_history_falls_back_to_home():
    caps = rp.Caps()
    a, _ = rp.clamp_action(rp.Action(float("nan"), 0.0, 1e3, 1e3), caps, None)
    assert (a.x_mm, a.y_mm) == (geom.HOME_X, geom.HOME_Y)


@pytest.mark.parametrize("speed,accel", [
    (1e9, 1e9), (-1.0, -1.0), (0.0, 0.0),
    (float("nan"), float("nan")), (float("inf"), float("-inf")),
])
def test_caps_are_bounded_whatever_the_policy_asks(speed, accel):
    caps = rp.Caps()
    a, _ = rp.clamp_action(
        rp.Action(geom.HOME_X, geom.HOME_Y, speed, accel), caps)
    assert caps.speed_min <= a.speed_mm_s <= caps.speed_max
    assert caps.accel_min <= a.accel_mm_s2 <= caps.accel_max


def test_caps_ceiling_is_the_one_the_cli_passed():
    """--speed/--accel lower the ceiling; nothing may exceed them."""
    caps = rp.Caps(speed_max=1200.0, accel_max=3000.0)
    a, flags = rp.clamp_action(
        rp.Action(geom.HOME_X, geom.HOME_Y, 8000.0, 24000.0), caps)
    assert a.speed_mm_s == 1200.0 and a.accel_mm_s2 == 3000.0
    assert "speed" in flags and "accel" in flags


# ── Report contract ─────────────────────────────────────────────────────


def test_history_is_newest_first_and_windowed():
    r = rp.ReportBuilder(history_s=0.100)                # raw is default
    for k in range(100):                       # 0.5 s at 200 Hz
        r.add_puck(k * 0.005, float(k), 2.0 * k)
    hist = r.observation(0.495)[rp.OBS_PUCK]
    ts = [s[2] for s in hist]
    assert ts == sorted(ts, reverse=True)
    assert hist[0][0] == 99.0, "hist[0] must be the newest sample"
    assert ts[0] - ts[-1] <= 0.100 + 1e-9


def test_the_whole_ring_is_handed_over_undecimated():
    """Every fix in the window, at the camera's full rate.

    Subsampling to the simulator's lag set was tried and removed: denser is
    strictly more information, and the decimated shape could not localise a
    real bounce that fell between two lags. See HISTORY_S in run_policy.py.
    """
    r = rp.ReportBuilder()
    for k in range(40):
        r.add_puck(k * 0.005, float(k), 0.0)
    hist = r.observation(0.195)[rp.OBS_PUCK]
    assert len(hist) == 40
    assert (hist[0][0], hist[0][2]) == (39.0, pytest.approx(0.195)), \
        "hist[0] must be the newest real fix"


def test_timestamps_strictly_decrease_across_a_dropout():
    """estimate_velocity divides by segment durations; no zero-length ones,
    and no reordering when the tracker drops frames in the middle."""
    r = rp.ReportBuilder()
    for k in range(60):
        t = k * 0.005
        if 0.10 <= t < 0.16:                   # 60 ms hole
            continue
        r.add_puck(t, float(k), 0.0)
    ts = [s[2] for s in r.observation(0.295)[rp.OBS_PUCK]]
    assert len(ts) == len(set(ts))
    assert all(a > b for a, b in zip(ts, ts[1:])), ts


def test_history_reaches_the_bots_intact():
    from airhockey.heuristics import TrackerReport

    r = rp.ReportBuilder()
    for k in range(60):
        r.add_puck(k * 0.005, 1400.0 - 5.0 * k, 500.0 + 2.0 * k)
    r.add_mallet(0.295, geom.HOME_X, geom.HOME_Y)
    rep = TrackerReport.coerce(r.observation(0.295))
    # The 200 ms window is inclusive at both ends, so t=0.095..0.295 at
    # 5 ms spacing is 41 samples -- the whole ring, nothing subsampled.
    assert len(rep.puck) == 41
    assert rep.puck[0].t_s > rep.puck[-1].t_s


def test_history_expires_on_read_not_only_on_write():
    """A puck that stops being seen must not leave a full-looking history.

    Expiring only when a new sample arrives would keep the last 40 samples
    in the deque for ever, so TrackerReport's "empty history means not
    visible" contract would silently stop holding and a bot would fit a
    velocity across a second-old track as if it were current.
    """
    r = rp.ReportBuilder(history_s=0.200)                # raw is default
    for k in range(40):
        r.add_puck(k * 0.005, float(k), 0.0)
    assert len(r.observation(0.195)[rp.OBS_PUCK]) == 40
    # No further samples; just time passing.
    assert len(r.observation(0.300)[rp.OBS_PUCK]) < 40
    assert r.observation(1.000)[rp.OBS_PUCK] == [], \
        "a long-gone puck must report an EMPTY history, not a stale one"
    # The staleness clock is unaffected — it still says when it was last seen.
    assert r.staleness(1.000)["puck"] == pytest.approx(1.000 - 0.195)


def test_coasted_frames_do_not_enter_the_history():
    """A dropout must leave a GAP, not a synthetic straight line.

    The runner only calls add_puck on a real fix; this pins the consequence
    that makes it matter -- the history's span reflects real observations,
    so a bot fitting a velocity is fitting measurements rather than the
    tracker's own extrapolation.
    """
    r = rp.ReportBuilder(history_s=1.0)                  # raw is default
    for k in range(10):
        r.add_puck(k * 0.005, float(k), 0.0)
    # Last real fix was at k=9, i.e. t=0.045. Now 21 frames pass with no
    # fix and nothing is added.
    t_end = 30 * 0.005
    hist = r.observation(t_end)[rp.OBS_PUCK]
    assert len(hist) == 10
    assert r.staleness(t_end)["puck"] == pytest.approx(t_end - 0.045)


def test_controller_position_beats_the_camera_for_the_own_mallet():
    """The sim hands a policy its own paddle fresh; the table must too.

    The controller's POS has no camera latency and never drops out, and it
    is a POSITION rather than the commanded setpoint.
    """
    r = rp.ReportBuilder()
    r.add_mallet(1.0, 1500.0, 400.0)                # camera
    r.set_controller_mallet(1.0, 1502.0, 401.0)     # controller
    assert r.observation(1.0)[rp.OBS_MALLET] == (1502.0, 401.0)


def test_camera_covers_for_the_controller_when_it_is_stale():
    r = rp.ReportBuilder()
    r.set_controller_mallet(0.0, 1502.0, 401.0)
    r.add_mallet(1.0, 1500.0, 400.0)
    assert r.observation(1.0)[rp.OBS_MALLET] == (1500.0, 400.0)


def test_mallet_disagreement_is_the_only_check_on_the_cable_model():
    """Controller position comes from step counts through the cable model;
    the camera's is measured. A steady gap is the model being wrong."""
    r = rp.ReportBuilder()
    assert r.mallet_disagreement(1.0) is None, "nothing seen yet"
    r.add_mallet(1.0, 1500.0, 400.0)
    assert r.mallet_disagreement(1.0) is None, "only one source"
    r.set_controller_mallet(1.0, 1530.0, 440.0)
    assert r.mallet_disagreement(1.0) == pytest.approx(50.0)
    # Either source going stale withdraws the claim.
    assert r.mallet_disagreement(1.0 + rp.STALE_S + 0.01) is None


def test_stale_own_mallet_falls_back_to_the_last_commanded_target():
    """The robot's mallet goes only where this process sent it.

    So when the camera loses it there is a better answer than "unknown", and
    heuristics.TrackerReport requires a tuple regardless.
    """
    r = rp.ReportBuilder()
    r.add_mallet(0.0, 1500.0, 400.0)
    assert r.observation(0.05)[rp.OBS_MALLET] == (1500.0, 400.0)
    stale = r.observation(0.05 + rp.STALE_S, mallet_fallback=(1600.0, 500.0))
    assert stale[rp.OBS_MALLET] == (1600.0, 500.0)


def test_stale_opponent_goes_none_and_gets_no_fallback():
    """Nothing here controls the human's mallet, so last-known is a guess."""
    r = rp.ReportBuilder()
    r.add_opponent(0.0, 500.0, 600.0)
    assert r.observation(0.05)[rp.OBS_OPPONENT] == (500.0, 600.0)
    assert r.observation(0.05 + rp.STALE_S,
                         mallet_fallback=(1.0, 2.0))[rp.OBS_OPPONENT] is None


def test_never_seen_mallet_is_home_and_infinitely_stale():
    r = rp.ReportBuilder()
    obs = r.observation(1.0)
    assert obs[rp.OBS_MALLET] == (geom.HOME_X, geom.HOME_Y)
    assert obs[rp.OBS_OPPONENT] is None
    assert obs[rp.OBS_PUCK] == []
    assert math.isinf(r.staleness(1.0)["opponent"])


def test_observation_carries_the_clock():
    """A bot's timers must keep running while the puck is invisible."""
    r = rp.ReportBuilder()
    assert r.observation(12.5)[rp.OBS_TIME] == 12.5


def test_observation_is_what_trackerreport_accepts():
    """The dict form and heuristics.TrackerReport.coerce must agree.

    These are written in two files by two people; nothing but this test says
    the keys line up, and the failure mode on the table is a KeyError at
    100 Hz with the drives live.
    """
    from airhockey.heuristics import TrackerReport

    r = rp.ReportBuilder()
    r.add_puck(0.10, 1400.0, 500.0)
    r.add_puck(0.11, 1420.0, 505.0)
    r.add_mallet(0.11, 1600.0, 400.0)
    r.add_opponent(0.11, 500.0, 600.0)
    rep = TrackerReport.coerce(r.observation(0.11))
    assert rep.puck[0].x_mm == 1420.0, "newest sample must be first"
    assert rep.puck[0].t_s == 0.11
    assert rep.mallet == (1600.0, 400.0)
    assert rep.opponent == (500.0, 600.0)
    assert rep.t_s == 0.11


# ── Cap committer ───────────────────────────────────────────────────────


def test_first_commit_always_goes_out():
    """The Teensy holds whatever the last session left; do not inherit it."""
    c = rp.CapCommitter(client=None)
    assert c.maybe_commit(0.0, 4000.0, 12000.0) is True
    assert (c.speed, c.accel) == (4000.0, 12000.0)


def test_commit_is_rate_limited_even_when_the_caps_swing():
    c = rp.CapCommitter(client=None, min_interval_s=0.2)
    c.maybe_commit(0.0, 1000.0, 4000.0)
    # 100 Hz of wildly different requests inside one interval: none go out.
    for k in range(1, 20):
        assert c.maybe_commit(k * 0.01, 8000.0, 24000.0) is False
    assert c.n_commits == 1
    assert c.maybe_commit(0.25, 8000.0, 24000.0) is True


def test_small_changes_are_suppressed_even_when_due():
    c = rp.CapCommitter(client=None, min_interval_s=0.2)
    c.maybe_commit(0.0, 4000.0, 12000.0)
    # Under both the relative and the absolute threshold.
    assert c.maybe_commit(10.0, 4100.0, 12200.0) is False
    # Over the relative threshold on speed alone.
    assert c.maybe_commit(20.0, 4800.0, 12200.0) is True


def test_committer_pushes_limits_to_the_client():
    calls = []

    class FakeClient:
        def set_limits(self, s, a):
            calls.append((s, a))

    c = rp.CapCommitter(client=FakeClient())
    c.maybe_commit(0.0, 3000.0, 9000.0)
    c.maybe_commit(0.01, 8000.0, 24000.0)      # too soon
    c.maybe_commit(1.0, 8000.0, 24000.0)
    assert calls == [(3000.0, 9000.0), (8000.0, 24000.0)]


# ── Policy loading and the plan step ────────────────────────────────────


def test_builtin_policies_load_and_return_four_numbers():
    caps = rp.Caps()
    for name in rp.BUILTIN_BOTS:
        pol = rp.load_policy(f"builtin:{name}", caps)
        out = pol({rp.OBS_PUCK: [], rp.OBS_MALLET: None,
                   rp.OBS_OPPONENT: None})
        assert len(out) == 4 and all(math.isfinite(v) for v in out)


def test_every_heuristic_bot_loads_and_returns_a_command():
    from airhockey.heuristics import Command

    caps = rp.Caps()
    names = rp.list_heuristics()
    assert names, "heuristics.BOTS is empty"
    for name in names:
        bot = rp.load_policy(f"heuristic:{name}", caps)
        r = rp.ReportBuilder()
        r.add_puck(0.10, 1400.0, 500.0)
        r.add_puck(0.11, 1420.0, 505.0)
        r.add_mallet(0.11, geom.HOME_X, geom.HOME_Y)
        out = bot(r.observation(0.11))
        assert isinstance(out, Command), f"{name} returned {out!r}"


def test_unknown_heuristic_name_is_rejected():
    with pytest.raises(SystemExit, match="unknown bot"):
        rp.load_policy("heuristic:nosuchbot", rp.Caps())


def test_bot_config_carries_the_cap_ceiling_down_to_the_bot():
    """--speed/--accel must reach the bot's PLANNER, not just the clamp.

    A bot that plans a 12000 mm/s strike and has it cut to 1200 afterwards
    arrives late and its own timing model cannot tell it why.
    """
    cfg = rp._bot_config(rp.Caps(speed_max=1200.0, accel_max=3000.0))
    for field in ("max_speed_mm_s", "idle_speed_mm_s", "strike_speed_mm_s"):
        assert getattr(cfg, field) <= 1200.0, field
    for field in ("max_accel_mm_s2", "idle_accel_mm_s2", "strike_accel_mm_s2"):
        assert getattr(cfg, field) <= 3000.0, field
    # Geometry must be left alone -- it comes from shared/cdpr_geometry.py.
    assert cfg.ws_min_x == geom.WS_MIN_X and cfg.ws_max_x == geom.WS_MAX_X


def test_a_real_bot_never_asks_for_more_than_the_ceiling():
    """With the ceiling pushed down, nothing should need clamping at all."""
    caps = rp.Caps(speed_max=1500.0, accel_max=4000.0)
    for name in rp.list_heuristics():
        bot = rp.load_policy(f"heuristic:{name}", caps)
        r = rp.ReportBuilder()
        for k in range(20):
            r.add_puck(k * 0.005, 1400.0 - 8.0 * k, 500.0 + 3.0 * k)
        r.add_mallet(0.1, geom.HOME_X, geom.HOME_Y)
        _a, flags = rp.plan(bot, r, 0.1, caps, None)
        assert "speed" not in flags and "accel" not in flags, \
            f"{name} exceeded the ceiling it was configured with: {flags}"


def test_plan_unwraps_a_command_object():
    from airhockey.heuristics import Command

    r = rp.ReportBuilder()
    a, _ = rp.plan(lambda obs: Command(geom.HOME_X, geom.HOME_Y, 900.0,
                                       3000.0),
                   r, 0.0, rp.Caps(), None)
    assert (a.x_mm, a.y_mm, a.speed_mm_s, a.accel_mm_s2) == \
        (geom.HOME_X, geom.HOME_Y, 900.0, 3000.0)


def test_sac_policy_is_an_explicit_stub():
    with pytest.raises(NotImplementedError, match="sac:"):
        rp.load_policy("sac:some_run", rp.Caps())


def test_unknown_policy_kind_is_rejected():
    with pytest.raises(SystemExit):
        rp.load_policy("magic:thing", rp.Caps())


def test_plan_rejects_a_policy_that_returns_the_wrong_shape():
    r = rp.ReportBuilder()
    with pytest.raises(TypeError, match="4-tuple"):
        rp.plan(lambda obs: (1.0, 2.0), r, 0.0, rp.Caps(), None)


def test_plan_output_is_always_commandable():
    """Whatever a policy returns, plan() hands back something safe to send."""
    r = rp.ReportBuilder()
    r.add_puck(0.0, 1500.0, 400.0)
    caps = rp.Caps()
    for out in [(1e9, 1e9, 1e9, 1e9),
                (float("nan"), float("nan"), 0.0, -5.0),
                (geom.HOME_X, geom.HOME_Y, 500.0, 2000.0)]:
        a, _ = rp.plan(lambda obs, o=out: o, r, 0.0, caps, None)
        assert geom.in_workspace(a.x_mm, a.y_mm)
        assert caps.speed_min <= a.speed_mm_s <= caps.speed_max
        assert caps.accel_min <= a.accel_mm_s2 <= caps.accel_max


# ── Puck-loss watchdog ──────────────────────────────────────────────────


def test_watchdog_trips_only_after_the_timeout():
    w = rp.PuckWatchdog(timeout_s=2.0)
    assert w.update(0.5) is None and not w.blind
    assert w.update(1.99) is None and not w.blind
    msg = w.update(2.01)
    assert msg is not None and "HOLDING" in msg
    assert w.blind and w.n_trips == 1


def test_watchdog_message_is_once_per_transition_not_once_per_tick():
    """At 100 Hz a per-tick warning is 6000 lines a minute."""
    w = rp.PuckWatchdog(timeout_s=1.0)
    assert w.update(2.0) is not None
    for _ in range(500):
        assert w.update(5.0) is None
    assert w.n_trips == 1


def test_watchdog_recovers_and_can_trip_again():
    w = rp.PuckWatchdog(timeout_s=1.0)
    w.update(2.0)
    for k in range(12):
        w.observe(k * .01, 1400, 500)
    msg = w.update(0.0)
    assert msg is not None and "reacquired" in msg
    assert not w.blind
    w.update(2.0)
    assert w.blind and w.n_trips == 2


def test_watchdog_trips_when_the_puck_has_never_been_seen():
    """staleness is inf before the first fix.

    A session that starts with no puck in frame must hold, not drive to
    whatever the bot opens with.
    """
    w = rp.PuckWatchdog(timeout_s=2.0)
    msg = w.update(float("inf"))
    assert w.blind and msg is not None and "never seen" in msg


def test_watchdog_freezes_commands_in_the_selftest():
    """The end-to-end scenario: cut the puck feed, commands must not move."""
    stats = rp.selftest(verbose=False)["watchdog"]
    assert stats["trips"] == 1
    # Half a second of holding, in ticks at the control rate.
    assert stats["held_ticks"] > 0.5 * rp.ACTION_HZ, \
        f"only {stats['held_ticks']} held ticks — the blind window was too short"
    assert stats["resumed_targets"] > 1, "never resumed after reacquisition"


def test_report_staleness_is_what_drives_the_watchdog():
    """The wiring: the loop feeds `t - report.t_puck` in, so pin that path."""
    r = rp.ReportBuilder()
    w = rp.PuckWatchdog(timeout_s=2.0)
    assert math.isinf(r.staleness(0.0)["puck"])
    assert w.update(r.staleness(0.0)["puck"]) is not None   # never seen
    r.add_puck(10.0, 1400.0, 500.0)
    for k in range(12):
        w.observe(9.89 + k * .01, 1400, 500)
    assert w.update(r.staleness(10.0)["puck"]) is not None  # stable reacquisition
    assert w.update(r.staleness(13.0)["puck"]) is not None  # gone again
    assert w.blind


@pytest.mark.parametrize("end,direction", [(geom.RAIL_MIN_X, -1), (geom.RAIL_MAX_X, 1)])
def test_seen_goal_pauses_even_when_puck_remains_visible(end, direction):
    w = rp.PuckWatchdog(.5)
    w.observe(0, end + direction * 10, 480)
    assert "goal" in w.update(0)
    for k in range(1, 100):
        w.observe(k * .01, end + direction * 10, 480)
        assert w.update(0) is None
    assert w.blind and w.n_trips == 1
    # A single false in-table fix must not restart the policy.
    w.observe(1, 1400, 500)
    assert w.update(0) is None and w.blind
    # Nor may repeated decision ticks turn that one fix into a stable track.
    for _ in range(20):
        assert w.update(0) is None and w.blind
    messages = []
    for k in range(12):
        w.observe(1.2 + .01 * k, 1400 - k, 500)
        messages.append(w.update(0))
    assert sum(m is not None for m in messages) == 1 and not w.blind


@pytest.mark.parametrize("end,direction", [(geom.RAIL_MIN_X, -1), (geom.RAIL_MAX_X, 1)])
def test_missing_puck_on_goal_trajectory_pauses_early(end, direction):
    w = rp.PuckWatchdog(.5)
    for k in range(7):
        w.observe(k * .005, end - direction * (110 - k * 10), 480)
        assert w.update(0) is None
    assert w.update(.04) is None
    assert "goal" in w.update(.065)
    assert w.blind


@pytest.mark.parametrize("x,y,vx,vy", [
    (1000, 480, 1000, 0),       # normal center blind spot
    (1950, 200, 1000, 0),      # headed into solid end wall
    (1950, 480, -1000, 0),     # moving away from goal
    (1950, 900, 1000, 200),     # side/end corner
])
def test_non_goal_dropouts_keep_configured_timeout(x, y, vx, vy):
    w = rp.PuckWatchdog(.5)
    for k in range(7):
        t = k * .005
        w.observe(t, x + vx * t, y + vy * t)
    assert w.update(.15) is None and not w.blind
    assert w.update(.51) is not None and w.blind


def test_reacquisition_requires_uninterrupted_fixes():
    w = rp.PuckWatchdog(.5)
    w.update(math.inf)
    for t in [0, .03, .06, .2, .23, .26, .4, .43, .46]:
        w.observe(t, 1400, 500)
        assert w.update(0) is None and w.blind


def test_puck_hold_uses_fresh_current_position_and_rejects_stale_fallback():
    r = rp.ReportBuilder()
    r.set_controller_mallet(1, 1600, 400)
    r.add_mallet(1, 1700, 500)
    assert rp.puck_hold_target(r, 1) == (1600, 400)
    r.add_mallet(2, 1650, 450)
    assert rp.puck_hold_target(r, 2) == (1650, 450)
    with pytest.raises(RuntimeError, match="no fresh paddle"):
        rp.puck_hold_target(r, 3)


def test_idle_return_waits_one_second_and_a_settled_brake():
    r = rp.ReportBuilder()
    r.add_puck(0, 1500, 450)
    r.set_controller_mallet(.5, 1600, 400, velocity=(2000, 0))
    idle = rp.PuckIdleReturn()
    assert idle.update(r, .5) == (1600, 400)
    r.set_controller_mallet(.99, 1610, 400, velocity=(0, 0))
    assert idle.update(r, .99) == (1600, 400)
    r.set_controller_mallet(1, 1610, 400, velocity=(200, 0))
    assert idle.update(r, 1) == (1600, 400)  # cannot lower braking authority yet
    r.set_controller_mallet(1.1, 1610, 400, velocity=(0, 0))
    assert idle.update(r, 1.1) == (geom.HOME_X, geom.HOME_Y)
    assert idle.returning
    r.set_controller_mallet(1.2, 1615, 420, velocity=(100, 300))
    assert idle.update(r, 1.2) == (geom.HOME_X, geom.HOME_Y)  # stays latched in transit
    with pytest.raises(RuntimeError, match='stale'):
        idle.update(r, 1.4)


def test_idle_return_never_seen_puck_waits_from_startup():
    r, idle = rp.ReportBuilder(), rp.PuckIdleReturn()
    for t in (100., 100.99):
        r.set_controller_mallet(t, 1600, 400, velocity=(0, 0))
        assert idle.update(r, t) == (1600, 400)
    r.set_controller_mallet(101., 1600, 400, velocity=(0, 0))
    assert idle.update(r, 101.) == (geom.HOME_X, geom.HOME_Y)


def test_idle_return_requires_current_controller_velocity():
    r, idle = rp.ReportBuilder(), rp.PuckIdleReturn()
    r.add_puck(0, 1500, 450)
    r.add_mallet(.5, 1600, 400)
    assert idle.update(r, .5) == (1600, 400)
    r.add_mallet(3, 1600, 400)
    r.set_controller_mallet(3, 1600, 400, age_s=.2, velocity=(0, 0))
    assert idle.update(r, 3) == (1600, 400)
    r.set_controller_mallet(3.1, 1600, 400, velocity=None)
    assert idle.update(r, 3.1) == (1600, 400)
    assert not idle.returning


def test_resume_can_restore_caps_without_rate_limit_delay():
    c = rp.CapCommitter()
    c.maybe_commit(2, 500, 2000)
    assert c.maybe_commit(2.01, 12000, 60000, force=True)
    assert (c.speed, c.accel) == (12000, 60000)


def test_watchdog_fast_reacquire_on_tracking_loss_vs_goal():
    # After a mid-game tracking_loss, a stationary/slow puck reacquires in 10 ms.
    w = rp.PuckWatchdog(0.5)
    w.observe(0.0, 1000.0, 480.0)
    assert w.update(0.6) is not None and w.blind and w.reason == "tracking_loss"
    w.observe(1.000, 1200.0, 480.0)
    assert w.update(0.0) is None and w.blind
    w.observe(1.005, 1200.0, 480.0)
    assert w.update(0.0) is None and w.blind
    w.observe(1.010, 1200.0, 480.0)
    assert w.update(0.0) is not None and not w.blind

    # A fast incoming shot (vx > 2000 mm/s, 200 <= x <= 1800) reacquires immediately
    # once two frames establish velocity (5 ms at 200 Hz, 0 extra wait).
    assert w.update(0.6) is not None and w.blind and w.reason == "tracking_loss"
    w.observe(2.000, 1200.0, 480.0)
    assert w.update(0.0) is None and w.blind
    w.observe(2.005, 1235.0, 480.0)  # vx = 7000 mm/s toward robot
    assert w.update(0.0) is not None and not w.blind

    # A puck moving AWAY from the robot does NOT get immediate 0 ms reacquire.
    assert w.update(0.6) is not None and w.blind and w.reason == "tracking_loss"
    w.observe(3.000, 1200.0, 480.0)
    w.observe(3.005, 1165.0, 480.0)  # vx = -7000 mm/s away from robot
    assert w.update(0.0) is None and w.blind
    w.observe(3.010, 1130.0, 480.0)
    assert w.update(0.0) is not None and not w.blind

    # A goal trip still requires the full 100 ms even on a fast incoming track.
    w_goal = rp.PuckWatchdog(0.5)
    w_goal.observe(0.0, geom.RAIL_MAX_X + 10.0, 480.0)
    assert "goal" in w_goal.update(0.0) and w_goal.reason == "goal"
    for k in range(10):  # 45 ms of fast incoming fixes
        w_goal.observe(1.0 + k * 0.005, 1000.0 + k * 30.0, 480.0)
        assert w_goal.update(0.0) is None and w_goal.blind
    for k in range(10, 22):  # crosses 100 ms at k=20
        w_goal.observe(1.0 + k * 0.005, 1300.0 + (k - 10) * 10.0, 480.0)
        if w_goal.update(0.0) is not None:
            break
    assert not w_goal.blind


def test_idle_return_guards_goal_crease_for_center_blind_spot_loss():
    assert geom.in_workspace(*rp.CENTER_BLIND_GUARD_TARGET)

    # Center blind-spot tracking_loss -> guards goal crease at (1840, HOME_Y), 2000/8000.
    r = rp.ReportBuilder()
    r.add_puck(0.0, 1000.0, 480.0)
    r.set_controller_mallet(0.5, 1600.0, 400.0, velocity=(0.0, 0.0))
    idle = rp.PuckIdleReturn()
    assert idle.update(r, 0.5, reason="tracking_loss") == (1600.0, 400.0)
    assert idle.center_blind
    r.set_controller_mallet(1.1, 1600.0, 400.0, velocity=(0.0, 0.0))
    assert idle.update(r, 1.1, reason="tracking_loss") == (1840.0, geom.HOME_Y)
    assert idle.returning
    assert idle.return_caps(rp.Caps()) == (2000.0, 8000.0)
    assert idle.return_caps(rp.Caps(speed_max=500.0, accel_max=2000.0)) == (500.0, 2000.0)

    # Goal reason stays unchanged (HOME at 500/2000), even if last_puck were near center.
    idle_goal = rp.PuckIdleReturn()
    idle_goal.update(r, 0.5, reason="goal")
    assert not idle_goal.center_blind
    assert idle_goal.update(r, 1.1, reason="goal") == (geom.HOME_X, geom.HOME_Y)
    assert idle_goal.return_caps(rp.Caps()) == (500.0, 2000.0)

    # Non-center tracking loss stays unchanged (HOME at 500/2000).
    r2 = rp.ReportBuilder()
    r2.add_puck(0.0, 1500.0, 480.0)
    r2.set_controller_mallet(0.5, 1600.0, 400.0, velocity=(0.0, 0.0))
    idle_non = rp.PuckIdleReturn()
    idle_non.update(r2, 0.5, reason="tracking_loss")
    assert not idle_non.center_blind
    r2.set_controller_mallet(1.1, 1600.0, 400.0, velocity=(0.0, 0.0))
    assert idle_non.update(r2, 1.1, reason="tracking_loss") == (geom.HOME_X, geom.HOME_Y)
    assert idle_non.return_caps(rp.Caps()) == (500.0, 2000.0)


# ── --gentle preset ─────────────────────────────────────────────────────


def _limits_args(gentle=False, speed=None, accel=None):
    import argparse
    return argparse.Namespace(gentle=gentle, speed=speed, accel=accel)


def test_gentle_sets_the_documented_first_run_caps():
    assert rp.resolve_limits(_limits_args(gentle=True)) == \
        (rp.GENTLE_SPEED, rp.GENTLE_ACCEL)
    assert (rp.GENTLE_SPEED, rp.GENTLE_ACCEL) == (500.0, 2000.0)


def test_without_gentle_the_normal_ceilings_apply():
    assert rp.resolve_limits(_limits_args()) == \
        (rp.Caps.speed_max, rp.Caps.accel_max)


@pytest.mark.parametrize("gentle,speed,accel,expected", [
    (False, None, None, (12000.0, 60000.0)),
    (True, None, None, (500.0, 2000.0)),
    (False, 8000.0, 30000.0, (8000.0, 30000.0)),
    (True, None, 30000.0, (500.0, 30000.0)),
])
def test_checkpoint_limits_and_overrides(tmp_path, monkeypatch, gentle, speed, accel, expected):
    from airhockey import policy_loader

    (tmp_path / "run.json").write_text('{"agent_accel_range": [60, 60]}')
    checkpoint = tmp_path / "agent.pt"
    monkeypatch.setattr(policy_loader, "resolve_checkpoint", lambda name: checkpoint)
    args = _limits_args(gentle=gentle, speed=speed, accel=accel)
    args.policy = "tdmpc2:latest"
    assert rp.resolve_limits(args) == expected
    assert args.resolved_checkpoint == str(checkpoint)
    # Loading must retain this checkpoint even if latest changes meanwhile.
    monkeypatch.setattr(policy_loader, "resolve_checkpoint", lambda name: pytest.fail("resolved twice"))
    received = []
    monkeypatch.setattr(rp, "_load_tdmpc2", lambda *a: received.append(a[-1]))
    rp.load_policy(args.policy, rp.Caps(), ckpt=args.resolved_checkpoint)
    assert received == [str(checkpoint)]


def test_alignment_uses_checkpoint_acceleration(tmp_path):
    from types import SimpleNamespace

    (tmp_path / "run.json").write_text('{"horizon": 8, "agent_accel_range": [60, 60]}')
    policy = SimpleNamespace(ckpt=tmp_path / "agent.pt",
                             agent=SimpleNamespace(cfg=SimpleNamespace(horizon=8)))
    for accel in (40000.0, 60000.0, 70000.0):
        report = rp.alignment_report(policy, rp.Caps(accel_max=accel), 6, "mix", 50)
        row = next(r for r in report.splitlines() if "accel cap" in r)
        assert "trained: 60000 mm/s^2" in row
        assert ("DEVIATION" in row) == (accel != 60000.0)


def test_an_explicit_flag_beats_gentle():
    """Otherwise --gentle would silently override a number the user typed."""
    assert rp.resolve_limits(_limits_args(gentle=True, speed=300.0)) == \
        (300.0, rp.GENTLE_ACCEL)
    assert rp.resolve_limits(_limits_args(gentle=True, accel=1000.0)) == \
        (rp.GENTLE_SPEED, 1000.0)
    assert rp.resolve_limits(
        _limits_args(gentle=True, speed=300.0, accel=1000.0)) == (300.0, 1000.0)


def test_gentle_caps_actually_bind_a_real_bot():
    caps = rp.Caps(speed_max=rp.GENTLE_SPEED, accel_max=rp.GENTLE_ACCEL)
    for name in rp.list_heuristics():
        bot = rp.load_policy(f"heuristic:{name}", caps)
        r = rp.ReportBuilder()
        for k in range(20):
            r.add_puck(k * 0.005, 1400.0 - 8.0 * k, 500.0 + 3.0 * k)
        r.add_mallet(0.1, geom.HOME_X, geom.HOME_Y)
        a, _ = rp.plan(bot, r, 0.1, caps, None)
        assert a.speed_mm_s <= rp.GENTLE_SPEED
        assert a.accel_mm_s2 <= rp.GENTLE_ACCEL


# ── Lag monitor ─────────────────────────────────────────────────────────


def test_lag_is_zero_when_the_loop_keeps_up():
    m = rp.LagMonitor()
    for k in range(200):
        m.update(1000.0 + k * 0.005, 77.0 + k * 0.005)   # unrelated epochs
    assert abs(m.lag) < 1e-9
    assert m.warn_once() is None


def test_lag_grows_and_warns_once_when_frames_queue():
    """Wall time advancing faster than camera time IS the backlog."""
    m = rp.LagMonitor()
    for k in range(200):
        m.update(k * 0.005, k * 0.006)      # 20% too slow
    # less the 100 ppm of that second the reference may follow as clock drift
    assert m.lag == pytest.approx(199 * 0.001, abs=2e-4)
    assert m.peak == pytest.approx(m.lag)
    msg = m.warn_once()
    assert msg is not None and "behind the camera" in msg
    assert m.warn_once() is None, "the warning must not repeat every frame"


def test_lag_does_not_grow_with_clock_drift():
    """The camera's clock runs 7-9 ppm off the PC's. With the offset fixed
    at the first frame an hour of play read 30 ms behind with the loop
    keeping up, past the warning and the camera-mallet trust line."""
    m = rp.LagMonitor()
    for k in range(0, 3600 * 200, 40):                  # an hour, every 40th frame
        t = k * 0.005
        m.update(t, 500.0 + t * (1 + 9e-6))
    assert m.lag < 0.0005
    assert m.peak < 0.0005
    assert m.warn_once() is None


def test_lag_still_shows_a_backlog_on_top_of_the_drift():
    m = rp.LagMonitor()
    for k in range(60 * 200):                           # a minute keeping up
        t = k * 0.005
        m.update(t, t * (1 + 9e-6))
    for k in range(60 * 200, 60 * 200 + 200):           # then a second 40 ms behind
        t = k * 0.005
        m.update(t, t * (1 + 9e-6) + 0.040)
    assert m.lag == pytest.approx(0.040, abs=0.0005)
    assert m.warn_once() is not None


def test_a_late_first_frame_does_not_set_the_reference():
    """The reference comes down to the fastest delivery seen: a start-up
    stall on frame one used to make the whole session read negative."""
    m = rp.LagMonitor()
    m.update(0.0, 0.006)                                # first frame 6 ms late
    for k in range(1, 200):
        m.update(k * 0.005, k * 0.005)
    assert m.lag == pytest.approx(0.0, abs=1e-6)
    m.update(1.0, 1.010)
    assert m.lag == pytest.approx(0.010, abs=1e-4)


def test_lag_stays_quiet_below_the_threshold():
    m = rp.LagMonitor()
    m.update(0.0, 0.0)
    m.update(0.100, 0.100 + rp.LagMonitor.WARN_S * 0.9)
    assert m.warn_once() is None


# ── Shutdown ────────────────────────────────────────────────────────────


class _FakeClient:
    """Records the command sequence a shutdown produces."""

    def __init__(self, pos=(1600.0, 400.0)):
        self.pos = pos
        self.calls: list[tuple] = []

    def get_position(self):
        return self.pos[0], self.pos[1], 0.0, 0.0

    def get_position_sample(self):
        return (*self.get_position(), 0.0)

    def get_workspace(self):
        return (1200., 1937.5, 61.4, 904.5)

    def set_limits(self, s, a):
        self.calls.append(("LIMITS", s, a))

    def command_position(self, x, y, v):
        self.calls.append(("CMD", x, y, v))

    def close(self):
        self.calls.append(("CLOSE",))


def _park_args(park="stop"):
    import argparse
    return argparse.Namespace(park=park, park_speed=500.0, park_accel=2000.0)


@pytest.fixture
def _nosleep(monkeypatch):
    monkeypatch.setattr(rp.time, "sleep", lambda _s: None)


def test_shutdown_brakes_without_softening_the_accel_cap(_nosleep):
    """Stopping distance is v^2/2a, so a low accel cap LENGTHENS the stop.

    From 8000 mm/s, braking at 24000 mm/s^2 takes 1.3 m; at the 2000 mm/s^2
    park cap it would take 16 m — eight table lengths. A shutdown that set
    soft limits before commanding the stop would be the one that drove the
    paddle into the rail, so there must be no LIMITS before the brake.
    """
    c = _FakeClient(pos=(1600.0, 400.0))
    rp._shutdown(c, _park_args("stop"), prev=(1700.0, 500.0))
    assert c.calls[0] == ("CMD", 1600.0, 400.0, 0.0), \
        "the brake must command the CURRENT position at the existing caps"
    assert not any(k[0] == "LIMITS" for k in c.calls), \
        "no LIMITS may precede the brake"
    assert c.calls[-1] == ("CLOSE",)


def test_shutdown_brakes_at_where_it_is_not_where_it_was_going(_nosleep):
    """Commanding the last TARGET would let it carry on there instead."""
    c = _FakeClient(pos=(1600.0, 400.0))
    rp._shutdown(c, _park_args("stop"), prev=(1400.0, 700.0))
    assert c.calls[0][1:3] == (1600.0, 400.0)


def test_shutdown_park_home_brakes_first_then_traverses(_nosleep):
    """The soft caps apply to the traverse, which starts from rest."""
    c = _FakeClient(pos=(1600.0, 400.0))
    rp._shutdown(c, _park_args("home"), prev=None)
    kinds = [k[0] for k in c.calls]
    assert kinds == ["CMD", "LIMITS", "CMD", "CLOSE"]
    assert c.calls[0] == ("CMD", 1600.0, 400.0, 0.0)
    assert c.calls[1] == ("LIMITS", 500.0, 2000.0)
    assert c.calls[2] == ("CMD", geom.HOME_X, geom.HOME_Y, 500.0)


def test_shutdown_falls_back_to_the_last_target_if_pos_fails(_nosleep):
    class NoPos(_FakeClient):
        def get_position(self):
            raise ConnectionError("master went away")

    c = NoPos()
    rp._shutdown(c, _park_args("stop"), prev=(1400.0, 700.0))
    assert c.calls[0] == ("CMD", 1400.0, 700.0, 0.0)


def test_shutdown_is_a_noop_in_dry_run():
    """No client means nothing to shut down, and no exception either."""
    rp._shutdown(None, _park_args("stop"), prev=None)


# ── The loop itself ─────────────────────────────────────────────────────


def _install_fake_camera(monkeypatch, blank_from_s=None, duration_s=2.0, puck_path=None):
    """Replace BlobStream with a synthetic one and return its class.

    Blobs are synthesised in PIXELS by projecting a puck and the robot
    mallet through the REAL calibrated pose, so the trackers downstream do
    exactly the work they do on the table — only the Spinnaker device is
    fake. `blank_from_s` stops emitting the puck's corners from that time
    on, which is what a puck knocked off the table looks like.
    """
    from airhockey import camera_handoff
    monkeypatch.setattr(camera_handoff, "release_preview_camera", lambda: False)
    cv2 = pytest.importorskip("cv2")
    if not (_ROOT / "vision" / "calib" / "extrinsics.npz").exists():
        pytest.skip("no camera calibration in vision/calib")

    import numpy as np

    sys.path.insert(0, str(_ROOT / "vision" / "bin"))
    puck_stream = pytest.importorskip("puck_stream")
    tr = puck_stream.PuckTracker()

    def project(points_mm, z):
        obj = np.array([[p[0], p[1], z] for p in points_mm], float)
        px, _ = cv2.projectPoints(obj, tr.rvec, tr.tvec, tr.K, tr.dist)
        return px.reshape(-1, 2)

    r = geom.PUCK_MARKER_R_MM
    ar = geom.ARM_MARKER_R_MM

    class FakeStream:
        """Yields the same blob tuples BlobStream does: (seq, t_s, blobs)."""

        width, height = 1440, 1080
        closed = False

        def __init__(self, **_kw):
            pass

        def __iter__(self):
            for k in range(int(duration_s * 200)):
                t = k * 0.005
                arms = [(1600.0 + ar * math.cos(a), 400.0 + ar * math.sin(a))
                        for a in (3 * math.pi / 4, 5 * math.pi / 4)]
                groups = [project([(1600.0, 400.0)], 65.0),
                          project(arms, 33.0)]
                puck_xy = (puck_path(t) if puck_path is not None else
                           (1400.0 - 300.0 * t, 500.0 + 200.0 * t))
                if (blank_from_s is None or t < blank_from_s) and puck_xy is not None:
                    px, py = puck_xy
                    a = 0.3 + np.arange(4) * (math.pi / 2)
                    groups.insert(0, project(
                        [(px + r * math.cos(v), py + r * math.sin(v))
                         for v in a], geom.PUCK_MARKER_Z_MM))
                pts = np.vstack(groups)
                yield k, t, np.hstack([pts, np.full((len(pts), 1), 30.0)])

        def close(self):
            FakeStream.closed = True

    monkeypatch.setattr(puck_stream, "BlobStream", FakeStream)
    return FakeStream


def _loop_args(**over):
    import argparse
    base = dict(
        live=False, policy="heuristic:goalie", opponent=False, gentle=False,
        fps=200.0, exposure=300.0, gain=12.0, threshold=90, cmd_hz=100.0,
        speed=8000.0, accel=24000.0, ramp=3.0,
        puck_timeout=rp.DEFAULT_PUCK_TIMEOUT_S,
        limits_interval=rp.CapCommitter.MIN_INTERVAL_S,
        park="stop", park_speed=500.0, park_accel=2000.0, no_enable=False)
    base.update(over)
    return argparse.Namespace(**base)


def test_failed_camera_handoff_prevents_measurement_and_hardware_access(monkeypatch):
    from airhockey import camera_handoff, hardware
    _install_fake_camera(monkeypatch)
    import track_mallet

    def failed_handoff():
        raise RuntimeError("preview did not release camera")

    def forbidden(*args, **kwargs):
        pytest.fail("camera or hardware accessed before confirmed handoff")

    monkeypatch.setattr(camera_handoff, "release_preview_camera", failed_handoff)
    monkeypatch.setattr(track_mallet, "measure", forbidden)
    monkeypatch.setattr(hardware, "CDPRClient", forbidden)
    with pytest.raises(SystemExit, match="camera handoff failed"):
        rp.run(_loop_args(live=True))


def test_dry_run_loop_executes_end_to_end(monkeypatch, capsys):
    """run() with a FAKE camera and no robot.

    Everything else in this file tests a piece; this runs the actual loop —
    real PuckTracker, real MalletTracker, real camera pose, real bot, real
    clamp. Skipped where the vision stack is not installed: the `ai` package
    does not depend on cv2, and the rest of this file deliberately does not
    either.
    """
    stream = _install_fake_camera(monkeypatch)
    assert rp.run(_loop_args()) == 0
    assert stream.closed, "the camera must be released on the way out"

    out = capsys.readouterr().out
    assert "DRY RUN" in out, "a dry run must say so"
    assert "WOULD SEND" in out, "a dry run must report what it would command"
    # The tracker really resolved the puck, so the status line is not the
    # empty-history one, and the watchdog never fired.
    assert "puck --" not in out
    assert "HOLDING" not in out


def test_dry_run_loop_announces_the_watchdog_when_the_puck_goes(monkeypatch,
                                                                capsys):
    """The puck vanishes mid-run: the loop must say so, in DRY RUN too.

    Through the real trackers this time, not the selftest's synthetic
    report — the puck stops being in frame at all, which is the case that
    reaches the watchdog by way of PuckTracker giving up its coast.
    """
    _install_fake_camera(monkeypatch, blank_from_s=0.5, duration_s=4.0)
    assert rp.run(_loop_args(puck_timeout=1.0)) == 0

    out = capsys.readouterr().out
    assert "HOLDING" in out, "the watchdog must announce itself"
    assert "[DRY RUN]" in out, "and say it is a dry run when it is one"
    assert out.count("HOLDING position") == 1, \
        "the watchdog must announce once, not once per tick"


def test_default_is_dry_run():
    """Forgetting a flag must leave the robot still."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    assert ap.parse_args([]).live is False
    # And the real parser agrees: --live is the only way in.
    src = (_ROOT / "ai" / "bin" / "run_policy.py").read_text()
    assert '"--dry-run"' not in src, \
        "a --dry-run flag would imply live is the default; it must not be"


def test_dry_run_loop_writes_a_session_log(monkeypatch, capsys, tmp_path):
    """A session leaves two files: everything printed, and one row per tick
    of what the policy saw and did -- the only way to tell a bad observation
    from a bad decision after the fact."""
    stream = _install_fake_camera(monkeypatch)
    assert rp.run(_loop_args(log_dir=str(tmp_path))) == 0
    assert stream.closed
    out = capsys.readouterr().out
    logs = sorted(tmp_path.glob("*.log"))
    ticks = sorted(tmp_path.glob("*.ticks.csv"))
    assert len(logs) == 1 and len(ticks) == 1
    text = logs[0].read_text()
    assert "[log] git" in text and "WOULD SEND" in text, "the log must hold what was printed"
    rows = ticks[0].read_text().splitlines()
    assert rows[0] == ",".join(rp.TICK_COLUMNS)
    assert len(rows) > 50, f"only {len(rows) - 1} tick rows"
    first = dict(zip(rp.TICK_COLUMNS, rows[1].split(",")))
    assert first["mallet_src"] in ("camera", "controller", "fallback")
    assert first["cmd_x"] and first["cmd_speed"]
    assert f"[log] {logs[0]}" in out
    import json
    replay = list(tmp_path.glob("*.replay.jsonl"))
    assert len(replay) == 1
    events = [json.loads(line) for line in replay[0].read_text().splitlines()]
    assert events[0]["type"] == "meta" and events[0]["live"] is False
    assert sum(e["type"] == "frame" for e in events) > len(rows)
    assert any(e["type"] == "command" for e in events)
    assert events[-1]["type"] == "end"


def test_full_replay_keeps_frames_during_policy_holds(monkeypatch, capsys, tmp_path):
    import json
    _install_fake_camera(monkeypatch, blank_from_s=0.5, duration_s=4.0)
    assert rp.run(_loop_args(log_dir=str(tmp_path))) == 0
    events = [json.loads(line) for line in next(tmp_path.glob("*.replay.jsonl")).read_text().splitlines()]
    frames = [e for e in events if e["type"] == "frame"]
    assert len(frames) == 800
    assert frames[-1]["t"] == pytest.approx(3.995)
    assert all(e["puck"] is None for e in frames if e["t"] > .6)


def test_goal_hold_brakes_once_at_current_position_and_resets_policy(monkeypatch, tmp_path):
    """Real runner/trackers with synthetic camera and a wholly fake client."""
    import json
    from airhockey import hardware

    def path(t):
        if t < .3:
            return 1900 + 600 * t, 480
        if t < 1:
            return None
        return 1200 - 100 * (t - 1), 480

    _install_fake_camera(monkeypatch, duration_s=1.5, puck_path=path)
    import track_mallet
    monkeypatch.setattr(track_mallet, "measure", lambda **kwargs: (1600, 400))

    class FakeClient(_FakeClient):
        def connect(self):
            pass

        def set_ramp(self, ramp):
            pass

        def get_motor_load(self, **kwargs):
            raise RuntimeError("fake master")

        def command_position(self, x, y, v, a=None):
            self.calls.append(("CMD", x, y, v, a))
            # Movement/noise after the first hold must not retarget it.
            if v == 0:
                self.pos = (self.pos[0] + 1, self.pos[1] + 1)

    client = FakeClient()
    monkeypatch.setattr(hardware, "CDPRClient", lambda: client)
    monkeypatch.setattr(rp, "_shutdown", lambda *args: None)

    class Policy:
        calls = []
        resets = 0

        def __call__(self, obs):
            self.calls.append(obs)
            return 1800, 700, 8000, 24000

        def reset(self):
            self.resets += 1

    policy = Policy()
    monkeypatch.setattr(rp, "load_policy", lambda *args, **kwargs: policy)
    assert rp.run(_loop_args(live=True, no_enable=True, log_dir=str(tmp_path))) == 0
    events = [json.loads(s) for s in next(tmp_path.glob("*.replay.jsonl")).read_text().splitlines()]
    transitions = [e for e in events if e["type"] == "puck_watchdog"]
    assert len(transitions) == 2
    pause, resume = transitions
    assert pause["paused"] and pause["reason"] == "goal" and pause["t"] < .3
    assert not resume["paused"] and resume["t"] >= 1.1
    assert all(not pause["t"] <= o["t_s"] < resume["t"] for o in policy.calls)
    assert policy.resets == 1
    resumed = next(o for o in policy.calls if o["t_s"] >= resume["t"])
    assert min(p[2] for p in resumed["puck"]) >= 1
    holds = [c for c in client.calls if c[0] == "CMD" and c[3] == 0]
    assert len(holds) > 20
    assert all(c == ("CMD", 1600, 400, 0, None) for c in holds)
    assert not any(c[0] == "LIMITS" for c in client.calls[client.calls.index(holds[0]):
                                                   client.calls.index(holds[-1])])


def test_a_single_stall_does_not_trip_the_lag_warning():
    """The first LIMITS push measured 32 ms on the rig and the loop caught up
    within four ticks. One stall is not a backlog."""
    m = rp.LagMonitor()
    for k in range(100):
        m.update(k * 0.005, k * 0.005)
    m.update(100 * 0.005, 100 * 0.005 + 0.032)          # the stall
    assert m.warn_once() is None
    for k in range(101, 140):
        m.update(k * 0.005, k * 0.005 + max(0.0, 0.032 - (k - 100) * 0.008))
    assert m.warn_once() is None, "a stall that recovered must not warn"
    assert m.peak == pytest.approx(0.032, abs=1e-4)


# ── The camera wins over a controller that has lost the paddle ──────────

def test_camera_wins_over_a_disagreeing_controller():
    """The controller's position is step counts through the cable model:
    truth while the drives follow, fiction once they fall behind (250-500 mm
    on 2026-09-05). Past the disagreement threshold the measurement is the
    mallet."""
    r = rp.ReportBuilder()
    r.add_mallet(1.0, 1500.0, 500.0)
    r.set_controller_mallet(1.0, 1510.0, 505.0)           # 11 mm: controller
    assert r.observation(1.0)[rp.OBS_MALLET] == (1510.0, 505.0)
    r.set_controller_mallet(1.0, 1700.0, 505.0)           # 200 mm: camera
    assert r.observation(1.0)[rp.OBS_MALLET] == (1500.0, 500.0)


# ── Following-error governor ─────────────────────────────────────────────

def test_governor_cuts_caps_when_the_paddle_falls_behind_and_restores_them():
    caps = rp.Caps(speed_max=8000.0, accel_max=24000.0)
    g = rp.FollowGovernor(caps, tol_mm=40.0, recover_s=1.0)
    assert g.update(0.0, 10.0, True) is None
    msg = g.update(0.1, 120.0, True)
    assert msg and "cut" in msg
    assert g.speed == pytest.approx(6000.0) and g.accel == pytest.approx(18000.0)
    # Another cut needs a fresh stall, not the same one on the next tick.
    assert g.update(0.11, 120.0, True) is None
    assert g.update(0.5, 120.0, True) is not None
    # A big gap while NOT moving is the aftermath, not a new stall.
    assert g.update(0.9, 300.0, False) is None
    # Quiet for recover_s: caps creep back, never past the ceiling.
    assert g.update(1.0, 5.0, True) is None
    msg = g.update(2.1, 5.0, True)
    assert msg and "back up" in msg
    for k in range(20):
        g.update(2.2 + 1.1 * k, 5.0, True)
    assert g.speed == pytest.approx(caps.speed_max) and g.accel == pytest.approx(caps.accel_max)
    a = g.clamp(rp.Action(1500.0, 500.0, 12000.0, 60000.0))
    assert a.speed_mm_s == caps.speed_max and a.accel_mm_s2 == caps.accel_max


def test_governor_never_goes_below_its_floors():
    g = rp.FollowGovernor(rp.Caps(speed_max=8000.0, accel_max=24000.0))
    for k in range(40):
        g.update(0.3 * k, 500.0, True)
    assert g.speed == pytest.approx(g.floor_speed) and g.accel == pytest.approx(g.floor_accel)


# ── Backlog shedding and the lag gate on the camera's own-mallet ─────────

def test_shedder_counts_decisions_skipped_inside_a_batch_and_warns_once_a_second():
    sh = rp.FrameShedder(period_s=0.02, warn_every_s=1.0)
    # one frame per batch: a loop that keeps up sheds nothing
    assert sh.note_batch([0.000], 0.0, 100.0) is None
    assert sh.note_batch([0.005], 0.0, 100.0) is None
    # four frames (15 ms) queued: under one tick, tracked but no decision lost
    assert sh.note_batch([0.010, 0.015, 0.020, 0.025], 0.02, 100.1) is None
    assert sh.skipped == 0 and sh.frames == 3
    # 60 ms of frames in one batch: three ticks' worth of decisions skipped
    msg = sh.note_batch([0.100 + 0.005 * k for k in range(13)], 0.09, 100.2)
    assert msg and "skipped 3 decision" in msg and "90 ms" in msg
    assert sh.skipped == 3 and sh.take_pending() == 3 and sh.take_pending() == 0
    # the next backlog within the same second is counted but not printed...
    assert sh.note_batch([0.300 + 0.005 * k for k in range(9)], 0.08, 100.5) is None
    assert sh.skipped == 5
    # ...and surfaces in the next warning, a second later
    msg = sh.note_batch([0.500 + 0.005 * k for k in range(5)], 0.06, 101.3)
    assert msg and "skipped 3 decision" in msg and "6 skipped so far" in msg


def test_batches_wraps_a_plain_frame_stream_one_per_batch():
    frames = [(0, 0.0, None), (1, 0.005, None), (2, 0.010, None)]
    assert list(rp._batches(frames)) == [[f] for f in frames]

    class WithBatches:
        def batches(self):
            yield frames[:2]
            yield frames[2:]
    assert list(rp._batches(WithBatches())) == [frames[:2], frames[2:]]


def test_camera_own_mallet_is_refused_when_the_loop_is_behind():
    """A camera fix the loop reached late says where the paddle WAS. Above
    CAM_OWN_MAX_LAG_S the live controller position wins even when the two
    disagree; below it the camera wins as before."""
    r = rp.ReportBuilder()
    r.add_mallet(1.0, 1500.0, 500.0)
    r.set_controller_mallet(1.0, 1700.0, 505.0)           # 200 mm apart
    assert r.observation(1.0, lag_s=0.0)[rp.OBS_MALLET] == (1500.0, 500.0)
    assert r.observation(1.0, lag_s=0.02)[rp.OBS_MALLET] == (1500.0, 500.0)
    assert r.observation(1.0, lag_s=0.1)[rp.OBS_MALLET] == (1700.0, 505.0)
    # with no controller reading the camera is still the only answer
    r2 = rp.ReportBuilder()
    r2.add_mallet(1.0, 1500.0, 500.0)
    assert r2.observation(1.0, lag_s=0.3)[rp.OBS_MALLET] == (1500.0, 500.0)


def test_frame_reader_hands_over_everything_queued_since_the_last_batch():
    import io
    import time as _time
    puck_stream = pytest.importorskip("puck_stream")
    lines = "".join(f"F {k} {5000 * k} 1 {100.0 + k} {200.0} {9.0}\n" for k in range(6))
    lines = "# header 1440 1080\n" + lines + "garbage line\n" + "F 6 30000 0\n"
    reader = puck_stream.FrameReader(io.StringIO(lines))
    for _ in range(50):
        if reader._eof:
            break
        _time.sleep(0.01)
    batches = list(reader.batches())
    frames = [f for b in batches for f in b]
    assert [f[0] for f in frames] == list(range(7))
    assert frames[1][1] == pytest.approx(0.005) and frames[1][2].shape == (1, 3)
    assert frames[6][2].shape == (0, 3)
    # everything that had queued came in one go once the consumer arrived
    assert len(batches[0]) >= 1 and sum(len(b) for b in batches) == 7


def test_a_camera_fix_a_metre_from_the_controller_is_not_the_robot():
    """The tracker clustered the wrong blobs (the human's mallet, the puck):
    the controller wins and the miss is counted. A genuine disagreement
    of a few centimetres still goes to the camera."""
    r = rp.ReportBuilder()
    r.add_mallet(1.0, 300.0, 560.0)
    r.set_controller_mallet(1.0, 1446.0, 544.0)          # 1146 mm apart
    assert r.observation(1.0)[rp.OBS_MALLET] == (1446.0, 544.0)
    assert r.n_implausible == 1
    r.add_mallet(1.0, 1400.0, 544.0)                     # 46 mm: camera
    assert r.observation(1.0)[rp.OBS_MALLET] == (1400.0, 544.0)
    assert r.n_implausible == 1


def test_accel_floor_lifts_a_lazy_ask():
    """--accel-floor: the accel-taxed policies idle at ~3000 mm/s^2, which
    looks slow on the table; the floor lifts the ask, the ceiling still wins."""
    from run_policy import Caps
    caps = Caps(accel_min=15000.0, accel_max=40000.0)
    assert caps.clamp_accel(3045.0) == 15000.0
    assert caps.clamp_accel(30000.0) == 30000.0
    assert caps.clamp_accel(50000.0) == 40000.0


def test_stale_cached_controller_cannot_override_fresh_camera_after_fast_traverse():
    # Recording 50.869 s: old controller was >500 mm from the actual paddle.
    report = rp.ReportBuilder()
    report.add_mallet(50.869, 1361.09, 707.90)
    report.set_controller_mallet(50.869, 1833.87, 512.26, age_s=.34)
    assert report.observation(50.869)[rp.OBS_MALLET] == (1361.09, 707.90)
    assert report.mallet_disagreement(50.869) is None
    assert rp.puck_hold_target(report, 50.869) == (1361.09, 707.90)
    # Re-reading that cached sample must not restart the freshness clock.
    report.set_controller_mallet(50.889, 1833.87, 512.26, age_s=.36)
    assert report.t_controller == pytest.approx(50.529)
    assert report.observation(50.889)[rp.OBS_MALLET] == (1361.09, 707.90)


def test_unknown_controller_age_prefers_camera():
    report = rp.ReportBuilder()
    report.add_mallet(1, 1500, 400)
    report.set_controller_mallet(1, 1800, 700, age_s=math.inf)
    assert report.observation(1)[rp.OBS_MALLET] == (1500, 400)


@pytest.mark.parametrize('unseen_at_startup', [False, True])
def test_runner_returns_home_then_resumes_with_normal_caps(monkeypatch, tmp_path, unseen_at_startup):
    """Actual loop with synthetic camera and fake controller; no real hardware."""
    import csv
    from airhockey import hardware

    def path(t):
        if (unseen_at_startup or t >= .3) and t < 1.7:
            return None
        return 1400, 500

    _install_fake_camera(monkeypatch, duration_s=2.2, puck_path=path)
    import track_mallet
    monkeypatch.setattr(track_mallet, 'measure', lambda **kwargs: (1600, 400))

    class Client(_FakeClient):
        def connect(self): pass
        def set_ramp(self, ramp): pass
        def command_position(self, x, y, v, a=None):
            self.calls.append(('CMD', x, y, v, a))
        def get_motor_load(self, **kwargs): raise RuntimeError('fake metadata')

    client = Client()
    monkeypatch.setattr(hardware, 'CDPRClient', lambda: client)
    monkeypatch.setattr(rp, '_shutdown', lambda *a: None)

    class Policy:
        resets = 0
        def __call__(self, obs): return 1800, 700, 8000, 24000
        def reset(self): self.resets += 1

    policy = Policy()
    monkeypatch.setattr(rp, 'load_policy', lambda *a, **kw: policy)
    assert rp.run(_loop_args(live=True, no_enable=True, log_dir=str(tmp_path))) == 0
    with next(tmp_path.glob('*.ticks.csv')).open() as f:
        rows = list(csv.DictReader(f))
    home = [r for r in rows if 'puck_return_home' in r['flags']]
    assert len(home) > 20
    first_home = float(home[0]['t_cam'])
    assert (1.0 if unseen_at_startup else 1.29) <= first_home < (1.04 if unseen_at_startup else 1.34)
    for row in home:
        assert (float(row['cmd_x']), float(row['cmd_y'])) == (geom.HOME_X, geom.HOME_Y)
        assert (float(row['cmd_speed']), float(row['cmd_accel'])) == (500, 2000)
    resumed = [r for r in rows if float(r['t_cam']) > 1.85 and not int(r['blind'])]
    assert resumed and policy.resets == 1
    assert all(float(r['cmd_speed']) == 8000 and float(r['cmd_accel']) == 24000 for r in resumed)
    caps = [c for c in client.calls if c[0] == 'LIMITS']
    assert caps == ([('LIMITS', 8000, 24000)] if not unseen_at_startup else []) + [
        ('LIMITS', 500, 2000), ('LIMITS', 8000, 24000)]


# ── Slack take-up before ENABLE ─────────────────────────────────────────


class _StartupClient(_FakeClient):
    """A master for the live start-up path: records the order of the steps."""

    def __init__(self, events, takeup=None):
        super().__init__()
        self.events, self.takeup = events, takeup

    def connect(self):
        self.events.append("connect")

    def get_motor_load(self, **kwargs):
        raise RuntimeError("fake master")

    def take_up_slack(self):
        self.events.append("takeup")
        if isinstance(self.takeup, Exception):
            raise self.takeup
        return {"wound_mm": [3.0, 0.5, 12.5, 1.0], "amps": [-0.4, 0.5, -0.3, 0.6]}

    def enable(self, x, y):
        self.events.append(("enable", x, y))

    def set_ramp(self, ramp):
        self.events.append("ramp")

    def command_position(self, x, y, v, a=None):
        pass

    def close(self):
        self.events.append("close")


def _startup(monkeypatch, tmp_path, takeup=None, **args):
    from airhockey import hardware
    events = []
    _install_fake_camera(monkeypatch, duration_s=0.2)
    import track_mallet
    monkeypatch.setattr(track_mallet, "measure",
                        lambda **kwargs: events.append("measure") or (1600, 400))
    client = _StartupClient(events, takeup)
    monkeypatch.setattr(hardware, "CDPRClient", lambda: client)
    monkeypatch.setattr(rp, "_shutdown", lambda *a: None)
    monkeypatch.setattr(rp, "load_policy", lambda *a, **k: (lambda obs: (1800, 700, 8000, 24000)))
    return events, lambda: rp.run(_loop_args(live=True, log_dir=str(tmp_path), **args))


def test_live_start_takes_up_slack_before_measuring_the_paddle(monkeypatch, tmp_path):
    """Winding in slack can slide the mallet, so the enable reference is
    measured after it, never before."""
    events, run = _startup(monkeypatch, tmp_path)
    assert run() == 0
    assert events[:4] == ["connect", "takeup", "measure", ("enable", 1600, 400)]


def test_no_takeup_and_no_enable_skip_the_take_up(monkeypatch, tmp_path):
    events, run = _startup(monkeypatch, tmp_path, no_takeup=True)
    assert run() == 0
    assert "takeup" not in events and ("enable", 1600, 400) in events
    events, run = _startup(monkeypatch, tmp_path, no_enable=True)
    assert run() == 0
    assert "takeup" not in events and not any(isinstance(e, tuple) for e in events)


def test_failed_take_up_never_enables(monkeypatch, tmp_path):
    events, run = _startup(monkeypatch, tmp_path, takeup=RuntimeError(
        "slack take-up failed: ERR takeup: motor 1 wound in 150 mm without finding tension"))
    with pytest.raises(SystemExit, match="slack take-up failed"):
        run()
    assert events == ["connect", "takeup", "close"]


def test_take_up_on_already_enabled_drives_is_skipped_not_fatal(monkeypatch, tmp_path):
    events, run = _startup(monkeypatch, tmp_path, takeup=RuntimeError(
        "slack take-up failed: ERR disable hardware before taking up slack."))
    assert run() == 0
    assert events[:4] == ["connect", "takeup", "measure", ("enable", 1600, 400)]


def test_take_up_is_stopped_by_closing_the_socket():
    """Ctrl-C only sets a flag; the blocking TAKEUP must still end."""
    import threading
    released = threading.Event()

    class Client:
        aborted = False

        def take_up_slack(self):
            released.wait(5)
            raise ConnectionError("Server closed connection")

        def abort(self):
            self.aborted = True
            released.set()

    client = Client()
    with pytest.raises(KeyboardInterrupt):
        rp.take_up_slack(client, lambda: True, poll_s=0.01)
    assert client.aborted
    # Not stopped: the result, or the master's error, comes straight back.
    class Done:
        def take_up_slack(self):
            return {"wound_mm": [0] * 4, "amps": [0.4] * 4}
    assert rp.take_up_slack(Done(), lambda: False, poll_s=0.01)["amps"] == [0.4] * 4


def test_park_home_stays_connected_until_the_mallet_is_there(_nosleep):
    """Whoever started the session de-energizes the drives when it exits, so
    leaving before the traverse ends strands the mallet part-way."""
    class Moving(_FakeClient):
        polls = 0

        def get_position(self):
            self.calls.append(("POS",))
            if not any(c[0] == "LIMITS" for c in self.calls):
                return 1900.0, 800.0, 0.0, 0.0             # where the brake left it
            self.polls += 1
            arrived = self.polls >= 12
            return ((geom.HOME_X, geom.HOME_Y, 0.0, 0.0) if arrived
                    else (geom.HOME_X + 300.0 - 25.0 * self.polls, geom.HOME_Y, -500.0, 0.0))

    c = Moving()
    rp._shutdown(c, _park_args("home"), prev=None)
    after_move = c.calls[[k[0] for k in c.calls].index("LIMITS") + 2:]
    assert [k[0] for k in after_move] == ["POS"] * 12 + ["CLOSE"]

    class Stuck(_FakeClient):                                # never arrives: gives up, still closes
        def get_position(self):
            self.calls.append(("POS",))
            return 1900.0, 800.0, 0.0, 0.0
    c = Stuck()
    rp._shutdown(c, _park_args("home"), prev=None)
    assert c.calls[-1] == ("CLOSE",) and 10 < sum(k[0] == "POS" for k in c.calls) < 200
