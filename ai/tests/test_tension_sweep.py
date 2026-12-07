"""The tensioned calibration sweep against a simulated rig.

The rig is a mallet on four cables through springs, driven by the firmware's
counts (today's model plus the trims) on a machine whose motors and spools are
NOT where the model says. Its pose is wherever the spring energy is least, so
slack cables, the static tension pattern and the mallet turning all fall out
of the physics rather than being scripted. Currents are tension over a
torque constant, signed per drive as on the table.
"""
import math

import numpy as np
import pytest
from scipy.optimize import minimize

from airhockey import tension_sweep as ts
from airhockey.tension_sweep import cable_model, geom

K_N_PER_MM = 2.10          # the springs
N_PER_AMP = 2.7            # drive current -> cable pull


class Rig:
    """Virtual-time CDPRClient + camera."""

    def __init__(self, shifts=None, radius=None, noise=0.0, seed=0, camera_bias_deg=0.4, pretension_mm=1.5):
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.noise = noise
        self.bias = math.radians(camera_bias_deg)
        self.a_nom = ts.anchors_now()
        self.a_true = self.a_nom + (np.zeros((4, 2)) if shifts is None else np.asarray(shifts, float))
        self.r_true = np.full(4, geom.SPOOL_RADIUS_MM) if radius is None else np.asarray(radius, float)
        self.ref_nom = cable_model.wrap_reference(self.a_nom, np.array([geom.HOME_X, geom.HOME_Y]))
        self.ref_true = cable_model.wrap_reference(self.a_true, np.array([geom.HOME_X, geom.HOME_Y]))
        self.cal = np.array([geom.HOME_X, geom.HOME_Y])
        self.cart = self.cal.copy()
        self.trim = [0, 0, 0, 0]
        self.limits = []
        self.pose = np.array([*self.cal, geom.MALLET_THETA_RAD])
        # Constants so that at CAL every cable is stretched by the pretension.
        self.off = self._true_len(self.pose) - pretension_mm
        self._settle()

    # ── physics ──
    def _nominal_len(self, xy):
        return cable_model.cable_lengths(self.a_nom, np.array([xy]), np.array([geom.MALLET_THETA_RAD]),
                                         ref=self.ref_nom)[0]

    def _true_len(self, pose):
        return cable_model.cable_lengths(self.a_true, np.array([pose[:2]]), np.array([pose[2]]),
                                         spool_r=self.r_true, ref=self.ref_true)[0]

    def counts(self):
        mm = self._nominal_len(self.cart) - self._nominal_len(self.cal)
        return [int(round(v * 800.0 / geom.SPOOL_CIRCUMFERENCE_MM)) + t for v, t in zip(mm, self.trim)]

    def _stretch(self, pose):
        paid = np.array(self.counts()) * 2.0 * np.pi * self.r_true / 800.0
        return self._true_len(pose) - paid - self.off

    def _settle(self):
        scale = np.array([1.0, 1.0, 50.0])          # radians weigh like 50 mm

        def energy(z):
            pose = self.pose + z / scale
            e = np.maximum(self._stretch(pose), 0.0)
            return 0.5 * K_N_PER_MM * float(e @ e) + 1e-4 * float(z @ z)   # a touch of friction
        z = minimize(energy, np.zeros(3), method="BFGS", options={"gtol": 1e-9}).x
        self.pose = self.pose + z / scale

    def tensions(self):
        return K_N_PER_MM * np.maximum(self._stretch(self.pose), 0.0)

    # ── client ──
    def get_status(self):
        c = self.counts()
        return dict(x=float(self.cart[0]), y=float(self.cart[1]), vx=0.0, vy=0.0,
                    c0=c[0], c1=c[1], c2=c[2], c3=c[3], speed_limit=500.0, accel_limit=4000.0)

    def command_position(self, x, y, speed, accel=None):
        self.cart = np.array([x, y], float)
        self._settle()

    def set_limits(self, speed, accel):
        self.limits.append((speed, accel))

    def set_trim(self, counts):
        self.trim = [int(c) for c in counts]
        self._settle()
        return self.get_trim()

    def get_trim(self):
        return {"current": list(self.trim), "target": list(self.trim)}

    def read_amps(self, reads=10):
        amps = ts.TENSION_SIGN * self.tensions() / N_PER_AMP + self.rng.normal(0, 0.02, 4)
        return {"mean": amps.tolist(), "sd": [0.02] * 4}

    def camera(self):
        x, y, th = self.pose
        n = self.noise
        return (self.t, x + self.rng.normal(0, n), y + self.rng.normal(0, n), th + self.bias + self.rng.normal(0, 0.002))

    # ── clock ──
    def clock(self):
        return self.t

    def sleep(self, dt):
        self.t += max(dt, 1e-3)


@pytest.fixture
def small_grid(monkeypatch):
    monkeypatch.setattr(ts, "GRID", (5, 4))


def run(rig, tmp_path):
    sweep = ts.TensionSweep(rig, rig.camera, log_dir=tmp_path, clock=rig.clock, sleep=rig.sleep)
    sweep.run()
    return sweep, ts.finish(sweep)


def test_statics_are_the_length_model_s_own():
    """Virtual work: the tension pattern does no work along any motion of the
    mallet, and each pull is minus the gradient of its cable's length."""
    anchors = ts.anchors_now()
    ref = cable_model.wrap_reference(anchors, np.array([geom.HOME_X, geom.HOME_Y]))
    for p, th in (((1590.0, 480.0), 2.356), ((1900.0, 480.0), 2.33), ((1450.0, 700.0), 2.40)):
        L = lambda q, t: cable_model.cable_lengths(anchors, np.array([q]), np.array([t]), ref=ref)[0]  # noqa: E731
        e = 1e-3
        J = np.column_stack([(L((p[0] + e, p[1]), th) - L((p[0] - e, p[1]), th)) / (2 * e),
                             (L((p[0], p[1] + e), th) - L((p[0], p[1] - e), th)) / (2 * e),
                             (L(p, th + e) - L(p, th - e)) / (2 * e)])
        n = cable_model.tension_ratios(anchors, np.array([p]), np.array([th]))[0]
        assert np.abs(J.T @ n).max() < 1e-5
        pull, _ = cable_model.pull_directions(anchors, np.array([p]), np.array([th]))
        assert np.abs(-J[:, :2] - pull[0]).max() < 1e-6
    # Deep in the workspace the pattern is nearly even; in front of the goal it is not.
    mid = cable_model.tension_ratios(anchors, np.array([[1590.0, 480.0]]), np.array([geom.MALLET_THETA_RAD]))[0]
    goal = cable_model.tension_ratios(anchors, np.array([[1900.0, 480.0]]), np.array([geom.MALLET_THETA_RAD]))[0]
    assert mid.min() > 0.85 and goal[0] < 0.55 and goal[3] < 0.55


def test_sweep_tensions_every_point_and_the_fit_finds_a_moved_motor_and_a_bigger_spool(tmp_path):
    # The full 7 x 7 grid: on 5 x 4 a common turn of the mallet trades against
    # moving all four motors together, and the fit wanders.
    shifts = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [-4.0, 5.0]]
    radius = [geom.SPOOL_RADIUS_MM] * 3 + [geom.SPOOL_RADIUS_MM + 0.4]
    rig = Rig(shifts=shifts, radius=radius, noise=0.15)
    sweep, result = run(rig, tmp_path)
    taut, total = result["taut_points"]
    assert total == 49 and taut >= 38
    # Each taut record really has every cable pulling.
    for r in sweep.records:
        if r["kind"] in ("taut", "taut+"):
            assert min(r["pull"]) >= ts.TAUT_AMPS - 0.1
    # Trims were released after every point and at the end.
    assert rig.trim == [0, 0, 0, 0]
    f = result["fit"]
    got = np.array([[m["dx"], m["dy"]] for m in f["motors"]])
    assert np.abs(got - np.array(shifts)).max() < 1.0
    assert abs(f["spool_radius"][3] - radius[3]) < 0.05
    assert max(abs(r - geom.SPOOL_RADIUS_MM) for r in f["spool_radius"][:3]) < 0.05
    assert f["held_out_fitted"] < 0.5 * f["held_out_now"] and f["recommend"]
    # The springs, seen through the currents: 1/2.1 mm per N x 2.7 N per A.
    st = result["stretch_mm_per_amp"]
    assert all(v is not None and abs(v - N_PER_AMP / K_N_PER_MM) < 0.35 for v in st)
    # The camera's angle bias shows up as a constant offset.
    assert abs(f["angle_fit_minus_camera_deg"]["median"] + 0.4) < 0.15
    assert result["text"].count("RECOMMENDED") == 1 and "Nothing has been changed" in result["text"]
    # The play-speed arrivals ran with their own limits and put the test caps back.
    assert (ts.FAST_SPEED_MM_S, ts.FAST_ACCEL_MM_S2) in rig.limits
    assert rig.limits[-1] == (ts.TEST_SPEED_MM_S, ts.TEST_ACCEL_MM_S2)
    assert len(result["arrivals"]["goal"]) == len(ts.PROBE_YS)
    d = result["drift"]
    assert d is not None and max(abs(v) for v in d["trim_change_mm"]) < 1.2


def test_a_machine_that_matches_the_model_is_left_alone(small_grid, tmp_path):
    rig = Rig(noise=0.3, seed=3)
    _, result = run(rig, tmp_path)
    assert not result["fit"]["recommend"]
    assert "NOT RECOMMENDED" in result["text"]


def test_slack_on_arrival_is_reported_and_then_taken_up(tmp_path):
    # Motor 3's spool pays out 1.5% too much and the pretension is low, so
    # toward the goal its cable goes slack on arrival, as on the table. (With
    # 1.5 mm of pretension the mallet turns a little and keeps all four taut:
    # a single-spool error alone lowers the overall tension by ~0.7 mm there.)
    radius = [geom.SPOOL_RADIUS_MM] * 3 + [geom.SPOOL_RADIUS_MM * 1.015]
    rig = Rig(radius=radius, noise=0.1, seed=5, pretension_mm=0.5)
    sweep, result = run(rig, tmp_path)
    # Once: the wind-in that takes it up is kept for the points after it. (It read
    # 3 or more while a slack cable beside a hard-pulling one made the point give up
    # and drop its adjustment.)
    assert result["arrivals"]["slack_on_arrival"][3] >= 1
    goal = [r for r in sweep.records if r["kind"] == "taut" and r["target"][0] > 1850]
    assert goal and all(min(r["pull"]) >= ts.TAUT_AMPS - 0.1 for r in goal)
    assert any(r["trim"][3] < 0 for r in goal)         # cable 3 had to be wound in
    assert abs(result["fit"]["spool_radius"][3] - radius[3]) < 0.05


def test_stopping_releases_the_trims_and_keeps_what_was_measured(small_grid, tmp_path):
    rig = Rig()
    sweep = ts.TensionSweep(rig, rig.camera, log_dir=tmp_path, clock=rig.clock, sleep=rig.sleep)
    calls = {"n": 0}
    real = rig.read_amps

    def amps_then_stop(reads=10):
        calls["n"] += 1
        if calls["n"] == 12:
            sweep.stop()
        return real(reads)
    rig.read_amps = amps_then_stop
    sweep.run()
    assert sweep.result["stopped_early"] and rig.trim == [0, 0, 0, 0]
    assert sweep.records
    result = ts.finish(sweep)
    assert "STOPPED EARLY" in result["text"] and "could not be fitted" in result["text"]


def test_a_drive_over_the_abort_current_ends_the_run_with_the_reason(small_grid, tmp_path):
    rig = Rig()
    rig.read_amps = lambda reads=10: {"mean": [-5.0, 1.0, -1.0, 1.0], "sd": [0.0] * 4}
    sweep = ts.TensionSweep(rig, rig.camera, log_dir=tmp_path, clock=rig.clock, sleep=rig.sleep)
    sweep.run()
    assert sweep.error is None and "5.0 A" in sweep.result["abort_reason"]
    assert rig.trim == [0, 0, 0, 0]
    assert "ENDED EARLY" in ts.finish(sweep)["text"]


def test_client_parses_trim_and_amps_replies():
    from airhockey.hardware import CDPRClient
    c = CDPRClient.__new__(CDPRClient)
    sent = []
    replies = iter(["OK TRIM -1 0 2 9 -3 0 5 40", "OK AMPS -0.5 0.6 -0.7 0.8 0.01 0.02 0.03 0.04", "ERR motors not enabled"])
    c._send = lambda cmd, timeout=None: (sent.append(cmd), next(replies))[1]
    assert c.set_trim([-3, 0, 5, 40]) == {"current": [-1, 0, 2, 9], "target": [-3, 0, 5, 40]}
    assert sent[-1] == "TRIM -3 0 5 40"
    assert c.read_amps(12) == {"mean": [-0.5, 0.6, -0.7, 0.8], "sd": [0.01, 0.02, 0.03, 0.04]}
    assert sent[-1] == "AMPS 12"
    with pytest.raises(RuntimeError, match="trim failed"):
        c.get_trim()


def test_loose_cable_is_wound_in_fast_and_gross_slack_ends_the_run(small_grid, tmp_path):
    # 6 mm of loose cable on motor 2: taken up in a few rounds, not a count at a time.
    rig = Rig()
    rig.off[2] += 6.0
    rig._settle()
    sets = []
    real = rig.set_trim
    rig.set_trim = lambda c: (sets.append(list(c)), real(c))[1]
    sweep, result = run(rig, tmp_path)
    first = next(r for r in sweep.records if r["kind"] == "taut")
    assert first["point"] == 0 and first["trim"][2] <= -6
    assert sets.index(first["trim"]) <= 8                       # not one count per round
    second = next(r for r in sweep.records if r["kind"] == "arrived" and r["point"] == 1)
    assert second["trim"] == [0, 0, 0, 0]                       # never carried to the next point
    assert result["taut_points"][0] >= 10
    assert result["arrivals"]["wound_in_mm"]["median"][2] > 2.0

    # 25 mm: more than the sweep may take. It says so and stops at once.
    rig = Rig()
    rig.off[2] += 25.0
    rig._settle()
    sweep = ts.TensionSweep(rig, rig.camera, log_dir=tmp_path, clock=rig.clock, sleep=rig.sleep)
    sweep.run()
    assert "Take up cable slack" in sweep.result["abort_reason"] and "cable 2" in sweep.result["abort_reason"]
    assert max(r["point"] for r in sweep.records) <= 2 and rig.trim == [0, 0, 0, 0]


def test_a_slack_cable_is_wound_in_even_while_the_others_pull_hard(tmp_path):
    """The table, 2026-12-06, first point: cable 2 not pulling at all and 1 and 3
    over HARD_AMPS on arrival. Letting everything out for the hard ones paid the
    slack cable out further, moved the mallet and gave the point up with cable 2
    still loose. The slack cable comes in first; it is never paid out."""
    class Table:
        def __init__(self):
            self.trim, self.sets, self.t = [0, 0, 0, 0], [], 0.0

        def set_trim(self, c):
            self.trim = [int(v) for v in c]
            self.sets.append(list(self.trim))

        def get_trim(self):
            return {"current": list(self.trim), "target": list(self.trim)}

        def read_amps(self, reads=10):
            bites = self.trim[2] <= -24
            pull = np.array([0.8, 2.1, 0.5, 2.9]) if bites else np.array([0.3, 3.5, -0.09, 4.0])
            return {"mean": (ts.TENSION_SIGN * pull).tolist(), "sd": [0.02] * 4}

        def get_status(self):
            return dict(x=1245.0, y=106.0, vx=0.0, vy=0.0, c0=0, c1=0, c2=0, c3=0)

        def camera(self):
            # the mallet shifts while cables are paid out with one slack, as it did on the table
            out = max(0, max(self.trim))
            return (self.t, 1246.0 + 0.45 * out, 102.0, 2.39)

        def clock(self):
            return self.t

        def sleep(self, dt):
            self.t += max(dt, 1e-3)

    table = Table()
    sweep = ts.TensionSweep(table, table.camera, log_dir=tmp_path, clock=table.clock, sleep=table.sleep)
    sweep._tension(0, (1245.0, 106.0))
    assert all(s[2] <= 0 for s in table.sets)                  # the slack cable was never let out
    first = sweep.records[0]
    assert first["kind"] == "taut" and first["trim"][2] <= -24 and min(first["pull"]) >= ts.TAUT_AMPS


def test_an_ended_run_leaves_the_mallet_at_the_centre_and_a_hot_drive_is_waited_for(small_grid, tmp_path):
    # Ended by a high current in the first corner: the controller must be back
    # at the centre (the server holds the mallet wherever the run leaves it).
    rig = Rig()
    rig.read_amps = lambda reads=10: {"mean": [-5.0, 1.0, -1.0, 1.0], "sd": [0.0] * 4}
    sweep = ts.TensionSweep(rig, rig.camera, log_dir=tmp_path, clock=rig.clock, sleep=rig.sleep)
    sweep.run()
    assert sweep.result["abort_reason"]
    assert np.allclose(rig.cart, sweep.centre, atol=ts.ARRIVE_MM) and rig.trim == [0, 0, 0, 0]

    # A drive at 80% of its RMS limit: wait at the centre until it has cooled.
    rig = Rig()
    load = {"pct": 80.0, "where": []}

    def get_motor_load(**_):
        load["where"].append(tuple(rig.cart))
        load["pct"] -= 5.0
        return {"motors": [{"rms_pct": {"valid": True, "value": load["pct"] + 5.0}}] * 4}
    rig.get_motor_load = get_motor_load
    sweep = ts.TensionSweep(rig, rig.camera, log_dir=tmp_path, clock=rig.clock, sleep=rig.sleep)
    sweep.points = sweep.points[:2]
    sweep.probes = []
    sweep.run()
    waited = [w for w in load["where"][1:6]]
    assert all(np.allclose(w, sweep.centre, atol=ts.ARRIVE_MM) for w in waited)
    assert sweep.result["abort_reason"] is None and len({r["point"] for r in sweep.records}) >= 2


def test_the_pretension_is_let_out_before_the_points_and_put_back_at_the_end(small_grid, tmp_path):
    rig = Rig(pretension_mm=1.5)
    rig.get_motor_load = lambda **_: {"context": {"startup_tension_mm": 1.5}, "motors": []}
    sweep = ts.TensionSweep(rig, rig.camera, log_dir=tmp_path, clock=rig.clock, sleep=rig.sleep)
    sweep.probes = []
    sweep.run()
    base = round(1.1 / ts.STEP_MM)
    arrived = [r for r in sweep.records if r["kind"] == "arrived"]
    assert arrived and all(r["trim"] == [base] * 4 and r["base"] == [base] * 4 for r in arrived)
    assert sweep.result["released_mm"] == pytest.approx(base * ts.STEP_MM, abs=0.01)
    assert rig.trim == [0, 0, 0, 0]
    result = ts.finish(sweep)
    assert "let out 1.1 mm" in result["text"] and result["taut_points"][0] >= 10
    # "wound in" is counted from the released state, not from the pretensioned one.
    assert max(result["arrivals"]["wound_in_mm"]["median"]) < 6.0


def test_a_mallet_no_cable_holds_may_shift_while_the_slack_comes_in(tmp_path):
    """The table, 2026-12-06: where all four cables arrived slack the first
    winding shifted the loose mallet a few mm and the point was given up after
    one step. Movement counts only from where three cables first pull."""
    class Table:
        def __init__(self, drag=0.0):
            self.trim, self.t, self.drag = [0, 0, 0, 0], 0.0, drag

        def set_trim(self, c):
            self.trim = [int(v) for v in c]

        def get_trim(self):
            return {"current": list(self.trim), "target": list(self.trim)}

        def read_amps(self, reads=10):
            pull = np.array([0.8, 0.9, 0.7, 0.8]) if max(self.trim) <= -8 else np.array([0.05, 0.03, 0.06, 0.02])
            return {"mean": (ts.TENSION_SIGN * pull).tolist(), "sd": [0.02] * 4}

        def get_status(self):
            return dict(x=1569.0, y=232.0, vx=0.0, vy=0.0, c0=0, c1=0, c2=0, c3=0)

        def camera(self):
            wound = -min(0, min(self.trim))
            return (self.t, 1569.0 + min(6.0, 1.5 * wound) + self.drag * wound, 232.0, 2.39)

        def clock(self):
            return self.t

        def sleep(self, dt):
            self.t += max(dt, 1e-3)

    table = Table()
    sweep = ts.TensionSweep(table, table.camera, log_dir=tmp_path, clock=table.clock, sleep=table.sleep)
    sweep._tension(0, (1569.0, 232.0))
    assert sweep.records[0]["kind"] == "taut" and min(sweep.records[0]["pull"]) >= ts.TAUT_AMPS

    # A loose mallet that keeps sliding is still given up, and the trims go back.
    table = Table(drag=3.0)
    sweep = ts.TensionSweep(table, table.camera, log_dir=tmp_path, clock=table.clock, sleep=table.sleep)
    sweep._tension(0, (1569.0, 232.0))
    assert sweep.records[0]["kind"] == "not taut" and table.trim == [0, 0, 0, 0]
