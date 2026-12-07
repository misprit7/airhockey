"""Camera pose check and the UI's recalibration (airhockey/camera_calibration.py)."""

import sys
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "vision" / "bin"))

from airhockey import camera_calibration as cc  # noqa: E402

GOOD = """    prior: kept 6 of 14 blobs (drift 13.5-16.8px), ignored 8 - mallet or strays
  shot_000.png: 6 markers
    prior: kept 6 of 14 blobs (drift 13.5-16.8px), ignored 8 - mallet or strays
  shot_001.png: 6 markers
  worst held-out error: 1.59 mm  <- the honest accuracy number near table centre
saved /x/vision/calib/markers.json
reprojection RMS 0.472 px over 2 frame(s) of 4 FITTED markers, max 0.703 px
saved /x/vision/calib/extrinsics.npz and .json
"""


class Vision:
    def __init__(self, running=True):
        self.running, self.calls = running, []

    def stop(self):
        self.calls.append("stop")
        self.running = False

    def start(self):
        self.calls.append("start")
        self.running = True


def _dirs(tmp_path):
    calib = tmp_path / "calib"
    calib.mkdir()
    for name in cc.FILES:
        (calib / name).write_bytes(b"old " + name.encode())
    return calib, tmp_path / "logs"


def _run(text, code=0):
    def run(cmd, **_):
        calib = run.calib
        for name in cc.FILES:                    # the script overwrites as it goes
            (calib / name).write_bytes(b"new")
        return types.SimpleNamespace(stdout=text, stderr="", returncode=code)
    return run


def test_report_numbers_are_read_from_the_script_s_output():
    r = cc.parse_report(GOOD)
    assert r == dict(frames=2, markers=6, held_out_mm=1.59, rms_px=0.472, moved_px=[13.5, 16.8], saved=True)
    assert cc.judge(r, 0) is None


def test_a_good_solve_is_kept_and_the_tracker_restarted(tmp_path):
    calib, logs = _dirs(tmp_path)
    run = _run(GOOD)
    run.calib = calib
    vision = Vision()
    out = cc.recalibrate(vision, run=run, calib_dir=calib, log_dir=logs, settle_s=0)
    assert out["ok"] and "14-17 px" in out["text"] and "1.6 mm" in out["text"]
    assert vision.calls == ["stop", "start"]
    assert (calib / "extrinsics.npz").read_bytes() == b"new"
    assert "KEPT" in Path(out["log"]).read_text()


@pytest.mark.parametrize("text, code, why", [
    (GOOD.replace("1.59 mm", "7.20 mm"), 0, "centre-stripe check"),
    (GOOD.replace("0.472 px", "2.300 px"), 0, "corner markers"),
    (GOOD.replace("shot_001.png: 6 markers", "shot_001.png: 5 markers"), 0, "only 5 of the 6"),
    ("RuntimeError: camera delivered no stream header", 1, "did not finish"),
])
def test_a_bad_solve_leaves_the_old_calibration_in_place(tmp_path, text, code, why):
    calib, logs = _dirs(tmp_path)
    run = _run(text, code)
    run.calib = calib
    vision = Vision(running=False)
    out = cc.recalibrate(vision, run=run, calib_dir=calib, log_dir=logs, settle_s=0)
    assert not out["ok"] and why in out["error"] and "not changed" in out["error"]
    assert all((calib / n).read_bytes() == b"old " + n.encode() for n in cc.FILES)
    assert vision.calls == ["stop"]              # it was off; it stays off


def test_marker_drift_measures_a_shifted_camera(monkeypatch):
    # A stand-in camera: 1.7 mm per pixel, straight down.
    camera = types.ModuleType("camera")
    camera.backproject_pixels = lambda px, K, dist, rvec, tvec, z: np.c_[np.asarray(px) * 1.7, np.zeros(len(px))]
    monkeypatch.setitem(sys.modules, "camera", camera)
    known = np.array([[100, 100], [1300, 100], [100, 900], [1300, 900], [700, 100], [700, 900],
                      [650, 950]], float)        # the seventh is a spool marker: not counted

    def frame(shift):
        img = np.full((1080, 1440), 5, np.uint8)
        for x, y in known[:6]:
            img[int(y + shift[1]) - 2:int(y + shift[1]) + 3, int(x + shift[0]) - 2:int(x + shift[0]) + 3] = 200
        return img

    still = cc.marker_drift(frame((0, 0)), known, None, None, None, None)
    assert still["markers_seen"] == 6 and still["drift_mm"] < 0.5 and not still["stale"]
    moved = cc.marker_drift(frame((0, -14)), known, None, None, None, None)
    assert moved["drift_mm"] == pytest.approx(23.8, abs=0.5) and moved["stale"]
    assert moved["shift_mm"][1] == pytest.approx(-23.8, abs=0.5)
    img = frame((0, 0))
    img[:400] = 5                                # three dots hidden: not enough to judge
    assert cc.marker_drift(img, known, None, None, None, None)["drift_mm"] is None
