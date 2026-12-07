"""Camera pose: is it still right, and re-solving it from the web UI.

The camera's pose over the table (`vision/calib/extrinsics.*`) is solved from
the six permanent retroreflectors on the table. The mount moves: the markers
had drifted 9-12 px by 2026-11-18 and another 13-17 px (23-26 mm in table y)
by 2026-12-06. Everything hangs off that pose. The drives take their
reference from the camera's mallet position at enable, so a 24 mm error made
the controller pull the top cables tight and leave the bottom ones slack, and
it was first read as wrong motor positions.

Two things here:

`marker_drift`   how far the six markers sit from where the current pose
                 puts them, from any tracker frame. The camera service runs
                 it about once a second and the UI warns when it grows.
`recalibrate`    what `vision/bin/calibrate_extrinsics.py --capture` does,
                 run for the UI: stop the tracker (one program can hold the
                 camera), capture, solve, keep the result only if it passes
                 the script's own held-out check, put the old files back
                 otherwise, start the tracker again.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CALIB_DIR = REPO / "vision" / "calib"
SCRIPT = REPO / "vision" / "bin" / "calibrate_extrinsics.py"
LOG_DIR = REPO / "logs" / "camera_calibration"
FILES = ("extrinsics.json", "extrinsics.npz", "glare_mask.png", "markers.json")

N_FIELD_MARKERS = 6
SEARCH_PX = 40                # a marker further than this from its place is not found
MIN_CONTRAST = 40             # peak over the local background, grey levels
WARN_MM = 5.0                 # the UI asks for a recalibration from here
MIN_SEEN = 4                  # markers needed before the drift is reported
FRAMES = 8
MAX_HELD_OUT_MM = 3.0         # the stripe markers' x error (1.4-1.6 mm on a good solve)
MAX_RMS_PX = 1.0              # reprojection of the four fitted corners (0.3-0.5)

_LOCK = threading.Lock()


def _centroid(img, cx: float, cy: float):
    h, w = img.shape[:2]
    x0, x1 = int(max(0, cx - SEARCH_PX)), int(min(w, cx + SEARCH_PX))
    y0, y1 = int(max(0, cy - SEARCH_PX)), int(min(h, cy + SEARCH_PX))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    win = img[y0:y1, x0:x1].astype(np.float32)
    bg = float(np.median(win))
    py, px = np.unravel_index(int(np.argmax(win)), win.shape)
    peak = float(win[py, px])
    if peak - bg < MIN_CONTRAST:
        return None
    a0, b0 = max(0, py - 7), max(0, px - 7)
    cell = win[a0:py + 8, b0:px + 8]
    weight = np.clip(cell - bg - 0.3 * (peak - bg), 0.0, None)
    total = float(weight.sum())
    if total <= 0:
        return None
    yy, xx = np.mgrid[:cell.shape[0], :cell.shape[1]]
    return (float((weight * xx).sum() / total) + b0 + x0,
            float((weight * yy).sum() / total) + a0 + y0)


def marker_drift(img, known_px, K, dist, rvec, tvec) -> dict:
    """Where the table's markers are against where the pose says they are.

    `known_px` is `track_mallet.field_marker_pixels(...)`; its first six are
    the markers on the playing surface. A marker under a hand or the mallet
    is simply not counted.
    """
    from camera import backproject_pixels

    shifts_mm, shifts_px = [], []
    for kx, ky in np.asarray(known_px, float)[:N_FIELD_MARKERS, :2]:
        hit = _centroid(img, kx, ky)
        if hit is None:
            continue
        seen, expected = backproject_pixels(np.array([hit, (kx, ky)], float), K, dist, rvec, tvec, 0.0)[:, :2]
        shifts_mm.append(seen - expected)
        shifts_px.append((hit[0] - kx, hit[1] - ky))
    out = {"markers_seen": len(shifts_mm), "drift_mm": None, "shift_mm": None, "drift_px": None, "stale": False}
    if len(shifts_mm) >= MIN_SEEN:
        mm, px = np.array(shifts_mm), np.array(shifts_px)
        out["drift_mm"] = round(float(np.median(np.hypot(mm[:, 0], mm[:, 1]))), 1)
        out["shift_mm"] = [round(float(v), 1) for v in np.median(mm, axis=0)]
        out["drift_px"] = round(float(np.median(np.hypot(px[:, 0], px[:, 1]))), 1)
        out["stale"] = bool(out["drift_mm"] >= WARN_MM)
    return out


def calibration_date() -> str | None:
    try:
        return json.loads((CALIB_DIR / "extrinsics.json").read_text()).get("date")
    except (OSError, ValueError):
        return None


def parse_report(text: str) -> dict:
    """The numbers the UI shows, out of calibrate_extrinsics.py's output."""
    def number(pattern):
        m = re.search(pattern, text)
        return float(m.group(1)) if m else None

    counts = [int(n) for n in re.findall(r": (\d+) markers", text)]
    drift = re.search(r"drift ([\d.]+)-([\d.]+)px", text)
    return {
        "frames": len(counts),
        "markers": min(counts) if counts else 0,
        "held_out_mm": number(r"worst held-out error:\s*([\d.]+) mm"),
        "rms_px": number(r"reprojection RMS ([\d.]+) px"),
        "moved_px": [float(drift.group(1)), float(drift.group(2))] if drift else None,
        "saved": "saved" in text and "extrinsics.npz" in text,
    }


def judge(report: dict, returncode: int) -> str | None:
    """None when the new pose may be kept, else why not, in the UI's words."""
    if returncode != 0 or not report["saved"]:
        return ("the solve did not finish. Usually a marker is hidden: clear the table of hands, "
                "pucks and mallets near its corners and centre line and try again")
    if report["markers"] < N_FIELD_MARKERS:
        return f"only {report['markers']} of the 6 table markers were found in some frame"
    if report["held_out_mm"] is None or report["held_out_mm"] > MAX_HELD_OUT_MM:
        return (f"the centre-stripe check is {report['held_out_mm']} mm (limit {MAX_HELD_OUT_MM:.0f}); "
                "a marker was probably mistaken for something else")
    if report["rms_px"] is None or report["rms_px"] > MAX_RMS_PX:
        return f"the corner markers fit to {report['rms_px']} px (limit {MAX_RMS_PX:.0f})"
    return None


def recalibrate(vision, frames: int = FRAMES, run=subprocess.run, calib_dir: Path = CALIB_DIR,
                log_dir: Path = LOG_DIR, settle_s: float = 1.0) -> dict:
    """Capture and re-solve. Returns {ok, text, ...}; the old pose is kept on any failure."""
    if not _LOCK.acquire(blocking=False):
        return {"ok": False, "error": "a camera calibration is already running"}
    try:
        was_running = bool(vision.running)
        vision.stop()
        time.sleep(settle_s)                         # the device takes a moment to be released
        calib_dir, log_dir = Path(calib_dir), Path(log_dir)
        backup = {name: (calib_dir / name).read_bytes() for name in FILES if (calib_dir / name).exists()}
        stamp = time.strftime("%Y%m%d-%H%M%S")
        shots = log_dir / stamp
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            proc = run([sys.executable, str(SCRIPT), "--capture", str(frames), "--shots-dir", str(shots)],
                       cwd=str(REPO), capture_output=True, text=True, timeout=120)
            text, code = (proc.stdout or "") + (proc.stderr or ""), proc.returncode
        except subprocess.TimeoutExpired as e:
            text, code = f"{e.stdout or ''}\ntimed out after 120 s (is another program holding the camera?)", 1
        except OSError as e:
            text, code = f"{type(e).__name__}: {e}", 1
        report = parse_report(text)
        problem = judge(report, code)
        if problem:
            for name, data in backup.items():        # the script writes as it goes
                (calib_dir / name).write_bytes(data)
        (log_dir / f"{stamp}.log").write_text(text + (f"\nREJECTED: {problem}\n" if problem else "\nKEPT\n"))
        if was_running:
            vision.start()
        result = {"ok": problem is None, "log": str(log_dir / f"{stamp}.log"), **report}
        if problem:
            result["error"] = f"Camera calibration not changed: {problem}."
        else:
            moved = report["moved_px"]
            result["text"] = (
                f"Camera recalibrated from {report['frames']} frames. "
                + (f"The table markers had moved {moved[0]:.0f}-{moved[1]:.0f} px since the last calibration. " if moved else "")
                + f"Centre-stripe check {report['held_out_mm']:.1f} mm, corner fit {report['rms_px']:.2f} px.")
        return result
    finally:
        _LOCK.release()
