#!/usr/bin/env python3
"""Where is the mallet?

A retroreflective marker sits on top of the mallet. Under the IR ring at
short exposure it reads as a bright blob alongside the six permanent field
markers; this finds it, rejects the known ones, and back-projects it
through the calibrated camera pose.

HEIGHT IS NOT OPTIONAL. The marker rides 67 mm above the playing surface,
and an elevated point projects AWAY from the camera nadir. Back-projecting
it onto the table plane instead of its own plane would put it up to ~46 mm
off near the table ends — larger than the whole calibration error budget.
That is why this is a separate step from the field-plane solve.

The measured point is the MARKER, which equals the mallet centre only if
the marker is centred on the mallet. Any offset shows up as a constant
lever-arm error that rotates with the mallet.

Primary use: tell the controller where the mallet actually is at startup,
instead of assuming it was placed at a nominal point. Prints the exact
`CAL x y` line to paste into the Teensy monitor.

Usage:
    python bin/track_mallet.py                 # one shot, prints CAL line
    python bin/track_mallet.py --watch         # continuous live readout
    python bin/track_mallet.py --image f.png   # offline, from a file
    python bin/track_mallet.py --selftest
"""

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "shared"))
import cdpr_geometry as geom  # noqa: E402
import tracking_defaults as tracking  # noqa: E402
from calibrate_extrinsics import (MARKER_Z_MM, MARKERS_FILE,  # noqa: E402
                                  find_glare, load_intrinsics,
                                  weighted_centroid)
from camera import Stream, backproject_pixels  # noqa: E402

CALIB_DIR = Path(__file__).resolve().parent.parent / "calib"

# Three retroreflectors on the paddle, on TWO different planes — each is
# back-projected onto its own, because an 18 mm height error skews the
# result rather than merely displacing it.
# Centre marker height. 65.0 is INFERRED optically, not calipered: with the
# arms at their measured 33.0, the two arms' orientation estimates agree to
# 0.10 deg here against 2.48 deg at the old 67.0, and arm_r lands within
# 0.5 mm of the calipered 26.5. Both criteria put it at 64-65.
#
# It reads as an orientation problem rather than a height one, which is why
# the UI complains about arms disagreeing: the centre and arm markers sit at
# different heights, so a wrong height parallax-shifts them differently and
# rotates the apparent cross. That sensitivity nearly doubled when the arms
# came down from 49 to 33, since the gap to the centre marker grew.
#
# Worth a caliper — it also shifts the measured paddle POSITION by ~0.8 mm,
# which is the reference every cable length is taken from at ENABLE.
#
# These notes describe the "standard" paddle. The heights themselves are per
# paddle: geom.PADDLES, selected by geom.ACTIVE_PADDLE.
MALLET_Z_MM = geom.PADDLE.centre_marker_z_mm  # centre marker, on top
# Height of the two side MARKERS, which is what back-projecting them needs.
# Measured 2026-08-16 (was 49.0 before the arms were lowered).
#
# Not the same number as the cable ATTACHMENT height, which is 32.7 — the
# markers sit 0.3 mm proud of it. Small, but they are distinct quantities and
# an earlier version of this comment claimed they were the same: use 33.0 for
# anything optical and 32.7 for anything about forces (the tipping threshold
# in fw/include/motion_profile.h is the latter).
#
# Consequences of the arms coming down, beyond the tracking fix:
#   * the paddle tips at a = g*r/h, so the threshold went 8000 -> 15120
#     mm/s^2 (0.82 g -> 1.54 g); h is the only lever that moves it
#   * the spool axes sit at 33.5, so the cables are now within ~1 mm of
#     horizontal. The planar cable model's error from ignoring z drops from
#     0.30 mm at a 400 mm span to under a micron.
ARM_Z_MM = geom.PADDLE.arm_marker_z_mm  # the two side markers
SPOOL_MARKER_Z_MM = 33.5  # retroreflectors on the four spool axes
ARM_SPAN_DEG = 90.0     # arms 0 and 3 are adjacent, so 90 deg apart
CLUSTER_PX = 60.0       # paddle markers sit within this of each other
# A blob this close to a known permanent marker IS that marker. Generous
# enough to cover projection error at the anchors, which sit outside the
# region the extrinsics were fitted on, and still far short of the ~35 px
# that separates the paddle's own markers from each other.
FIELD_REJECT_PX = 20.0
MIN_AREA = tracking.MIN_BLOB_AREA
MAX_AREA = tracking.MAX_BLOB_AREA
BORDER_PX = 40         # off-field reflections hug the frame edge


def load_pose():
    K, dist = load_intrinsics()
    f = CALIB_DIR / "extrinsics.npz"
    if not f.exists():
        sys.exit("extrinsics.npz missing — run calibrate_extrinsics.py first")
    d = np.load(f)
    if not MARKERS_FILE.exists():
        sys.exit(f"{MARKERS_FILE} missing — run calibrate_extrinsics.py first")
    with open(MARKERS_FILE) as fh:
        field = np.array(json.load(fh)["markers_mm"], dtype=np.float64)
    return K, dist, d["rvec"], d["tvec"], field


def field_marker_pixels(K, dist, rvec, tvec, field):
    """Where the permanent retroreflectors land, so we can ignore them.

    Both sets: the six on the playing surface AND the four on the spool
    axes. The spool markers are there so the anchors can be re-measured
    (vision/bin/measure_anchors.py), and blob-for-blob they are
    indistinguishable from a paddle marker — the mid-table pair in
    particular lands ~110 px inside the frame, well clear of the border
    filter that catches off-field junk. Left in, they get counted as paddle
    candidates and the pose solve returns nonsense.

    What separates them is that they are bolted down and their positions
    are known to well under a millimetre, so projecting them costs nothing
    and removes the ambiguity outright.
    """
    obj = np.vstack([
        np.hstack([np.asarray(field, float),
                   np.full((len(field), 1), MARKER_Z_MM)]),
        np.array([[geom.MOTOR_X[m], geom.MOTOR_Y[m], SPOOL_MARKER_Z_MM]
                  for m in range(len(geom.MOTOR_X))], dtype=float),
    ])
    px, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return px.reshape(-1, 2)


def find_candidates(img, known_px, *, threshold=tracking.THRESHOLD):
    """Bright blobs that are not glare, not a permanent marker, not an
    off-field edge reflection. Returns [(area, centroid), ...] brightest
    first."""
    mask = find_glare(img)
    work = img.copy()
    work[mask > 0] = 0
    thr = max(64, int(work.max()) // 2) if threshold is None else max(64, threshold)
    _, bw = cv2.threshold(work, thr, 255, cv2.THRESH_BINARY)
    n, lab, stats, cents = cv2.connectedComponentsWithStats(bw)

    out = []
    for j in range(1, n):
        area = stats[j, cv2.CC_STAT_AREA]
        if not (MIN_AREA <= area <= MAX_AREA):
            continue
        c = weighted_centroid(work, stats, j)
        c = cents[j] if c is None else c
        if not (BORDER_PX <= c[0] < img.shape[1] - BORDER_PX
                and BORDER_PX <= c[1] < img.shape[0] - BORDER_PX):
            continue
        if len(known_px) and np.min(np.linalg.norm(known_px - c,
                                                   axis=1)) < FIELD_REJECT_PX:
            continue  # one of the permanent field markers
        out.append((int(area), c))
    return sorted(out, key=lambda b: -b[0])


def solve_pose(cands, K, dist, rvec, tvec):
    """Centre, orientation and quality from the three paddle markers.

    Which blob is the centre is not assumed — every assignment is scored on
    two things the cross guarantees: the two arm markers sit at equal radius
    from the centre, and 90 deg apart. The wrong centre gets the angle badly
    wrong (about 50 deg), so this is unambiguous rather than a close call.
    """
    px = np.array([c[1] for c in cands])
    best = None
    for ci in range(3):
        ai, bi = [k for k in range(3) if k != ci]
        c = backproject_pixels(px[ci:ci + 1], K, dist, rvec, tvec,
                               MALLET_Z_MM)[0]
        arms = backproject_pixels(px[[ai, bi]], K, dist, rvec, tvec, ARM_Z_MM)
        r = [float(np.linalg.norm(a - c)) for a in arms]
        bear = [math.degrees(math.atan2(a[1] - c[1], a[0] - c[0])) for a in arms]
        inc = (bear[1] - bear[0] + 540) % 360 - 180
        score = abs(abs(inc) - ARM_SPAN_DEG) + 2 * abs(r[0] - r[1])
        if best is None or score < best["score"]:
            best = {"score": score, "centre": c, "arms": arms, "r": r,
                    "bear": bear, "inc": inc}

    # Arm 0 lies along theta, arm 3 along theta+90 (chirality -1). Try both
    # labellings; the right one has the two estimates agreeing.
    out = None
    for a0, a3 in ((0, 1), (1, 0)):
        t0 = best["bear"][a0]
        t3 = best["bear"][a3] - ARM_SPAN_DEG
        dis = (t0 - t3 + 540) % 360 - 180
        if out is None or abs(dis) < abs(out["disagree"]):
            out = {"theta": math.radians((t0 - dis / 2 + 360) % 360),
                   "disagree": dis, "arm0": a0}
    best.update(out)
    best["arm_r"] = float(np.mean(best["r"]))
    return best


def _drop_puck(cands, K, dist, rvec, tvec):
    """Remove the puck's four marker corners from a candidate list.

    Back-projects at the PUCK's marker height rather than the paddle's,
    because that is the plane the square is actually in and the tolerance the
    solver applies is only 5 mm. Returns the list unchanged when no square
    solves, so a table with no puck on it behaves exactly as before.

    Removes the corners UNCONDITIONALLY once a square solves, even if that
    leaves too few candidates for a paddle. Keeping them "because otherwise
    there is no paddle" is how the caller ends up reporting the puck AS the
    paddle -- which is exactly what happened when the puck was alone on the
    table: four corners, no other blobs, a compact cluster that sails through
    the spread check, and a pose 2 mm from the puck centre. No paddle is the
    correct answer there, and it is the answer a caller can act on.
    """
    from puck_markers import find_puck        # pure geometry, no camera

    pts = np.array([c[1] for c in cands], float)
    world = backproject_pixels(pts, K, dist, rvec, tvec,
                               geom.PUCK_MARKER_Z_MM)
    got = find_puck(world)
    if got is None:
        return cands
    drop = set(int(i) for i in got[2])
    return [c for i, c in enumerate(cands) if i not in drop]


def _match_triple(cands, K, dist, rvec, tvec):
    """Return every triple in `cands` that satisfies the strict paddle geometry.

    Requires the measured arm radius as well as the 90-degree orientation
    agreement and playing-area bounds so a stray reflection, glare blob, or
    incomplete puck cannot pass as the paddle.
    """
    from playing_area import inside_playing_area
    if len(cands) < 3:
        return []
    pts = np.array([c[1] for c in cands])
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    clustered = [c for c, count in zip(cands, (d <= CLUSTER_PX).sum(axis=1))
                 if count >= 3]
    if not 3 <= len(clustered) <= 32:
        return []
    matches = []
    for triple in itertools.combinations(clustered, 3):
        points = np.array([c[1] for c in triple])
        if np.max(np.linalg.norm(points[:, None] - points[None, :], axis=2)) > CLUSTER_PX:
            continue
        candidate = solve_pose(triple, K, dist, rvec, tvec)
        if (inside_playing_area(candidate['centre'], geom.MALLET_RADIUS_MM)[0] and
                abs(candidate['disagree']) <= 5 and
                max(abs(r - geom.ARM_MARKER_R_MM) for r in candidate['r']) <= 4 and
                abs(candidate['r'][0] - candidate['r'][1]) <= 3):
            matches.append(candidate)
    return matches


def locate(img, K, dist, rvec, tvec, field, cands=None, *, threshold=tracking.THRESHOLD):
    """Paddle pose in the grid frame, or None if it cannot be resolved.

    Returns (pose, note); pose is a dict with centre/theta, note flags
    anything the caller should not trust.

    `cands` lets a caller that wants MORE than the paddle out of one frame --
    the live view labels the puck and the player's mallet too -- run the
    thresholding and connected components once and pass the result in, rather
    than paying for a second pass over 1440x1080 to find the same blobs.
    """
    if cands is None:
        known = field_marker_pixels(K, dist, rvec, tvec, field)
        cands = find_candidates(img, known, threshold=threshold)
    pose, note = _locate_candidates(cands, K, dist, rvec, tvec)
    if pose is not None and note is None:
        return pose, note

    # At the far end the centre marker can peak at only ~150, leaving too
    # few pixels above the normal threshold for a valid blob. Recover using
    # the existing absolute brightness floor, without shrinking MIN_AREA or
    # guessing a missing marker from controller position / previous frames.
    known = field_marker_pixels(K, dist, rvec, tvec, field)
    from playing_area import filter_candidates
    dim = filter_candidates(find_candidates(img, known, threshold=64),
                            K, dist, rvec, tvec)
    if not 3 <= len(dim) <= 32:
        return pose, note
    dim = _drop_puck(dim, K, dist, rvec, tvec)
    dim = filter_candidates(dim, K, dist, rvec, tvec, robot_only=True)
    matches = _match_triple(dim, K, dist, rvec, tvec)
    if len(matches) == 1:
        matches[0]['recovered_dim_marker'] = True
        return matches[0], None
    if len(matches) > 1:
        return None, 'ambiguous paddle marker geometry at lower threshold'
    return pose, note


def _locate_candidates(cands, K, dist, rvec, tvec):
    """Normal-threshold solve, also kept separate for offline diagnostics."""
    from playing_area import filter_candidates, inside_playing_area
    cands = filter_candidates(cands, K, dist, rvec, tvec)
    if not cands:
        return None, "no paddle markers found — is it in frame and lit?"

    # Drop the PUCK before anything else. It used to carry a single marker and
    # so could never win a "most close neighbours" contest; it now carries
    # four in a square about 19 px on a side, which is comfortably inside
    # CLUSTER_PX and would beat the paddle's three. Identified by solving the
    # square rather than by size, and only removed when it actually solves.
    #
    # Tried unconditionally, NOT only when more than four blobs survive. That
    # guard looked like a cheap way to skip the work and instead disabled the
    # check in the case that needs it most: a puck alone on the table is
    # exactly four candidates, so the guard never fired and the solver
    # returned the puck as the paddle, 2 mm from the puck centre, with only a
    # 19.7-degree arm disagreement in the note to say anything was wrong.
    cands = _drop_puck(cands, K, dist, rvec, tvec)
    cands = filter_candidates(cands, K, dist, rvec, tvec, robot_only=True)
    if not cands:
        return None, "only the puck is on the table — no paddle markers"

    robot_cands = cands

    # Keep only the tight cluster: paddle markers are close together, stray
    # reflections are not.
    #
    # Picked by MUTUAL proximity, not by distance from the median of all
    # candidates. The median approach worked while the paddle was the only
    # loose reflector on the table; once a puck carrying its own marker
    # arrived, the median sat between paddle and puck and the three nearest
    # it could include the puck and drop a real arm — which surfaced as
    # "paddle markers span 137px" rather than as anything about the puck.
    #
    # Each paddle marker has the other two within CLUSTER_PX; a puck alone
    # has none. So take the candidate with the most close neighbours and
    # keep it with them.
    pts = np.array([c[1] for c in cands])
    if len(cands) >= 3:
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
        near = d <= CLUSTER_PX
        seed = int(near.sum(axis=1).argmax())
        keep = list(np.flatnonzero(near[seed]))
        if len(keep) > 3:      # keep the three tightest about the seed
            keep = sorted(keep, key=lambda j: d[seed, j])[:3]
        cands = [cands[i] for i in sorted(keep)]
        pts = np.array([c[1] for c in cands])

    pose, note = None, None
    if len(cands) < 3:
        if len(cands) == 1:
            xy = backproject_pixels(pts, K, dist, rvec, tvec, MALLET_Z_MM)[0]
            if not inside_playing_area(xy, geom.MALLET_RADIUS_MM)[0]:
                note = "paddle centre would overlap a railing"
            else:
                pose = {"centre": xy, "theta": None, "disagree": None,
                        "arm_r": None}
                note = ("only one paddle marker visible — position only, no "
                        "orientation")
        else:
            note = f"found {len(cands)} paddle markers, need 3"
    else:
        spread = float(np.max(np.linalg.norm(pts - pts.mean(axis=0), axis=1)))
        if spread > CLUSTER_PX:
            note = (f"paddle markers span {spread:.0f}px, wider than "
                    f"{CLUSTER_PX:.0f} — a stray reflector is probably "
                    "being counted")
        else:
            cand_pose = solve_pose(cands, K, dist, rvec, tvec)
            if not inside_playing_area(cand_pose["centre"],
                                       geom.MALLET_RADIUS_MM)[0]:
                note = "paddle centre would overlap a railing"
            else:
                pose = cand_pose
                if abs(pose["disagree"]) > 5.0:
                    note = (f"the two arms disagree on orientation by "
                            f"{pose['disagree']:.1f} deg — check the marker "
                            f"heights ({MALLET_Z_MM:.0f}/{ARM_Z_MM:.0f} mm)")

    if pose is not None and note is None:
        return pose, None

    # A stray glare blob near the paddle (or an incomplete puck cluster
    # elsewhere on the table) can steal one slot in the greedy 3-blob pick
    # and make the arms appear to disagree. Fall back to a geometry-verified
    # triple search over the normal-threshold candidates; still refuse when
    # zero or more than one valid paddle triangle exists.
    if len(robot_cands) > 3:
        matches = _match_triple(robot_cands, K, dist, rvec, tvec)
        if len(matches) == 1:
            return matches[0], None
        if len(matches) > 1:
            return None, "ambiguous paddle marker geometry"

    return pose, note


def report(pose, note, K, dist, rvec, tvec):
    xy = pose["centre"]
    if note:
        print(f"  NOTE: {note}")
    print(f"\npaddle centre ({xy[0]:.1f}, {xy[1]:.1f}) mm, grid frame")
    if pose["theta"] is not None:
        print(f"orientation   {math.degrees(pose['theta']):.2f} deg"
              f"   (arms agree to {abs(pose['disagree']):.2f} deg, "
              f"marker radius {pose['arm_r']:.2f} mm)")
    R, _ = cv2.Rodrigues(rvec)
    C = (-R.T @ tvec.reshape(3, 1)).ravel()
    r = float(np.hypot(xy[0] - C[0], xy[1] - C[1]))
    print(f"  height sensitivity here: {r / (C[2] - MALLET_Z_MM):.2f} mm of "
          f"position per mm of height error")
    print("\nPaste into the Teensy monitor to zero the controller here:")
    if pose["theta"] is None:
        print(f"  CAL {xy[0]:.1f} {xy[1]:.1f}")
    else:
        print(f"  CAL {xy[0]:.1f} {xy[1]:.1f} {math.degrees(pose['theta']):.2f}")


def measure(image=None, n_frames=5, *, exposure=tracking.EXPOSURE_US,
            gain=tracking.GAIN_DB, threshold=tracking.THRESHOLD):
    """Measure the mallet once. Returns (x_mm, y_mm).

    Importable entry point for callers that need the startup position —
    notably the web server, which must not assume the mallet is parked at
    the centre of the robot half. Raises RuntimeError if it cannot get a
    confident reading, because a wrong starting position offsets every
    subsequent command by that error.

    NOTE: this opens the camera, and only one process can hold the
    Spinnaker device. Call it while nothing else is streaming.
    """
    K, dist, rvec, tvec, field = load_pose()
    if image is not None:
        img = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f"cannot read {image}")
    else:
        s = Stream(exposure, gain)
        try:
            frames = [f.astype(np.float32) for f in
                      (s.grab() for _ in range(n_frames)) if f is not None]
        finally:
            s.close()
        if not frames:
            raise RuntimeError("no frames from the camera")
        img = np.clip(np.mean(frames, axis=0), 0, 255).astype(np.uint8)
    pose, note = locate(img, K, dist, rvec, tvec, field, threshold=threshold)
    if pose is None:
        raise RuntimeError(note)
    if note:
        raise RuntimeError(
            "ambiguous paddle detection, refusing to guess: " + note)
    return (float(pose["centre"][0]), float(pose["centre"][1]),
            float(pose["theta"]))


def run_once(image, K, dist, rvec, tvec, field):
    if image:
        img = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        if img is None:
            sys.exit(f"cannot read {image}")
    else:
        s = Stream()
        try:
            frames = []
            for _ in range(5):
                f = s.grab()
                if f is not None:
                    frames.append(f.astype(np.float32))
            if not frames:
                sys.exit("no frames from the camera")
            # Average a few: the marker is static during calibration and
            # this cuts centroid noise without costing anything.
            img = np.clip(np.mean(frames, axis=0), 0, 255).astype(np.uint8)
        finally:
            s.close()
    pose, note = locate(img, K, dist, rvec, tvec, field)
    if pose is None:
        sys.exit(f"  {note}")
    report(pose, note, K, dist, rvec, tvec)


def run_watch(K, dist, rvec, tvec, field):
    s = Stream()
    print("live mallet tracking — Ctrl+C to stop\n")
    last = time.time()
    fps = 0.0
    try:
        while True:
            img = s.grab()
            if img is None:
                continue
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(1e-6, now - last)
            last = now
            pose, note = locate(img, K, dist, rvec, tvec, field)
            if pose is None:
                sys.stdout.write(f"\r  {note:<78}")
            else:
                xy = pose["centre"]
                th = ("     ---" if pose["theta"] is None
                      else f"{math.degrees(pose['theta']):7.2f}")
                sys.stdout.write(
                    f"\r  x {xy[0]:8.1f}  y {xy[1]:8.1f} mm   theta {th} deg"
                    f"   {fps:5.1f} fps" + ("  (!)" if note else "     "))
            sys.stdout.flush()
    except KeyboardInterrupt:
        print()
    finally:
        s.close()


def selftest():
    """Render the three paddle markers at a known pose and recover it."""
    global ARM_Z_MM
    K, dist, rvec, tvec, field = load_pose()
    truth_xy = np.array([1400.0, 380.0])
    truth_th = math.radians(122.0)
    arm_r = 25.0

    img = np.zeros((1080, 1440), np.uint8)
    for p in field_marker_pixels(K, dist, rvec, tvec, field):
        cv2.circle(img, tuple(np.round(p).astype(int)), 4, 200, -1)

    def stamp(xy, z):
        pr, _ = cv2.projectPoints(np.array([[xy[0], xy[1], z]]), rvec, tvec,
                                  K, dist)
        cv2.circle(img, tuple(np.round(pr.reshape(2)).astype(int)), 3, 220, -1)

    stamp(truth_xy, MALLET_Z_MM)
    for lbl, ang in ((0, truth_th), (3, truth_th + math.pi / 2)):
        stamp(truth_xy + arm_r * np.array([math.cos(ang), math.sin(ang)]),
              ARM_Z_MM)

    pose, note = locate(img, K, dist, rvec, tvec, field)
    assert pose is not None, f"paddle not found: {note}"
    e_xy = float(np.linalg.norm(pose["centre"] - truth_xy))
    e_th = abs(math.degrees(pose["theta"] - truth_th))
    e_th = min(e_th, 360 - e_th)
    print(f"selftest: centre error {e_xy:.2f} mm, orientation error "
          f"{e_th:.2f} deg, arm radius {pose['arm_r']:.2f} (truth {arm_r})")
    assert e_xy < 2.0, f"centre error {e_xy:.2f} mm"
    assert e_th < 3.0, f"orientation error {e_th:.2f} deg"
    assert note is None, f"unexpected note: {note}"

    # Orientation turns out to be ROBUST to the arm height — both arms
    # shift together, so the bearing barely rotates. What the height does
    # move is the apparent arm radius, which makes that radius the useful
    # cross-check: caliper the real thing and compare.
    r_at = {}
    keep = ARM_Z_MM
    try:
        for z in (ARM_Z_MM, MALLET_Z_MM):
            ARM_Z_MM = z
            r_at[z] = locate(img, K, dist, rvec, tvec, field)[0]["arm_r"]
    finally:
        ARM_Z_MM = keep
    drift = abs(r_at[MALLET_Z_MM] - r_at[keep])
    print(f"selftest: assuming the arms sit on the centre plane instead "
          f"shifts the measured radius {r_at[keep]:.2f} -> "
          f"{r_at[MALLET_Z_MM]:.2f} mm ({drift:.2f})")
    assert drift > 1.0, "arm height is not affecting the radius — suspect"
    print("selftest PASSED")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true", help="continuous readout")
    ap.add_argument("--image", help="read a saved frame instead of the camera")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    K, dist, rvec, tvec, field = load_pose()
    if args.watch:
        run_watch(K, dist, rvec, tvec, field)
    else:
        run_once(args.image, K, dist, rvec, tvec, field)


if __name__ == "__main__":
    main()
