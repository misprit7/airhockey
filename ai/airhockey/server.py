"""FastAPI WebSocket server for real-time visualization and replay."""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from pathlib import Path

import numpy as np
from fastapi.responses import StreamingResponse
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import HTMLResponse

from airhockey.dynamics import (ACTION_DT, DelayedDynamics, HardwareDynamics,  # noqa: F401
                                ProfileDynamics,
                                IdealDynamics, table_mm_to_sim)
from airhockey.env import AirHockeyEnv
from airhockey.follow_test import FollowTest, format_summary
from airhockey.recorder import Recorder
from airhockey.robot_session import SESSION as ROBOT, difficulty_modes
from airhockey.vision_service import SERVICE as VISION

app = FastAPI()


@app.on_event("startup")
def _start_master_idle_watch():
    # An unused motor controller shuts itself down. At startup, not import:
    # a test that imports this module must never stop the table's controller.
    ROBOT.start_idle_watch()


WEB_DIR = Path(__file__).parent / "web"
RECORDINGS_DIR = Path(__file__).parent.parent / "recordings"
RECORDINGS_DIR.mkdir(exist_ok=True)


# Table sessions (the real robot's logs, replayed beside the simulator) live
# in their own small app; mounted here so the UI is one address. It still
# runs standalone on 8422 (python -m airhockey.replay_server).
from airhockey.replay_server import app as _sessions_app  # noqa: E402

app.mount("/sessions", _sessions_app)


@app.get("/")
async def index():
    return HTMLResponse((WEB_DIR / "index.html").read_text())


@app.get("/app.js")
async def app_js():
    return HTMLResponse(
        (WEB_DIR / "app.js").read_text(),
        media_type="application/javascript",
    )


@app.get("/style.css")
async def style_css():
    return HTMLResponse(
        (WEB_DIR / "style.css").read_text(),
        media_type="text/css",
    )


@app.get("/robot.js")
async def robot_js():
    return HTMLResponse((WEB_DIR / "robot.js").read_text(),
                        media_type="application/javascript")


@app.get('/motor-load.js')
async def motor_load_js():
    return HTMLResponse((WEB_DIR / 'motor-load.js').read_text(),
                        media_type='application/javascript')


@app.get('/api/motor-load')
async def motor_load_status():
    from airhockey.motor_load import latest_snapshot
    return await asyncio.to_thread(latest_snapshot, WEB_DIR.parents[2] / 'logs/motor_load')


# ── The table: slack take-up and the AI (airhockey/robot_session.py) ──────
# The only routes here that can make the robot move are the two POSTs that
# start something. Each needs {"confirm": true} in its body, which the
# buttons send; there is no dialog (removed 2026-11-18), the field only keeps
# a stray bare POST from starting the robot.


@app.get("/api/robot")
async def robot_status():
    status = await asyncio.to_thread(ROBOT.status)
    try:
        status["modes"] = difficulty_modes()
    except Exception as e:      # noqa: BLE001 — a broken registry must not hide the status
        status["modes"], status["modes_error"] = [], str(e)
    return status


def _robot_action(action, *args):
    try:
        action(*args)
    except (RuntimeError, ValueError, OSError) as e:
        return {"ok": False, "error": str(e), **ROBOT.status()}
    return {"ok": True, **ROBOT.status()}


@app.post("/api/robot/takeup")
async def robot_takeup(body: dict):
    if body.get("confirm") is not True:
        return {"ok": False, "error": "not confirmed"}
    return await asyncio.to_thread(_robot_action, ROBOT.start_takeup)


@app.post("/api/robot/takeup/stop")
async def robot_takeup_stop():
    return await asyncio.to_thread(_robot_action, ROBOT.stop_takeup)


@app.post("/api/robot/master/stop")
async def robot_master_stop():
    """Shut down a motor controller this UI started (drives de-energize)."""
    return await asyncio.to_thread(_robot_action, ROBOT.stop_master)


@app.post("/api/robot/ai/start")
async def robot_ai_start(body: dict):
    if body.get("confirm") is not True:
        return {"ok": False, "error": "not confirmed"}
    try:
        difficulty, tension = str(body["difficulty"]), float(body.get("tension_mm", 1.5))
    except (KeyError, TypeError, ValueError):
        return {"ok": False, "error": "difficulty and tension_mm are required"}
    args = [difficulty, tension, body.get("film") is True]
    if "shot_mode" in body and body["shot_mode"] is not None:
        args.append(str(body["shot_mode"]))
    return await asyncio.to_thread(_robot_action, ROBOT.start_ai, *args)


@app.post("/api/robot/ai/stop")
async def robot_ai_stop():
    return await asyncio.to_thread(_robot_action, ROBOT.stop_ai)


@app.get("/training")
async def training_page():
    return HTMLResponse((WEB_DIR / "training.html").read_text())


@app.get("/training/reports/{day}")
async def training_report(day: str):
    if not re.fullmatch(r"[0-9]{8}", day):
        raise HTTPException(status_code=404, detail="Training report not found")
    path = WEB_DIR / f"training-report-{day}.html"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Training report not found")
    return HTMLResponse(path.read_text())


@app.get("/training.js")
async def training_js():
    return HTMLResponse((WEB_DIR / "training.js").read_text(), media_type="application/javascript")


@app.get("/training.css")
async def training_css():
    return HTMLResponse((WEB_DIR / "training.css").read_text(), media_type="text/css")


_TRAINING_LOCK = asyncio.Lock()
_TRAINING_CACHE = None
_TRAINING_CACHE_AT = 0.0


@app.get("/api/training")
async def training_overview():
    global _TRAINING_CACHE, _TRAINING_CACHE_AT
    from airhockey.training_status import training_status
    # Coalesce simultaneous browser polls. Repeated full history scans otherwise
    # compete for the GIL and can outlive the polling interval.
    async with _TRAINING_LOCK:
        if _TRAINING_CACHE is None or time.monotonic() - _TRAINING_CACHE_AT > 3:
            _TRAINING_CACHE = await asyncio.to_thread(training_status, WEB_DIR.parents[2])
            _TRAINING_CACHE_AT = time.monotonic()
        return _TRAINING_CACHE


RECORDINGS_INDEX_CACHE = WEB_DIR.parents[2] / "logs" / "recordings_index.json"


@app.get("/api/recordings")
async def list_recordings():
    """Every simulated game with what the replay menu shows and groups by:
    who played, what kind of game, the model version or run, score, date
    (airhockey/recording_index.py). Off the event loop: the first call after
    new files appear parses them."""
    from airhockey.recording_index import list_recordings as build
    return await asyncio.to_thread(build, RECORDINGS_DIR, RECORDINGS_INDEX_CACHE)


@app.get("/api/recordings/{filename}")
async def get_recording(filename: str):
    path = RECORDINGS_DIR / filename
    if not path.exists():
        return {"error": "not found"}
    # Replace literal NaN/Infinity/-Infinity tokens with null during parse so
    # the response is JSON-spec compliant (Starlette uses allow_nan=False).
    data = json.loads(path.read_text(), parse_constant=lambda _c: None)
    # Convert columnar format to row format for frontend
    if isinstance(data, dict) and "columns" in data:
        fields = data["fields"]
        columns = data["columns"]
        n = len(columns[fields[0]])
        frames = [{f: columns[f][i] for f in fields} for i in range(n)]
        metadata = data.get("metadata")
        return {"frames": frames, "metadata": metadata}
    # Old row-based format (no metadata)
    return {"frames": data, "metadata": None}


@app.get("/api/geometry")
async def geometry():
    """The canonical geometry, for the browser to draw the state view with.

    Served rather than duplicated in JS on purpose: shared/cdpr_geometry.py
    is the one Python copy of the header, and a fourth transcription in the
    front end is exactly the drift the shared header exists to prevent.
    """
    import sys as _sys
    from pathlib import Path as _P
    _sys.path.insert(0, str(_P(__file__).resolve().parents[2] / "shared"))
    import cdpr_geometry as g

    return {
        "grid": {"x": g.GRID_X_MM, "y": g.GRID_Y_MM},
        "rails": {"min_x": g.RAIL_MIN_X, "max_x": g.RAIL_MAX_X,
                  "min_y": g.RAIL_MIN_Y, "max_y": g.RAIL_MAX_Y},
        "centerline_x": g.CENTERLINE_X,
        "workspace": {"min_x": g.WS_MIN_X, "max_x": g.WS_MAX_X,
                      "min_y": g.WS_MIN_Y, "max_y": g.WS_MAX_Y},
        "motors": [{"x": g.MOTOR_X[m], "y": g.MOTOR_Y[m]} for m in range(4)],
        "home": {"x": g.HOME_X, "y": g.HOME_Y},
        "attach_r": g.ATTACH_R_MM,
        "attach_chirality": g.ATTACH_CHIRALITY,
        "nominal_theta_deg": math.degrees(g.MALLET_THETA_RAD),
        "spool_radius": g.SPOOL_RADIUS_MM,
    }


@app.get("/camera/unproject")
async def camera_unproject(z: float = 0.0):
    """Grid mapping the tracker view to table mm, for the cursor readout."""
    from airhockey.vision_service import unproject_grid
    try:
        return unproject_grid(z=z)
    except Exception as e:                       # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


@app.get("/api/agents")
async def list_agents():
    """Trained checkpoints the sim tab can load as a player."""
    from airhockey.policy_loader import list_checkpoints
    return list_checkpoints()


@app.get("/camera/status")
async def camera_status():
    return VISION.status()


@app.post("/api/camera/calibrate")
async def camera_calibrate():
    """Re-solve the camera pose from the table's markers (the Views panel's
    "Recalibrate camera"). Refused while anything is using the mallet's camera
    position: the drives' reference must not move under an enabled robot."""
    from airhockey import camera_calibration
    if ROBOT.hardware_ui > 0:
        return {"ok": False, "error": "Turn Hardware off first: the robot is using the camera's mallet position."}
    if ROBOT.ai_running():
        return {"ok": False, "error": "Stop the AI first: it is using the camera."}
    if ROBOT.status()["takeup"].get("state") == "running":
        return {"ok": False, "error": "Wait for the slack take-up to finish."}
    result = await asyncio.to_thread(camera_calibration.recalibrate, VISION)
    return {**result, "camera": VISION.status()}


@app.post("/camera/{action}")
async def camera_control(action: str):
    """start/stop the camera. It is not started automatically: only one
    process can hold the Spinnaker device, so grabbing it unasked would
    break every other vision tool."""
    if action == "start":
        VISION.start()
        for _ in range(40):                      # let it produce a frame
            if VISION.frame_jpeg() or VISION.error:
                break
            await asyncio.sleep(0.05)
    elif action == "stop":
        VISION.stop()
    else:
        return {"ok": False, "error": f"unknown action {action}"}
    return VISION.status()


@app.get("/camera/stream")
async def camera_stream():
    """MJPEG. An <img> consumes this natively — no polling in the UI."""
    async def frames():
        blank = 0
        while VISION.running and blank < 100:
            jpg = VISION.frame_jpeg()
            if jpg is None:
                blank += 1
                await asyncio.sleep(0.05)
                continue
            blank = 0
            yield (b"--f\r\nContent-Type: image/jpeg\r\n"
                   b"Content-Length: " + str(len(jpg)).encode()
                   + b"\r\n\r\n" + jpg + b"\r\n")
            await asyncio.sleep(1.0 / 15)
    return StreamingResponse(frames(),
                             media_type="multipart/x-mixed-replace; boundary=f")


def _camera_objects():
    """The real puck and the player's mallet, in SIM coordinates.

    Under `cam_` names so they can never be mistaken for the simulated puck.
    Only sent in CONTROL mode, where no world is being simulated and there is
    therefore nothing for them to contradict — drawing a camera puck next to a
    physics puck in sim mode would be two pucks and no way to tell which one
    the game believes in.

    Empty when the camera is not running. The camera is never started
    automatically: only one process can hold the Spinnaker device, so grabbing
    it unasked would break record_puck.py and every other vision tool.
    """
    if not VISION.running:
        return {}
    out = {}
    p = VISION.latest_puck()
    if p:
        sx, sy = table_mm_to_sim(p["x"], p["y"])
        out["cam_puck_x"] = round(sx, 4)
        out["cam_puck_y"] = round(sy, 4)
        out["cam_puck_n"] = p["n"]
    q = VISION.latest_player()
    if q:
        sx, sy = table_mm_to_sim(q["x"], q["y"])
        out["cam_player_x"] = round(sx, 4)
        out["cam_player_y"] = round(sy, 4)
    return out


@app.websocket("/ws/live")
async def live_game(ws: WebSocket):
    """Run a live game and stream frames to the client."""
    await ws.accept()

    use_instant = False
    use_hardware = False
    ui_mode = "control"     # "control" | "sim"; replay never reaches here

    # Who drives each paddle in SIM mode. Each side is one of:
    #   {"kind": "human"}                       the mouse
    #   {"kind": "rule",  "rule": "idle"|...}   a scripted policy
    #   {"kind": "agent", "run": "<run name>"}  a trained checkpoint
    # Any pairing goes: play the robot against a checkpoint, watch two
    # checkpoints fight, put a rule on either side. Control mode ignores all
    # of this -- there is no world there, only the machine.
    players = {
        "agent": {"kind": "human"},
        "opponent": {"kind": "rule", "rule": "follow"},
    }
    # Loaded checkpoints, cached per run name: loading costs seconds (torch,
    # CUDA, weights), switching back and forth should not.
    policy_cache: dict[str, object] = {}
    agent_t0 = True     # first act() after a load/reset warm-starts nothing
    opp_t0 = True

    def _policy(run_name):
        return policy_cache[run_name]
    hardware_dynamics = None
    follow_test = None      # airhockey.follow_test.FollowTest while it runs
    ring_restore = None     # (speed, accel) to put back after a ring test

    def _testing():
        return follow_test is not None and follow_test.running
    # The UI drives the SAME control law the Teensy runs, so what you see
    # dragging the mouse is what the machine will do -- jerk-limited, with the
    # firmware's parking rule. A first-order lag looked close and was not.
    agent_dynamics = ProfileDynamics()
    env = AirHockeyEnv(
        agent_dynamics=agent_dynamics,
        opponent_policy="follow",
        record=True,
        # 100 Hz: the measured 7.7 ms loop latency is shorter than a 60 Hz
        # step, so at 60 the delay cannot be represented at all.
        action_dt=ACTION_DT,
        # A moving start, as in training: the robot's box does not include
        # the table centre, so a puck parked dead centre is unreachable and
        # the game never begins. Also re-enables the stuck-puck relaunch.
        still_puck=False,
    )
    obs, info = env.reset()
    simulation_workspace = dict(env._ws)

    cfg = env.table_config
    await ws.send_json({
        "type": "config",
        "width": cfg.width,
        "height": cfg.height,
        "puck_radius": cfg.puck_radius,
        "paddle_radius": cfg.paddle_radius,
        "goal_width": cfg.goal_width,
    })

    target_x = cfg.width / 2
    target_y = cfg.height * 0.15

    try:
        while True:
            # Drain all pending messages, keeping only the latest mouse position.
            try:
                while True:
                    msg = await asyncio.wait_for(ws.receive_json(), timeout=0.001)
                    msg_type = msg.get("type")
                    if msg_type == "move":
                        target_x = msg["x"]
                        target_y = msg["y"]
                    elif msg_type == "save":
                        recording = env.get_recording()
                        if recording:
                            rec = Recorder()
                            rec._current = recording
                            ts = int(time.time())
                            rec.save(RECORDINGS_DIR / f"game_{ts}.json")
                            await ws.send_json({"type": "saved", "name": f"game_{ts}"})
                    elif msg_type == "toggle_physics":
                        use_instant = not use_instant
                        if use_instant:
                            env.agent_dynamics = IdealDynamics()
                        else:
                            env.agent_dynamics = ProfileDynamics()
                        env.agent_dynamics.reset(
                            env.engine.state.paddle_agent.x,
                            env.engine.state.paddle_agent.y,
                        )
                        await ws.send_json({"type": "physics_mode", "instant": use_instant})
                    elif msg_type == "toggle_hardware":
                        hardware_error = None
                        use_hardware = not use_hardware
                        if use_hardware:
                            try:
                                # The master serves one client; say who has it
                                # rather than letting the connect time out.
                                if ROBOT.ai_running():
                                    raise RuntimeError("the AI is running; stop it first")
                                if ROBOT.status()["takeup"].get("state") == "running":
                                    raise RuntimeError("slack take-up is running; wait for it")
                                # Nobody has to start the motor controller by
                                # hand: launch it if it is not running.
                                # Launching energizes nothing.
                                await asyncio.to_thread(ROBOT.ensure_master)

                                # Take up cable slack first, every time
                                # (the user's request, 2026-11-18; Start AI
                                # already does). Its own short connection,
                                # closed before the mallet is measured: the
                                # master serves one client, and winding in
                                # slack can slide the mallet.
                                def _take_up():
                                    from airhockey.hardware import CDPRClient
                                    client = CDPRClient()
                                    client.connect()
                                    try:
                                        return client.take_up_slack()
                                    finally:
                                        client.close()
                                took = await asyncio.to_thread(_take_up)
                                print("  HW: slack taken up, wound in "
                                      + " ".join(f"{v:.1f}" for v in took["wound_mm"]) + " mm")
                                tension_mm = float(msg.get('tension_mm', 1.5))
                                if not math.isfinite(tension_mm) or not 0 <= tension_mm <= 6:
                                    raise ValueError('Startup pretension must be between 0 and 6 mm')
                                # Measure where the mallet ACTUALLY is before
                                # energizing. Assuming it sits at the centre
                                # of the robot half offsets every subsequent
                                # command by however wrong that guess was, so
                                # this fails closed rather than guessing.
                                import sys as _sys
                                from pathlib import Path as _P
                                _sys.path.insert(0, str(
                                    _P(__file__).resolve().parents[2]
                                    / "vision" / "bin"))
                                import track_mallet as _tm

                                import math as _math
                                live = VISION.latest_pose()
                                if live is not None:
                                    mx, my, mth = live
                                elif VISION.running:
                                    raise RuntimeError(
                                        "Camera has no fresh paddle pose; restore "
                                        "paddle tracking before enabling hardware")
                                else:
                                    mx, my, mth = _tm.measure()
                                cal_pose = (mx, my, _math.degrees(mth))
                                print(f"  HW: paddle measured at "
                                      f"({mx:.1f}, {my:.1f}) mm, "
                                      f"{cal_pose[2]:.2f} deg")
                                hardware_dynamics = HardwareDynamics(
                                    sim_width=cfg.width,
                                    sim_height=cfg.height,
                                    cal_pose_mm=cal_pose,
                                    tension_mm=tension_mm,
                                )
                                # Target the paddle where it ALREADY IS, not
                                # the middle of the workspace. Enabling used
                                # to command a move to HOME the instant the
                                # drives came up — so the first thing the rig
                                # ever did was move, before anyone had asked
                                # it to and before there was any chance to
                                # see whether it was going to behave. Now
                                # nothing is commanded until you click, which
                                # also makes "does it misbehave while merely
                                # energized?" a question you can answer.
                                sx, sy = hardware_dynamics._mm_to_sim(mx, my)
                                env.agent_dynamics = hardware_dynamics
                                env._ws = hardware_dynamics.workspace_in_sim()
                                env.agent_dynamics.reset(sx, sy)
                                target_x = sx
                                target_y = sy
                                ROBOT.hardware_ui += 1
                                print(f"  HW: holding at the measured pose, "
                                      f"sim ({sx:.3f}, {sy:.3f}) — nothing "
                                      f"commanded until you click")
                            except Exception as e:
                                print(f"Hardware connect failed: {e}")
                                hardware_error = str(e)
                                use_hardware = False
                                hardware_dynamics = None
                        else:
                            if follow_test is not None:
                                follow_test.stop(join_s=2.0)
                                follow_test = None
                                VISION.set_boost(False)
                            if hardware_dynamics:
                                try:
                                    hardware_dynamics.client.disable()
                                    hardware_dynamics.client.close()
                                except Exception:
                                    pass
                                hardware_dynamics = None
                                ROBOT.hardware_ui = max(0, ROBOT.hardware_ui - 1)
                            env._ws = dict(simulation_workspace)
                            env.agent_dynamics = ProfileDynamics()
                            env.agent_dynamics.reset(
                                env.engine.state.paddle_agent.x,
                                env.engine.state.paddle_agent.y,
                            )
                        await ws.send_json({"type": "hardware_mode",
                                            "enabled": use_hardware,
                                            "error": hardware_error})
                    elif msg_type == "set_limits":
                        hd = hardware_dynamics
                        if not hd:
                            await ws.send_json({"type": "limits",
                                                "error": "hardware is off"})
                        elif _testing():
                            await ws.send_json({"type": "limits",
                                                "error": "tracking test running"})
                        else:
                            try:
                                r = hd.set_limits(
                                    float(msg.get("speed", hd.speed)),
                                    float(msg.get("accel", 400.0)))
                                await ws.send_json({"type": "limits", **r})
                            except Exception as e:      # noqa: BLE001
                                await ws.send_json({"type": "limits",
                                                    "error": str(e)})
                    elif msg_type == "reset_peaks":
                        if hardware_dynamics and not _testing():
                            try:
                                hardware_dynamics.reset_peaks()
                            except Exception as e:      # noqa: BLE001
                                print(f"reset_peaks failed: {e}")
                    elif msg_type == "follow_test":
                        # The fixed move sequence, scored three ways (see
                        # airhockey/follow_test.py). It OWNS the master
                        # socket while it runs: every other path that would
                        # talk to the machine is gated on _testing().
                        if msg.get("action") == "stop":
                            if follow_test is not None:
                                follow_test.stop()
                        elif ui_mode != "control" or not (
                                use_hardware and hardware_dynamics):
                            await ws.send_json({"type": "follow_test",
                                                "state": "error",
                                                "error": "hardware is off"})
                        elif _testing():
                            await ws.send_json({"type": "follow_test",
                                                "state": "error",
                                                "error": "already running"})
                        elif msg.get("sequence") in ("ring", "sweep"):
                            # The ring test (airhockey/ring_test.py): holds
                            # and small steps at five places, the camera on
                            # the mallet and the drives' currents sampled.
                            # It needs the camera, so it turns it on, and it
                            # runs at its own caps so runs compare; the caps
                            # in force now are put back when it ends.
                            # "sweep" is the TENSIONED calibration sweep
                            # (airhockey/tension_sweep.py, 2026-12-06; it
                            # replaced geometry_sweep.py on the button): same
                            # camera and caps, its own runner, because it
                            # tensions each cable with the firmware's TRIM.
                            kind = msg["sequence"]
                            if kind == "ring":
                                from airhockey import ring_test
                            else:
                                from airhockey import tension_sweep as ring_test
                            try:
                                if not VISION.running:
                                    VISION.start()
                                    for _ in range(60):
                                        if VISION.latest_pose() is not None or VISION.error:
                                            break
                                        await asyncio.sleep(0.05)
                                if VISION.latest_pose() is None:
                                    raise RuntimeError(
                                        "the camera does not see the robot's mallet"
                                        + (f" ({VISION.error})" if VISION.error else ""))
                                state = hardware_dynamics.hw_state()
                                ring_restore = (state["speed_limit"], state["accel_limit"])
                                hardware_dynamics.set_limits(ring_test.TEST_SPEED_MM_S,
                                                             ring_test.TEST_ACCEL_MM_S2)
                                box = state.get("workspace_mm")
                                VISION.set_boost(True)
                                box_t = (box["min_x"], box["max_x"], box["min_y"], box["max_y"]) if box else None
                                if kind == "sweep":
                                    follow_test = ring_test.TensionSweep(
                                        hardware_dynamics.client, camera=VISION.latest_pose_stamped,
                                        on_status=hardware_dynamics.absorb_status, box=box_t,
                                        pretension_mm=getattr(hardware_dynamics, "tension_mm", None))
                                else:
                                    follow_test = FollowTest(
                                        hardware_dynamics.client, camera=VISION.latest_pose_stamped,
                                        on_status=hardware_dynamics.absorb_status,
                                        segments=ring_test.sequence(box_t),
                                        summarizer=ring_test.quiet_summary, drive_field="torque",
                                        log_dir=ring_test.LOG_DIR)
                                follow_test.kind = kind
                                follow_test.start()
                                await ws.send_json({
                                    "type": "follow_test", "state": "started", "sequence": kind,
                                    "camera": True, "segments": len(follow_test.segments)})
                            except Exception as e:      # noqa: BLE001
                                follow_test = None
                                VISION.set_boost(False)
                                await ws.send_json({"type": "follow_test", "state": "error",
                                                    "sequence": kind, "error": str(e)})
                        else:
                            cam = (VISION.latest_pose_stamped
                                   if VISION.running else None)
                            if cam is None:
                                print("  tracking test: camera off -- "
                                      "drives vs steps only")
                            VISION.set_boost(cam is not None)
                            follow_test = FollowTest(
                                hardware_dynamics.client, camera=cam,
                                on_status=hardware_dynamics.absorb_status)
                            follow_test.start()
                            await ws.send_json({
                                "type": "follow_test", "state": "started",
                                "camera": cam is not None,
                                "segments": len(follow_test.segments)})
                    elif msg_type == "set_mode":
                        # "control" = human driving the machine, no world.
                        # "sim" = the full game. Replay never reaches here.
                        ui_mode = ("control" if msg.get("mode") == "control"
                                   else "sim")
                        if ui_mode != "control" and follow_test is not None:
                            # The sim loop steps the hardware dynamics too.
                            follow_test.stop(join_s=2.0)
                    elif msg_type == "set_players":
                        new_players = {
                            "agent": msg.get("agent") or players["agent"],
                            "opponent": (msg.get("opponent")
                                         or players["opponent"]),
                        }
                        # Load any checkpoints first, off the event loop --
                        # torch + CUDA + weights cost seconds, and a stalled
                        # loop here would freeze the canvas mid-switch.
                        err = None
                        for side_cfg in new_players.values():
                            run = side_cfg.get("run")
                            if (side_cfg.get("kind") == "agent"
                                    and run not in policy_cache):
                                try:
                                    from airhockey.policy_loader import load_agent
                                    policy_cache[run] = await asyncio.to_thread(
                                        load_agent, run)
                                except Exception as e:  # noqa: BLE001
                                    err = f"{run}: {type(e).__name__}: {e}"
                        if err:
                            await ws.send_json({"type": "players",
                                                "error": err, **players})
                        else:
                            players = new_players
                            # The opponent slot of the ENV: rules run inside
                            # _opponent_action; mouse and checkpoints both
                            # come in as external targets.
                            opp = players["opponent"]
                            env.opponent_policy = (opp["rule"]
                                                   if opp["kind"] == "rule"
                                                   else "external")
                            agent_t0 = opp_t0 = True
                            # Park the mouse cursor in whichever half it now
                            # drives, so the switch does not command a dash
                            # from wherever the last click landed.
                            if players["opponent"]["kind"] == "human":
                                target_x, target_y = cfg.width / 2, cfg.height * 0.85
                            else:
                                target_x, target_y = cfg.width / 2, cfg.height * 0.15
                            await ws.send_json({"type": "players", **players})
                    elif msg_type == "sim_limits":
                        # The SIM robot's caps, not the hardware's ("limits"
                        # is the message that reaches the Teensy). Applied to
                        # the live dynamics object; the obs cap features read
                        # the same attributes, so a loaded policy is TOLD the
                        # machine it is now driving.
                        dyn = env.agent_dynamics
                        if msg.get("speed") is not None:
                            dyn.max_speed = max(0.1, float(msg["speed"]))
                        if msg.get("accel") is not None:
                            dyn.max_accel = max(0.5, float(msg["accel"]))
                        await ws.send_json({
                            "type": "sim_limits",
                            "speed": getattr(dyn, "max_speed", None),
                            "accel": getattr(dyn, "max_accel", None),
                        })
                    elif msg_type == "reset":
                        obs, info = env.reset()
                        target_x = cfg.width / 2
                        # Back to the half the mouse drives.
                        target_y = (cfg.height * 0.85
                                    if players["opponent"]["kind"] == "human"
                                    else cfg.height * 0.15)
                        agent_t0 = opp_t0 = True
            except (TimeoutError, asyncio.TimeoutError):
                pass

            terminated = truncated = False
            if ui_mode == "control":
                # No physics at all. A human driving the machine does not
                # want a simulated puck in the way, and it is not merely
                # cosmetic: a goal calls env.reset(), which repositions the
                # agent paddle and would command the hardware to move on its
                # own. Drive the dynamics directly and skip the world.
                # Clamp to the machine's reachable box BEFORE the dynamics.
                # This path bypasses the env's action space entirely, so it
                # was the one place the mouse could still drag the paddle
                # somewhere the robot cannot go -- and with hardware enabled
                # the display then disagreed with the machine, which clamps
                # in _sim_to_mm regardless.
                testing = _testing()
                if follow_test is not None and not testing:
                    # The test just finished, or died. Hold the paddle where
                    # it left it -- the mouse's old target would otherwise
                    # yank it away the moment the socket is ours again --
                    # and hand the verdict to the browser.
                    ft, follow_test = follow_test, None
                    VISION.set_boost(False)
                    if hardware_dynamics:
                        target_x, target_y = hardware_dynamics.x, hardware_dynamics.y
                    kind = getattr(ft, "kind", None)
                    ring = kind in ("ring", "sweep")
                    if ring and hardware_dynamics and ring_restore and all(ring_restore):
                        try:
                            hardware_dynamics.set_limits(*ring_restore)
                        except Exception as e:      # noqa: BLE001
                            print(f"  ring test: could not restore the motion limits: {e}")
                    ring_restore = None
                    if ft.error:
                        print(f"  tracking test failed: {ft.error}")
                        await ws.send_json({"type": "follow_test",
                                            "state": "error",
                                            "sequence": kind if ring else None,
                                            "error": ft.error})
                    elif ring and ft.result:
                        if kind == "ring":
                            from airhockey import ring_test as finisher
                        else:
                            from airhockey import tension_sweep as finisher
                        result = await asyncio.to_thread(finisher.finish, ft)
                        print(f"  {kind}:\n    " + result["text"].replace("\n", "\n    "))
                        await ws.send_json({"type": "follow_test", "state": "done", "sequence": kind,
                                            "text": result["text"]})
                    elif ft.result:
                        text = format_summary(ft.result)
                        print("  tracking test:\n    "
                              + text.replace("\n", "\n    "))
                        await ws.send_json({"type": "follow_test",
                                            "state": "done",
                                            "summary": ft.result,
                                            "text": text})
                tx = min(max(target_x, env._ws["min_x"]), env._ws["max_x"])
                ty = min(max(target_y, env._ws["min_y"]), env._ws["max_y"])
                if testing:
                    # The test owns the socket; its STATUS replies land in
                    # hardware_dynamics through absorb_status, so the view
                    # keeps following without a second reader.
                    ax, ay = hardware_dynamics.x, hardware_dynamics.y
                else:
                    ax, ay = env.agent_dynamics.update(tx, ty, env.action_dt)
                frame_msg = {
                    "type": "frame",
                    "control": True,
                    "agent_x": ax,
                    "agent_y": ay,
                }
                if testing:
                    frame_msg["follow_test"] = dict(follow_test.progress)
                if use_hardware and hardware_dynamics:
                    frame_msg["hw_x"] = hardware_dynamics.x
                    frame_msg["hw_y"] = hardware_dynamics.y
                    hx, hy = hardware_dynamics.get_hw_position_mm()
                    frame_msg["hw_x_mm"] = round(hx, 1)
                    frame_msg["hw_y_mm"] = round(hy, 1)
                    frame_msg["hw"] = hardware_dynamics.hw_state()
                    frame_msg["hw_ws"] = hardware_dynamics.workspace_in_sim()
                # env._ws follows the connected firmware while hardware is on.
                frame_msg["hw_ws"] = env._ws
                frame_msg.update(_camera_objects())
                await ws.send_json(frame_msg)
                await asyncio.sleep(1 / 60)
                continue

            # ── ROBOT side: mouse, rule, or checkpoint ───────────────────
            akind = players["agent"]["kind"]
            if akind == "agent":
                import torch
                with torch.no_grad():
                    a = _policy(players["agent"]["run"]).act(
                        torch.from_numpy(obs).float(),
                        t0=agent_t0, eval_mode=True)
                agent_t0 = False
                action = a.numpy().astype(np.float32)
            else:
                if akind == "human":
                    agent_target = (target_x, target_y)
                else:
                    rule = players["agent"].get("rule", "idle")
                    pa = env.engine.state.paddle_agent
                    if rule == "goalie":
                        # Guard the goal mouth from the closest reachable
                        # line -- the box floor, since the machine cannot
                        # stand on its own goal line.
                        agent_target = (cfg.width / 2, env._ws["min_y"])
                    elif rule == "follow":
                        agent_target = (env.engine.state.puck.x,
                                        env._ws["min_y"] + 0.08)
                    else:               # idle: hold station
                        agent_target = (pa.x, pa.y)
                # Convert physics coords to normalized [-1, 1] action space
                norm_x = (agent_target[0] - env._action_low[0]) / (env._action_high[0] - env._action_low[0]) * 2 - 1
                norm_y = (agent_target[1] - env._action_low[1]) / (env._action_high[1] - env._action_low[1]) * 2 - 1
                action = np.clip(np.array([norm_x, norm_y], dtype=np.float32),
                                 -1.0, 1.0)

            # ── HUMAN side: mouse or checkpoint (rules run inside the env) ─
            okind = players["opponent"]["kind"]
            if okind == "human":
                # NOT bound by the robot's workspace -- a hand can reach its
                # own goal line and the machine cannot -- so clamped only by
                # the table and the halfway line.
                r = cfg.paddle_radius
                env._external_opponent_target = (
                    min(max(target_x, r), cfg.width - r),
                    min(max(target_y, cfg.height / 2 + r), cfg.height - r),
                )
            elif okind == "agent":
                import torch
                with torch.no_grad():
                    oa = _policy(players["opponent"]["run"]).act(
                        torch.from_numpy(env.mirror_obs(obs)).float(),
                        t0=opp_t0, eval_mode=True)
                opp_t0 = False
                env.note_opponent_action(oa.numpy().reshape(-1))
                tx, ty = env.mirror_action_to_opponent(oa.numpy())
                env.set_opponent_action(tx, ty)

            obs, reward, terminated, truncated, info = env.step(action)

            state = env.engine.state
            frame_msg = {
                "type": "frame",
                "puck_x": state.puck.x,
                "puck_y": state.puck.y,
                "agent_x": state.paddle_agent.x,
                "agent_y": state.paddle_agent.y,
                "opponent_x": state.paddle_opponent.x,
                "opponent_y": state.paddle_opponent.y,
                "score_agent": state.score_agent,
                "score_opponent": state.score_opponent,
                "time": round(state.time, 2),
                "hw_ws": env._ws,
                # Which half the MOUSE drives, for the client's clamp.
                "side": ("human" if players["opponent"]["kind"] == "human"
                         else "robot"),
            }
            if use_hardware and hardware_dynamics:
                frame_msg["hw_x"] = hardware_dynamics.x
                frame_msg["hw_y"] = hardware_dynamics.y
                hw_x_mm, hw_y_mm = hardware_dynamics.get_hw_position_mm()
                frame_msg["hw_x_mm"] = round(hw_x_mm, 1)
                frame_msg["hw_y_mm"] = round(hw_y_mm, 1)
                frame_msg["hw"] = hardware_dynamics.hw_state()
                frame_msg["hw_ws"] = hardware_dynamics.workspace_in_sim()
            await ws.send_json(frame_msg)

            if terminated or truncated:
                await ws.send_json({"type": "game_over", **info})
                obs, info = env.reset()
                agent_t0 = opp_t0 = True
                target_x = cfg.width / 2
                # Back to the half the mouse drives.
                target_y = (cfg.height * 0.85
                            if players["opponent"]["kind"] == "human"
                            else cfg.height * 0.15)

            await asyncio.sleep(1 / 60)

    except WebSocketDisconnect:
        pass
    finally:
        if hardware_dynamics:
            ROBOT.hardware_ui = max(0, ROBOT.hardware_ui - 1)
            try:
                hardware_dynamics.client.disable()
                hardware_dynamics.client.close()
            except Exception:
                pass


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8420)


if __name__ == "__main__":
    main()
