"""Neural arrival policy adapter. No camera, sockets, or hardware activation.

The runner owns I/O and feeds back commands actually sent. The actor, feature
layout, arrival decoder and motion guard are shared with simulation. Firmware
acceleration is unobserved: a command-driven profile observer estimates it;
fresh controller velocity (or camera finite differences) corrects the observer.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np

from airhockey.arrival import ArrivalDecoder, copy_cart
from airhockey.deploy import ReportEncoder, mm_velocity_to_sim
from airhockey.dynamics import workspace_in_sim, table_mm_to_sim, sim_to_table_mm
from airhockey.heuristics import Command
from airhockey.motion import CartState
from airhockey.motion_guard import guard_command, predict
from airhockey.neural_coordinates import limit_cap
from airhockey.neural_observation import neural_features
from airhockey.rewards import predict_shot
from airhockey.shot_selector import ROUTE_NAMES, RouteClassifier, ShotSelector
from airhockey.thermal import MotorThermal

ROOT = Path(__file__).resolve().parents[2]

# Defensive emergency acceleration floor: when a fast, goal-threatening shot is
# arriving too soon for a low-accel lateral sprint, raise action[5] BEFORE the
# arrival decoder and motion guard so the planner and safety guard stay
# consistent while never exceeding the session's accel cap (`self.accel`).
DEFENSIVE_FLOOR_ACCEL_M_S2 = 90.0
DEFENSIVE_FLOOR_MIN_PVY_M_S = -4.0
DEFENSIVE_FLOOR_ETA_MIN_S = 0.02
DEFENSIVE_FLOOR_ETA_MAX_S = 0.25
DEFENSIVE_FLOOR_GOAL_HALF_M = 0.24
DEFENSIVE_FLOOR_MIN_LATERAL_M = 0.05
DEFENSIVE_FLOOR_MAX_LOAD = 0.78


def resolve_neural_checkpoint(name):
    # `latest` and v<major>.<study>.<model> come from the registry
    # (ai/models.json, airhockey/models.py); anything else is a run
    # directory under runs/ or a checkpoint path.
    from airhockey import models
    if models.is_version(str(name)):
        return models.resolve(str(name)).resolve()
    path = Path(name).expanduser()
    if not path.exists():
        path = ROOT / 'runs' / name
    if path.is_dir():
        steps = list(path.glob('agent_step_*.pt'))
        if steps:
            path = max(steps, key=lambda p: int(p.stem.rsplit('_', 1)[1]))
        else:
            path = path / 'agent.pt'
    if not path.is_file():
        raise FileNotFoundError(path)
    return path.resolve()


def neural_limits(checkpoint):
    meta = json.loads((Path(checkpoint).parent / 'run.json').read_text())
    # expert_dagger_v1: a network distilled from the simulation-only physics
    # teacher (expert_player.py). Still one network at runtime, same interface.
    algorithms = ('neural_ppo_v1', 'successful_neural_trajectory_imitation_v1', 'expert_dagger_v1')
    if meta.get('algorithm') not in algorithms or meta.get('action_mode') != 'arrival':
        raise ValueError('not a neural arrival training run')
    # Validate the checkpoint's own coordinate envelope before loading weights.
    neural_workspace(checkpoint)
    caps = meta['physical_limits']
    values = (caps['speed_m_s'], caps['acceleration_m_s2'])
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
           not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('invalid neural training limits')
    return tuple(float(v) for v in values)


def neural_body_accel(checkpoint):
    """m/s^2 the checkpoint's body was limited to in training (trainer
    --body-accel); its coordinate units' cap when it trained unlimited."""
    caps = json.loads((Path(checkpoint).parent / 'run.json').read_text())['physical_limits']
    return float(caps.get('body_acceleration_m_s2') or caps['acceleration_m_s2'])


def neural_workspace(checkpoint):
    from airhockey.neural_setup import checkpoint_environment
    from airhockey.dynamics import _geom as geom
    bounds = np.asarray(checkpoint_environment(checkpoint)['workspace_bounds_mm'], dtype=float)
    workspace_in_sim(bounds_mm=bounds)  # finite, ordered, four elements
    active = (geom.WS_MIN_X, geom.WS_MAX_X, geom.WS_MIN_Y, geom.WS_MAX_Y)
    if bounds[0] < active[0] or bounds[1] > active[1] or bounds[2] < active[2] or bounds[3] > active[3]:
        raise ValueError('checkpoint workspace exceeds the deployment workspace')
    return tuple(bounds)


def verify_firmware_workspace(required, actual):
    """Require the firmware to support the policy's targets before enabling."""
    workspace_in_sim(bounds_mm=actual)
    if any(actual[i] > required[i] + .01 for i in (0, 2)) or any(
            actual[i] < required[i] - .01 for i in (1, 3)):
        raise ValueError('firmware workspace is smaller than the policy workspace; flash current firmware')


class LiveMotorLoad:
    """Eight normalized RMS channels, with a persistent model for missing fields.

    Fresh telemetry replaces individual channels, never invalidates good peers.
    Unknown startup heat is initialized to 0.8, not silently assumed cold.
    Neither a goal nor policy.reset clears motor heat.
    """
    def __init__(self, thermal_path=None):
        self.model = MotorThermal(1, randomize=False, **(
            {'path': thermal_path} if thermal_path is not None else {}))
        self.model.gain[:] = 1.3
        self.model.h[:] = 0.8**2
        self.model.observed[:] = 0.8
        self.values = np.full((2, 4), 0.8)
        self.sample_times = np.full((2, 4), -np.inf)
        self.fresh = np.zeros((2, 4), bool)

    def update(self, snapshot, now):
        # LOAD returns {source, sample, logging_ok}; recordings store the sample directly.
        snapshot = snapshot.get('sample', snapshot) or {}
        for motor in snapshot.get('motors', []):
            node = motor.get('node')
            if type(node) is not int or not 0 <= node < 4:
                continue
            for channel, field in enumerate(('rms_pct', 'rms_slow_pct')):
                item = motor.get(field, {})
                value, end = item.get('value'), item.get('end')
                if (item.get('valid') is not True or
                    not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or
                    not isinstance(end, (int, float)) or not math.isfinite(end) or
                    not 0 <= now - end <= 0.5 or end <= self.sample_times[channel, node]):
                    continue
                self.values[channel, node] = value / 100
                self.sample_times[channel, node] = end
                self.model.h[0, channel, node] = (value / 100)**2
                self.model.observed[0, channel, node] = value / 100

    def features(self, now):
        self.fresh = (now - self.sample_times >= 0) & (now - self.sample_times <= 0.5)
        return np.where(self.fresh, self.values, self.model.observed[0]).reshape(1, 8).astype(np.float32)


SHOT_MODES = ('mix', 'left', 'right', 'straight', 'free', 'auto')


def trained_free_request_share(checkpoint):
    """Share of possessions the run trained with no request (0 for every run before the option)."""
    meta = json.loads((Path(checkpoint).parent / 'run.json').read_text())
    return float((meta.get('args') or {}).get('free_request_share') or 0.0)


def inference_device(requested=None):
    """(device, reason) for the deployed network's forward pass.

    None or 'cpu': the CPU. 'auto' (the table runner's default): the GPU when
    CUDA works, else the CPU with the reason. Anything else is used as given.

    Why the GPU on the table (2026-11-19): the forward pass reads all of the
    network's weights every tick (23 MB at width 1536), which is more than a
    core's own cache holds. While another program on the PC was allocating
    memory hard (a batch job taking 12 GB in two minutes), that read took
    14-20 ms at the 99th percentile instead of 1-2, in a process at realtime
    priority that was never kept off its core, while a loop over a few kB
    was not slowed at all: the delay is in memory, not in scheduling, so no
    priority removes it. On the GPU the same forward took 0.3-0.9 ms, 3-5 ms
    at the 99th percentile and 6.5 ms at worst through the same bursts, and
    3.5 ms on the first call after 30 s of quiet. Outputs differ by 2e-7.
    """
    import torch
    if requested in (None, 'cpu'):
        return 'cpu', 'requested' if requested else 'default'
    if requested != 'auto':
        return requested, 'requested'
    if not torch.cuda.is_available():
        return 'cpu', 'no CUDA device'
    try:
        torch.zeros(1, device='cuda')
    except Exception as error:      # noqa: BLE001 -- any CUDA start-up failure means the CPU
        return 'cpu', f'CUDA did not start: {str(error).splitlines()[0][:120]}'
    return 'cuda', 'available'


class NeuralPolicy:
    def __init__(self, checkpoint, speed_mm_s, accel_mm_s2, *, shot_mode='mix', device=None,
                 selector_options=None):
        import torch
        from airhockey.neural_player import NeuralPlayer, PhysicalHistory

        self.ckpt = resolve_neural_checkpoint(str(checkpoint))
        trained_speed, trained_accel = neural_limits(self.ckpt)
        if not (0 < speed_mm_s <= trained_speed * 1000 and
                0 < accel_mm_s2 <= trained_accel * 1000):
            raise ValueError('neural session caps must be positive and no higher than training caps')
        if shot_mode not in SHOT_MODES:
            raise ValueError('neural shot request must be mix, left, right, straight, free or auto')
        torch.set_num_threads(1)
        state = torch.load(self.ckpt, map_location='cpu', weights_only=False)
        self.net = NeuralPlayer(state['width'], history=state.get('history', 1),
                                shot_conditioned=state.get('shot_conditioned', False))
        self.net.load_weights(state['model'])
        self.device, self.device_reason = inference_device(device)
        self.net.to(self.device).eval()
        self.history = PhysicalHistory(self.net.history)
        self.speed = speed_mm_s / 1000
        # The session's accel limit and the cap the checkpoint's coordinates
        # are fractions of. A limit below those units clips the commanded cap
        # and the guard's braking and changes nothing else: observations and
        # every other output keep their trained meaning (the trainer's
        # --body-accel and the evaluators do the same). Rescaling the units
        # to the limit instead cost a3 half its goal share at 60 m/s^2 in sim.
        self.accel = accel_mm_s2 / 1000
        self.units_accel = trained_accel
        self.trained_body_accel = neural_body_accel(self.ckpt)
        self.encoder = ReportEncoder(shot_mode='straight', speed_m_s=self.speed, accel_m_s2=self.units_accel)
        self.workspace_bounds_mm = neural_workspace(self.ckpt)
        ws = workspace_in_sim(self.encoder.width, self.encoder.half_h,
                              bounds_mm=self.workspace_bounds_mm)
        self.decoder = ArrivalDecoder([ws[k] for k in ('min_x', 'max_x', 'min_y', 'max_y')])
        self.cart = CartState(1)
        self.delay = 0.015
        self.motion_t = None
        self.target = None
        self.command_cap = np.array([self.accel])
        self.command_speed = self.speed
        self.pending = []
        self.motion_history = []
        self.command_history = []
        self.state_source = 'camera'
        self.state_age = 0.0
        from airhockey.neural_setup import checkpoint_environment
        self.loads = LiveMotorLoad(checkpoint_environment(self.ckpt).get('thermal_path'))
        self.free_request_share = trained_free_request_share(self.ckpt)
        if shot_mode in ('free', 'auto') and not self.net.shot_conditioned:
            raise ValueError('free and auto shot requests need a shot-conditioned checkpoint')
        # One request per possession from the shared selector (mix = its
        # uniform explicit draw, training's); the realised route of each
        # shot is read back from the policy's own observation.
        self.selector_options = dict(selector_options or {})
        self.shot_mode = shot_mode
        self.routes = RouteClassifier(width=self.encoder.width, height=2 * self.encoder.half_h)
        self.last_shot = None
        self.last_action = np.zeros(6, np.float32)
        self.last_obs = None
        self.last_flags = []
        self.sensor_hold = None
        self.reset()

    @property
    def shot_mode(self):
        return self._shot_mode

    @shot_mode.setter
    def shot_mode(self, mode):
        if mode not in SHOT_MODES:
            raise ValueError('neural shot request must be mix, left, right, straight, free or auto')
        self._shot_mode = mode
        self.selector = ShotSelector('random' if mode == 'mix' else mode,
                                     **(self.selector_options if mode == 'auto' else {}))

    def reset(self):
        # Episode inputs reset; executing commands and physical heat persist.
        self.encoder.reset()
        self.history.values = self.history.request = None
        self.last_action[:] = 0
        self.in_half = None
        # Request codes are the env's: 0 none, 1 left bank, 2 right bank, 3 straight.
        self.shot = (3 if self.shot_mode == 'mix' else 0 if self.shot_mode in ('free', 'auto')
                     else ROUTE_NAMES.index(self.shot_mode))
        self.routes.reset()
        self.last_shot = None
        self.last_obs = None
        self._last_puck = None
        self._last_mallet_x = None
        self._last_max_load = 1.0

    def update_motor_load(self, snapshot, now):
        self.loads.update(snapshot, now)

    def _advance(self, t):
        if self.motion_t is None or t <= self.motion_t:
            return
        while self.motion_t < t - 1e-9:
            while self.pending and self.pending[0][0] <= self.motion_t + 1e-9:
                _, self.target, self.command_cap, self.command_speed = self.pending.pop(0)
            end = min(t, self.pending[0][0] if self.pending else t, self.motion_t + 0.0025)
            dt = end - self.motion_t
            old_v = np.column_stack((self.cart.vx, self.cart.vy)) / 1000
            predict(self.cart, self.target, self.command_cap, self.command_speed,
                    dt, self.decoder.bounds)
            velocity = np.column_stack((self.cart.vx, self.cart.vy)) / 1000
            position = np.column_stack((self.cart.x, self.cart.y)) / 1000
            self.loads.model.advance(position, velocity, (velocity - old_v) / dt, dt)
            self.motion_t = end
            self.motion_history.append((end, copy_cart(self.cart)))
        self.motion_history = [(ts, state) for ts, state in self.motion_history if ts >= t-.15]
        # At the command boundary the new command is now executing.
        while self.pending and self.pending[0][0] <= t + 1e-9:
            _, self.target, self.command_cap, self.command_speed = self.pending.pop(0)

    def on_command(self, t, command, *, delivery_delay=None):
        """Feedback of successful sends, with measured ACK-midpoint timing.

        Offline/synthetic callers can omit timing and use the training delay.
        The observer uses actual feedback timing; arrival planning retains the
        trained 15 ms delay approximation.
        """
        if self.motion_t is None:
            return
        self._advance(t)
        target = np.array([table_mm_to_sim(command.x_mm, command.y_mm,
                                          self.encoder.width, self.encoder.half_h)])
        delay = self.delay if delivery_delay is None else float(delivery_delay)
        if not np.isfinite(delay) or delay < 0:
            raise ValueError('command delivery delay must be finite and nonnegative')
        entry = (t + delay, target, np.array([command.accel_mm_s2 / 1000]), command.speed_mm_s / 1000)
        self.pending.append(entry)
        self.command_history.append(entry)
        # Keep the command already active at the oldest supported sample time.
        while len(self.command_history) > 1 and self.command_history[1][0] < t-.2:
            self.command_history.pop(0)

    def project_controller(self, sample, t):
        """Propagate a timestamped controller state to the decision time.

        Never mix a delayed camera position with an unrelated controller velocity.
        Commands and jerk-state history are estimates; received position/velocity
        replace those components at the sample time, before forward propagation.
        """
        age = float(sample['age_s'])
        if not 0 <= age <= .1:
            raise ValueError('controller projection requires a fresh sample')
        when = t-age
        history = [state for ts, state in self.motion_history if ts <= when]
        state = copy_cart(history[-1] if history else self.cart)
        xy = table_mm_to_sim(*sample['position'], self.encoder.width, self.encoder.half_h)
        vel = mm_velocity_to_sim(*sample['velocity'], self.encoder.width, self.encoder.half_h)
        state.x[:], state.y[:] = xy[0]*1000, xy[1]*1000
        state.vx[:], state.vy[:] = vel[0]*1000, vel[1]*1000
        target, cap, speed = self.target, self.command_cap, self.command_speed
        earlier = [entry for entry in self.command_history if entry[0] <= when]
        if earlier:
            _, target, cap, speed = earlier[-1]
        future = [entry for entry in self.command_history if when < entry[0] <= t]
        for end, next_target, next_cap, next_speed in [*future, (t, target, cap, speed)]:
            if end > when:
                predict(state, target, cap, speed, end-when, self.decoder.bounds)
            when = end
            target, cap, speed = next_target, next_cap, next_speed
        return state

    def observe(self, report):
        t = float(report['t_s'])
        if self.encoder._t_prev is not None and not 0 < t - self.encoder._t_prev <= 0.1:
            self.reset()
        # Initialize the observer without consuming an encoder/history tick.
        if self.motion_t is None:
            own = (report.get('controller_sample') or {}).get('position', report['mallet'])
            xy = table_mm_to_sim(*own, self.encoder.width, self.encoder.half_h)
            self.cart.reset(xy[0]*1000, xy[1]*1000)
            self.motion_t = t
            self.target = np.array([xy], dtype=float)
        self._advance(t)
        sample = report.get('controller_sample')
        if sample is not None:
            self.cart = self.project_controller(sample, t)
            report = dict(report, mallet=sim_to_table_mm(float(self.cart.x[0])/1000,
                                                       float(self.cart.y[0])/1000,
                                                       self.encoder.width, self.encoder.half_h))
            self.state_source = 'controller_projected'
            self.state_age = float(sample['age_s'])
        else:
            self.state_source = 'camera_or_legacy'
            self.state_age = 0.0
        # Training exposes the 20 ms position difference as the actor's own
        # velocity. Preserve that convention using projected positions; the
        # arrival decoder separately uses the instantaneous projected velocity.
        base = self.encoder.encode(report)[None, :]
        self.encoder.fresh = False
        if sample is None:
            self.cart.x[:], self.cart.y[:] = base[:, 4]*1000, base[:, 5]*1000
            velocity = base[0, 6:8]
            if report.get('controller_velocity') is not None:
                velocity = mm_velocity_to_sim(*report['controller_velocity'], self.encoder.width, self.encoder.half_h)
            self.cart.vx[:], self.cart.vy[:] = velocity[0]*1000, velocity[1]*1000
        self.motion_history.append((t, copy_cart(self.cart)))
        in_half = base[0, 1] < self.encoder.half_h
        # The realised route of the robot's last shot, from the same fix
        # and slope the actor is given; it is judged under the request it
        # was struck under, so before a new possession draws one.
        self.last_shot = self.routes.update(t, base[0, 0:2], base[0, 2:4], base[0, 4:6])
        if self.last_shot is not None:
            self.last_shot['request'] = self.shot
            if self.last_shot['route']:
                self.selector.record(self.last_shot['route'], self.shot)
        if in_half and not self.in_half and self.shot_mode not in ('left', 'right', 'straight'):
            self.shot = self.selector.request()
        self.in_half = in_half
        base[:, 18:21] = np.eye(4)[self.shot][1:]
        loads = self.loads.features(time.monotonic())
        self._last_puck = (float(base[0, 0]), float(base[0, 1]),
                           float(base[0, 2]), float(base[0, 3]))
        self._last_mallet_x = float(base[0, 4])
        self._last_max_load = float(np.max(loads))
        obs = neural_features(base, self.last_action[None], loads,
                              np.column_stack((self.cart.ax, self.cart.ay)), self.target,
                              self.command_cap, self.units_accel, self.decoder.low, self.decoder.high,
                              shot_conditioned=self.net.shot_conditioned)
        self.history.append(obs)
        self.last_obs = self.history.for_policy(self.net)[0].copy()
        return self.last_obs

    def _apply_defensive_accel_floor(self, action):
        """Raise action[5] before arrival decoding on urgent lateral saves."""
        if self._last_puck is None or self._last_mallet_x is None:
            return False
        px, py, pvx, pvy = self._last_puck
        if pvy >= DEFENSIVE_FLOOR_MIN_PVY_M_S or py <= 0.0:
            return False
        if self._last_max_load >= DEFENSIVE_FLOOR_MAX_LOAD:
            return False
        width = self.encoder.width
        height = self.encoder.height
        x_cross_arr, eta_arr, _, _ = predict_shot(
            px, height - py, pvx, -pvy, width=width, height=height)
        x_cross = float(x_cross_arr)
        eta = float(eta_arr)
        if not (math.isfinite(x_cross) and math.isfinite(eta)):
            return False
        if not (DEFENSIVE_FLOOR_ETA_MIN_S < eta < DEFENSIVE_FLOOR_ETA_MAX_S):
            return False
        if abs(x_cross - 0.5 * width) >= DEFENSIVE_FLOOR_GOAL_HALF_M:
            return False
        if abs(x_cross - self._last_mallet_x) <= DEFENSIVE_FLOOR_MIN_LATERAL_M:
            return False
        floor_accel = min(self.accel, DEFENSIVE_FLOOR_ACCEL_M_S2)
        frac = min(max((floor_accel / self.units_accel - 0.05) / 0.95, 0.0), 1.0)
        floor_slot = 2.0 * math.sqrt(frac) - 1.0
        if float(action[5]) >= floor_slot:
            return False
        action[5] = floor_slot
        return True

    def __call__(self, report):
        started = time.perf_counter()
        if report.get('own_fresh') is False:
            self._advance(float(report['t_s']))
            if self.sensor_hold is None:
                self.sensor_hold = (sim_to_table_mm(float(self.cart.x[0]) / 1000,
                                                   float(self.cart.y[0]) / 1000,
                                                   self.encoder.width, self.encoder.half_h)
                                    if self.motion_t is not None else tuple(report['mallet']))
            self.reset()
            self.last_flags = ['neural_own_state_stale']
            return Command(*self.sensor_hold, self.speed * 1000, self.accel * 1000)
        self.sensor_hold = None
        obs = self.observe(report)
        gpu_lost = False
        try:
            action = self.net.act(obs[None])[0]
        except RuntimeError as error:
            # A GPU that stops answering in mid-game (driver reset, device
            # lost) must not end the session: the same network on the CPU.
            if self.device == 'cpu':
                raise
            self.device, self.device_reason = 'cpu', f'the GPU failed in session: {str(error).splitlines()[0][:120]}'
            self.net.to('cpu')
            action = self.net.act(obs[None])[0]
            gpu_lost = True
        if not np.isfinite(obs).all() or not np.isfinite(action).all():
            raise ValueError('nonfinite neural observation/action')
        action = np.array(action, dtype=np.float32, copy=True)
        floored = self._apply_defensive_accel_floor(action)
        target, cap = self.decoder.decode(self.cart, limit_cap(action[None], self.units_accel, self.accel),
                                          0.0, self.target, self.command_cap, max_speed=self.speed,
                                          max_accel=self.units_accel, delay_s=self.delay)
        target, cap, changed, unresolved = guard_command(
            self.cart, target, cap, self.target, self.command_cap,
            bounds=self.decoder.bounds, max_accel=self.accel, max_speed=self.speed,
            delay=self.delay, action_dt=0.02)
        self.last_flags = ((['arrival_guard'] if changed[0] else []) + (['arrival_guard_unresolved'] if unresolved[0] else [])
                           + (['defensive_accel_floor'] if floored else [])
                           + (['neural_gpu_lost'] if gpu_lost else []))
        self.last_action = action.copy()
        x, y = sim_to_table_mm(*target[0], self.encoder.width, self.encoder.half_h)
        self.last_ms = (time.perf_counter() - started) * 1000
        return Command(float(x), float(y), self.speed * 1000, float(cap[0] * 1000))

    def warm_up(self):
        # Full decoder/guard startup on synthetic data; no I/O or activation.
        point = sim_to_table_mm(0.5, 0.35)
        times = []
        for i in range(20):
            t = i * 0.02
            command = self({'t_s': t, 'mallet': point, 'opponent': None,
                            'puck': [(*sim_to_table_mm(0.5, 0.6), t)]})
            self.on_command(t, command)
            times.append(self.last_ms)
        self.motion_t = None
        self.target = None
        self.command_cap = np.array([self.accel])
        self.command_speed = self.speed
        self.pending.clear()
        self.motion_history.clear()
        self.command_history.clear()
        self.sensor_hold = None
        self.loads = LiveMotorLoad()
        self.shot_mode = self.shot_mode     # a fresh selector: the warm-up's possessions are not the session's
        self.last_shot = None
        self.reset()
        return float(np.median(times))
