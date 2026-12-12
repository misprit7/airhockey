"""Simulation-only curriculum and outcome rewards for a single neural policy."""

import json
import numpy as np

from airhockey.arrival_env import ArrivalEnv
from airhockey.batch_env import _OPP_POLICY_MAP
from airhockey.motion import CartState
from airhockey.motion_guard import guard_command
from airhockey.shot_flight import PARAMETERS, first_goal_crossing
from airhockey.rewards import shot_matches_type
from airhockey.skill_benchmark import Fixtures
from airhockey.thermal import DEFAULT_MODEL

# info["motion"] columns, per env for the step just taken (always reported;
# the costs are charged only at a nonzero weight):
#   accel_duty_s   seconds with the realised |dv/dt| above accel_duty_threshold
#   accel_duty     the same, each second scaled by |dv/dt| / the machine's cap
#   reversals      velocity reversed within 100 ms at reversal_speed (0 or 1)
#   far_half_s     seconds with the puck on the far half
#   far_cap_s      of those, seconds with the commanded cap above far_cap_threshold
#   far_cap        the same, each second scaled by the cap's excess over the
#                  threshold as a fraction of the room up to the machine's cap
#                  (both only below far_cap_max_speed of mallet speed, if set)
# Round 2 (after v5a), appended so the six above keep their places:
#   guard_changed     1 where the motion guard replaced the learner's command
#   guard_unresolved  1 where even a full brake was predicted to reach the clamp
#   accel_effort      seconds x max(|dv/dt|^2 - accel_effort_threshold^2, 0) / cap^2
#   idle_path         metres the mallet moved, weighted by how calm the table was
#   dead_puck_s       seconds a puck lay within reach on the own half past
#                     dead_puck_grace (the open-table stall)
# Round 4 (after a3), appended again:
#   dead_puck_cap     seconds x (cap fraction - 0.05) while such a puck has lain
#                     past dead_puck_cap_grace: a raised cap beside a puck that
#                     is not being struck
#   own_corner        1 at the tick a puck the learner sent there slowly comes
#                     to lie in a back-corner pocket (see CORNER_POCKET)
# Round 7 (2026-11-26, sim2real smoothness study):
#   substep_accel_effort  seconds x max(peak_accel^2 - thresh^2, 0) / cap^2 (2.5 ms substep peak)
#   jerk_effort           seconds x (max(|da/dt| - jerk_threshold, 0) / 1000)^2
#   incoming_cap          seconds x clip((cap - thresh) / (limit - thresh), 0, 1)^2 on incoming pucks
MOTION_COLUMNS = ("accel_duty_s", "accel_duty", "reversals", "far_half_s", "far_cap_s", "far_cap",
                  "guard_changed", "guard_unresolved", "accel_effort", "idle_path", "dead_puck_s",
                  "dead_puck_cap", "own_corner", "substep_accel_effort", "jerk_effort", "incoming_cap")
# The dead-puck clock starts when the puck is on the own half, within reach and
# slower than DEAD_PUCK_SPEED, and then runs until a release above
# DEAD_PUCK_RELEASE (or the puck leaves reach, or a goal): a nudge neither
# clears nor pauses it.
DEAD_PUCK_SPEED = 0.3
DEAD_PUCK_RELEASE = 1.0
# info["anchor_zone"]: where a training-only imitation anchor may apply (the
# trainer's --teacher-resting-weight and --skill-reference-rail-weight). OPEN =
# a puck lying within reach on the own half (the dead-puck clock running) on
# the open table; RAIL = the same with the puck's centre within
# RAIL_ZONE_MARGIN of the mallet-centre box's side or back edge (the strip the
# corner and edge drills place it in), and every step of a corner / edge
# drill slot. Privileged bookkeeping that selects training examples; it never
# enters an observation, a reward or a random draw.
ANCHOR_NONE, ANCHOR_OPEN, ANCHOR_RAIL = 0, 1, 2
RAIL_ZONE_MARGIN = 0.015
# A back-corner pocket: the puck's centre behind the mallet-centre box's back
# edge AND outside its side edge. The mallet's centre can then get neither
# behind nor outside it, so every contact pushes it toward both rails. One
# touching both rails can still be knocked out in the sim, but rarely (5% of
# random 12 s action sequences; README "Round 4"), and v4 and a3 hover over it.
CORNER_POCKET_ENTRY_SPEED = 2.0    # m/s: faster pucks bounce back out of the pocket
REVERSAL_WINDOW_TICKS = 5      # 100 ms, as airhockey.playability counts them
DEFENSE_MOTION_PUCK_SPEED = 2.0     # m/s: slower than this on the learner's half is its own possession
DEFENSE_MOTION_STRIKE_SECONDS = 0.25
INCOMING_SHOT_SPEED = 3.0           # m/s toward the learner's goal: an incoming shot
FRINGE_DRILL_MARGIN = 0.03          # m inside the mallet centre's travel, sides and back
FRINGE_DRILL_FRONT = 0.06           # m short of the front edge of reach
REVERSAL_GAP_S = 0.15
STRIKE_DRILL_SECONDS = 6       # a person takes up to ~4 s to get to a puck and strike it
DEFENSE_FOLLOW_SECONDS = 4.0   # a follow-through defense drill's time after the block


def route_report(events):
    """Route mix of the learner's shots from summed `info["route_events"]`.

    `events` is [free / requested] x [unresolved, left, right, straight] x
    [shots, aimed, goals]. Shares are over shots whose route resolved; the
    entropy is of that mix in bits (log2 3 = 1.585 when even, 0 when one
    route takes every shot). Rates are per shot of the route; None with none.
    """
    events = np.asarray(events, float)
    report = {}
    for name, block in zip(("free", "requested"), events):
        shots = block[1:, 0]
        total = shots.sum()
        share = shots / total if total else np.zeros(3)
        positive = share[share > 0]
        report[name] = dict(
            shots=int(block[:, 0].sum()), unresolved=int(block[0, 0]),
            share=dict(zip(ROUTE_KEYS, share.tolist())),
            aimed_rate={k: (float(a / n) if n else None) for k, n, a in zip(ROUTE_KEYS, shots, block[1:, 1])},
            goal_rate={k: (float(g / n) if n else None) for k, n, g in zip(ROUTE_KEYS, shots, block[1:, 2])},
            goals=int(block[:, 2].sum()),
            entropy_bits=float(-(positive * np.log2(positive)).sum()) if total else None)
    return report


ROUTE_KEYS = ("left", "right", "straight")


class NeuralTrainingEnv(ArrivalEnv):
    obs_dim = 42
    action_dim = 6
    critic_context_dim = 9

    def __init__(
        self,
        n_envs=128,
        *,
        stage=0,
        accel=60.,
        # The learner's body limited below `accel`, m/s^2 (None = `accel`).
        # Observations and actions stay in `accel` units, so a checkpoint
        # trained at `accel` continues unchanged; its commanded cap and the
        # guard's braking are held to this. The far side keeps `accel`.
        body_accel=None,
        workspace_bounds_mm=None,
        thermal_path=DEFAULT_MODEL,
        edge_dwell_weight=0.,
        edge_dwell_band=.06,
        project_rail_contacts=False,
        paddle_restitution_range=None,
        paddle_tangential_range=None,
        seed=0,
        realistic=True,
        report_sensing=False,
        randomize=True,
        games=False,
        goals_only=False,
        game_fraction=None,
        load_weight=0.15,
        load_energy_weight=2.,
        load_holding_weight=0.,
        load_holding_horizon=15.,
        capture_weight=2.0,
        capture_max_speed=0.65,
        capture_duration=0.12,
        capture_depth_margin=0.0,
        slow_cushion_weight=0.0,
        slow_receiving_fraction=0.0,
        control_speed_scale=2.0,
        conversion_weight=4.0,
        capture_first=False,
        receive_drill=False,
        productive_receive_drill=False,
        shot_power_weight=2.0,
        shot_power_exponent=1.0,
        off_target_penalty=1.0,
        conversion_speed_weight=0.0,
        discount=0.995,
        warm_start_max=0.8,
        warm_game_start=False,
        terminate_overload=False,
        fixed_practice_roles=False,
        random_practice_opponent=False,
        fixed_opponent_style_fraction=0.0,
        shutdown_penalty=100.0,
        game_goal_weight=25.0,
        skill_goal_weight=10.0,
        skill_concede_weight=12.0,
        turnover_weight=25.0,
        practice_selfplay_fraction=0.0,
        reward_scale=1.0,
        shutdown_level=1.0,
        practice_defense_fraction=0.25,
        defense_min_speed=2.0,
        defense_max_speed=12.0,
        wide_defense=False,
        random_defense_start_fraction=0.0,
        defense_clear_reward=0.0,
        defense_block_only=False,
        defense_followthrough_fraction=0.0,
        defense_windup_fraction=0.0,
        shot_speed_scale=6.0,
        conversion_speed_scale=5.0,
        receiving_min_speed=0.6,
        receiving_max_speed=None,
        rushed_shot_penalty=0.0,
        thermal_gain=None,
        shot_conditioned=False,
        shot_request="random",
        shot_request_weight=0.0,
        wrong_shot_penalty=0.0,
        fallback_shot_scale=0.0,
        unproductive_return_penalty=0.0,
        setup_weight=3.0,
        setup_avoid_puck=False,
        shot_setup_fraction=0.0,
        control_potential_weight=0.0,
        continuous_rallies=False,
        possession_followthrough=False,
        recovery_fraction=0.0,
        recovery_min_speed=0.15,
        recovery_max_speed=1.2,
        recovery_easy_fraction=0.0,
        recovery_easy_arc=0.0,
        recovery_capture_bonus=0.0,
        recovery_fallback_scale=0.0,
        recovery_cushion_bonus=0.0,
        recovery_cushion_signed=False,
        recovery_get_ahead_bonus=0.0,
        recovery_approach_weight=0.0,
        readiness_weight=0.0,
        readiness_cost_weight=0.0,
        defensive_depth_weight=0.0,
        defensive_depth_target=.30,
        roam_weight=0.0,
        game_shaping_scale=1.0,
        game_prepared_shot_weight=0.0,
        selfplay_lift=True,
        possession_delay_weight=0.0,
        calm_accel_weight=0.0,
        calm_speed=1.5,
        calm_own_half_scale=0.25,
        calm_accel_power=2.0,
        game_episode_seconds=30.0,
        stationary_failure_penalty=0.0,
        stationary_rest_fraction=0.0,
        stationary_replay=None,
        stationary_replay_fraction=0.0,
        correlated_warm_fraction=0.0,
        cold_practice_fraction=0.0,
        cold_game_start_fraction=0.0,
        edge_drill_fraction=0.0,
        corner_drill_fraction=0.0,
        edge_recovery_weight=0.0,
        edge_approach_weight=0.0,
        edge_clearance_weight=0.0,
        slow_exit_penalty=0.0,
        readiness_lateral_uncertainty=0.0,
        defense_windup_lateral_speed=0.0,
        defense_windup_bank_fraction=0.0,
        # Opt-in table fidelity; airhockey.table_fidelity builds these.
        # None = off; True = the measured model; a dict overrides its fields.
        speed_restitution=None,
        mallet_lift=None,
        table_sensing=None,
        command_delay_range=None,
        late_command_probability=None,
        mallet_compliance=None,
        goal_posts=None,
        puck_physics=None,
        # Opt-in table-faithful training (ai/recipes/table-faithful-20261110).
        # People at the far end: this share of full-game slots, a tier and a
        # new person drawn per game (airhockey.training_proxies).
        human_proxy_share=0.0,
        human_proxy_tiers=("table",),
        # Share of defense-drill slots where such a person strikes a puck
        # lying (or, for the moving share, arriving) on the far half, at
        # planned release speeds drawn from the band.
        defense_strike_fraction=0.0,
        defense_strike_speed=(4.0, 9.0),
        defense_strike_moving_fraction=0.0,
        # Relative weight of left-bank requests under shot_request="random".
        left_bank_request_weight=1.0,
        # Share of the learner's possessions with NO request (all-zero
        # input): any aimed route earns the request bonus, none is wrong.
        free_request_share=0.0,
        # Physical-motion costs; see MOTION_COLUMNS for what each one charges.
        accel_duty_weight=0.0,
        accel_duty_threshold=60.0,
        reversal_weight=0.0,
        reversal_speed=1.5,
        far_cap_weight=0.0,
        far_cap_threshold=40.0,
        # Start every game slot at its own point of the game clock.
        stagger_games=False,
        # Round 2 (2026-11-10, after v5a; ai/recipes/table-faithful-20261110).
        # Cost per second a puck has lain within reach on the own half for
        # longer than the grace: the table has no referee.
        dead_puck_weight=0.0,
        dead_puck_grace=1.0,
        # Calm-accel scale while such a puck (slow, own half, within reach)
        # is waiting to be struck; None = calm_own_half_scale as before.
        calm_reachable_scale=None,
        # Cost per tick the motion guard replaced the learner's command, and
        # per tick it could not resolve it.
        guard_weight=0.0,
        guard_unresolved_weight=0.0,
        # Charge the far-half cap only while the mallet is slower than this
        # (m/s): the brake after a strike is not the idle cap. None = always.
        far_cap_max_speed=None,
        # Cost per second, quadratic in the realised acceleration above the
        # threshold: weight * (a^2 - threshold^2) / cap^2.
        accel_effort_weight=0.0,
        accel_effort_threshold=40.0,
        # Cost per metre moved while the table is calm (the calm factor of
        # the calm-accel cost), in full games: the cap may be low and the
        # mallet still walk. Counted in every slot.
        idle_speed_weight=0.0,
        # Share of stationary drills: a puck at rest in the forward strip
        # with the opposite rail's bank requested, the mallet in v4/v5a's
        # hover behind it and the hover as its previous action.
        cross_bank_drill_fraction=0.0,
        # Share of corner drills whose mallet starts anywhere in the workspace.
        corner_far_start_fraction=0.0,
        # Round 4 (2026-11-10, after a3; ai/recipes/table-faithful-20261110).
        # With far_cap_max_speed: a tick begun at or above that mallet speed
        # is free of the far-cap cost only within this many seconds of the
        # learner's last puck contact (the brake after its own strike); the
        # walk back to guard is charged at any speed. None = free at any time.
        far_cap_brake_seconds=None,
        # Cost per second of the cap fraction above the 5% floor while a puck
        # has lain within reach past the grace (the dead-puck clock): the run
        # into a strike is over by then, and a cap still raised is a dither.
        dead_puck_cap_weight=0.0,
        dead_puck_cap_grace=2.5,
        # Share of stationary drills with the puck at rest at the edge of
        # reach where no other drill puts it: the last 50 mm past the
        # mallet's forward limit (across the whole width), or against a side
        # rail on the forward part of the half.
        reach_edge_drill_fraction=0.0,
        rail_rest_drill_fraction=0.0,
        defense_motion_scale=1.0,
        own_motion_scale=1.0,
        own_reversal_scale=None,
        incoming_motion_scale=1.0,
        prepared_shot_speed_max=6.0,
        prepared_shot_speed_exponent=1.0,
        prepared_shot_open_weight=0.0,
        prepared_shot_clean_margin=0.0,
        substep_accel_effort_weight=0.0,
        substep_accel_effort_threshold=40.0,
        jerk_weight=0.0,
        jerk_threshold=200.0,
        incoming_cap_weight=0.0,
        incoming_cap_threshold=35.0,
        edge_drill_max_load=None,
        fringe_drill_max_load=None,
        # Share of stationary drills with a slow puck on the back rail
        # between the corners, the state before a wedged corner puck.
        back_rail_drill_fraction=0.0,
        # Cost, once per entry, when a puck the learner touched goes into a
        # back-corner pocket slower than CORNER_POCKET_ENTRY_SPEED and comes
        # to lie there.
        own_corner_weight=0.0,
        # info["anchor_zone"] only (which training-only label source a lying
        # puck gets; no reward, observation or draw). A puck lying in a
        # side-rail strip forward of this y is ANCHOR_OPEN, not ANCHOR_RAIL:
        # the reference (v4) leaves those, the teacher strikes them. None =
        # the whole strip is the reference's.
        anchor_side_rail_open_y=None,
        # A puck lying further than this past the mallet-centre box's front
        # edge is ANCHOR_NONE: the teacher hovers behind it at 90 m/s^2
        # without striking, and its cap is the label. None = ANCHOR_OPEN.
        anchor_front_margin=None,
    ):
        if goals_only and (terminate_overload or receive_drill or productive_receive_drill or possession_followthrough):
            raise ValueError('goals-only training requires full games without auxiliary drill/overload terminations')
        if (not np.isfinite([defensive_depth_weight, defensive_depth_target]).all()
                or defensive_depth_weight < 0 or not 0 < defensive_depth_target < .8):
            raise ValueError("invalid defensive depth shaping")
        self.defensive_depth_weight = defensive_depth_weight
        self.defensive_depth_target = defensive_depth_target
        # DIFFICULTY MODELS (2026-11-18): a deliberately worse defender that
        # is still fast. Pays per second for standing FORWARD of the guard
        # depth while the opponent prepares, the opposite of the depth cost,
        # so the model comes out of its goal and can be shot past.
        if not np.isfinite(roam_weight) or roam_weight < 0:
            raise ValueError("roam_weight must be finite and non-negative")
        self.roam_weight = float(roam_weight)
        # Scale of the GUIDANCE in full-game slots: the event income (shots,
        # captures, conversions, requests, slow-exit and unproductive-return
        # costs, both seats), the passive-return cost and the setup / control
        # potentials. 0 leaves a game paying goals, the physical costs (load,
        # calm accel, accel duty and effort, reversals, far cap, guard, idle
        # speed, edge dwell, shutdown) and the rules that stand in for a
        # referee (dead puck, possession delay, turnover). Drills keep theirs.
        if not np.isfinite(game_shaping_scale) or not 0 <= game_shaping_scale <= 1:
            raise ValueError("game_shaping_scale must be in [0,1]")
        self.game_shaping_scale = float(game_shaping_scale)
        # One payment that does not go through game_shaping_scale, in
        # full-game slots only and for the learner only: this much for a shot
        # the learner strikes from a CAPTURED puck (slower than
        # capture_max_speed at its mallet for capture_duration, and not let go
        # since) that is on target, times a speed ramp from 0 at 2 m/s to 1
        # at 6 m/s. A shot at a moving puck earns none of it. 0 = off.
        if not np.isfinite(game_prepared_shot_weight) or game_prepared_shot_weight < 0:
            raise ValueError("game_prepared_shot_weight must be non-negative")
        self.game_prepared_shot_weight = float(game_prepared_shot_weight)
        # False: the learner's mallet does not lift in a full game against a
        # NEURAL far side (it still does against people and in drills). With
        # mallet_lift far_body=False, as every arm since a2 has it, only the
        # learner's mallet lifts, and a game against a copy of itself is not
        # a contest: v4.4.0 conceded 0.70 goals a minute to its own snapshots
        # at 0.71 lifts a minute and scored 0.07.
        self.selfplay_lift = bool(selfplay_lift)
        self.goals_only = bool(goals_only)
        games = games or self.goals_only
        continuous_rallies = continuous_rallies or self.goals_only
        super().__init__(
            n_envs,
            seed=seed,
            realistic=realistic,
            randomize=randomize,
            load_soft_start=0.8,
            accel=accel,
            workspace_bounds_mm=workspace_bounds_mm,
            thermal_path=thermal_path,
        )
        if body_accel is not None and not 5 < body_accel <= accel:
            raise ValueError('body_accel must be above 5 m/s^2 and no higher than accel')
        self.body_accel = None if body_accel is None or body_accel >= accel else float(body_accel)
        if not np.isfinite([edge_dwell_weight,edge_dwell_band]).all() or edge_dwell_weight<0 or edge_dwell_band<=0:
            raise ValueError('invalid edge dwell penalty')
        self.edge_dwell_weight,self.edge_dwell_band=edge_dwell_weight,edge_dwell_band
        self.engine.project_rail_contacts = bool(project_rail_contacts)
        # Opt-in paddle contact randomisation (batch_physics); None = historical.
        for name, value in (("paddle_restitution_range", paddle_restitution_range),
                            ("paddle_tangential_range", paddle_tangential_range)):
            if value is None:
                continue
            lo, hi = (float(v) for v in value)
            if not (0 < lo <= hi <= 1):
                raise ValueError(f"{name} must satisfy 0 < low <= high <= 1")
            setattr(self.engine, name, (lo, hi))
        # Table fidelity (opt-in): measured robot-mallet contact, contact
        # failure, camera dropouts and command latency. A robot-bodied far
        # side is the same machine and gets all of them; a free body (the
        # human proxy, the scripted kinds) keeps its contact and its eyes.
        for enable, option in ((self.engine.enable_speed_restitution, speed_restitution),
                               (self.engine.enable_mallet_lift, mallet_lift),
                               (self.engine.enable_puck_physics, puck_physics),
                               (self.base.enable_table_sensing, table_sensing)):
            if option is None or option is False:
                continue
            enable(**({} if option is True else dict(option)))
        if command_delay_range is not None or late_command_probability is not None:
            self.base.enable_command_jitter(command_delay_range, late_command_probability)
        if mallet_compliance is not None and mallet_compliance is not False:
            self.base.enable_mallet_compliance(**({} if mallet_compliance is True else dict(mallet_compliance)))
        self.engine.goal_posts = bool(goal_posts)
        if report_sensing and self.base._perception is not None:
            self.base.enable_report_estimator()
        if not 0 <= recovery_fraction <= 1:
            raise ValueError("recovery fraction must be in [0,1]")
        if any(not np.isfinite(x) or x < 0 for x in (readiness_weight, readiness_cost_weight, possession_delay_weight, calm_accel_weight, calm_own_half_scale, recovery_capture_bonus, recovery_cushion_bonus, recovery_get_ahead_bonus, recovery_approach_weight)):
            raise ValueError("possession reward weights must be finite and nonnegative")
        if not np.isfinite(game_episode_seconds) or game_episode_seconds <= 0:
            raise ValueError("game episode duration must be finite and positive")
        if possession_followthrough and receive_drill:
            raise ValueError("followthrough cannot use capture-only termination")
        self.continuous_rallies = continuous_rallies
        if not np.isfinite([slow_exit_penalty, readiness_lateral_uncertainty, defense_windup_lateral_speed]).all() or min(slow_exit_penalty, readiness_lateral_uncertainty, defense_windup_lateral_speed) < 0:
            raise ValueError("possession loss and release variability settings must be finite and nonnegative")
        self.slow_exit_penalty = slow_exit_penalty
        self.readiness_lateral_uncertainty = readiness_lateral_uncertainty
        self.defense_windup_lateral_speed = defense_windup_lateral_speed
        self.slow_possession_losses = np.zeros((2, n_envs), int)
        self._slow_loss_paid = np.zeros((2, n_envs), bool)
        if not np.isfinite(edge_drill_fraction) or not 0 <= edge_drill_fraction <= 1:
            raise ValueError("edge drill fraction must be within [0,1]")
        if not np.isfinite([edge_recovery_weight, edge_approach_weight, edge_clearance_weight]).all() or min(edge_recovery_weight, edge_approach_weight, edge_clearance_weight) < 0:
            raise ValueError("edge reward weights must be finite and nonnegative")
        self.edge_drill_fraction = edge_drill_fraction
        if not np.isfinite(corner_drill_fraction) or not 0<=corner_drill_fraction<=1:
            raise ValueError('corner drill fraction must be in [0,1]')
        self.corner_drill_fraction=corner_drill_fraction
        self.edge_recovery_weight = edge_recovery_weight
        self.edge_approach_weight = edge_approach_weight
        self.edge_clearance_weight = edge_clearance_weight
        self.edge_drill = np.zeros(n_envs, bool)
        self._edge_contact = np.zeros((2, n_envs), bool)
        self._edge_paid = np.zeros((2, n_envs), bool)
        self.edge_recovery_count = np.zeros((2, n_envs), int)
        self.possession_followthrough = possession_followthrough
        self.recovery_fraction = recovery_fraction
        if not np.isfinite([recovery_min_speed, recovery_max_speed]).all() or not 0 < recovery_min_speed <= recovery_max_speed:
            raise ValueError("invalid outgoing recovery speed range")
        self.recovery_min_speed, self.recovery_max_speed = recovery_min_speed, recovery_max_speed
        if not 0 <= recovery_easy_fraction <= 1:
            raise ValueError("recovery easy fraction must be in [0,1]")
        self.recovery_easy_fraction = recovery_easy_fraction
        if not np.isfinite(recovery_easy_arc) or not 0 <= recovery_easy_arc <= np.pi:
            raise ValueError("recovery easy arc must be in [0,pi] radians")
        self.recovery_easy_arc = recovery_easy_arc
        self.recovery_capture_bonus = recovery_capture_bonus
        if not np.isfinite(recovery_fallback_scale) or not 0 <= recovery_fallback_scale <= 1:
            raise ValueError("recovery fallback scale must be in [0,1]")
        self.recovery_fallback_scale = recovery_fallback_scale
        self._recovery_fast_fallback = np.zeros(n_envs, bool)
        self.recovery_cushion_bonus = recovery_cushion_bonus
        self.recovery_cushion_signed = recovery_cushion_signed
        self.recovery_get_ahead_bonus = recovery_get_ahead_bonus
        self._recovery_started_behind = np.zeros(n_envs, bool)
        self._recovery_ahead_paid = np.zeros(n_envs, bool)
        if not 0 <= cold_game_start_fraction <= 1:
            raise ValueError("cold game start fraction must be in [0,1]")
        self.cold_game_start_fraction = cold_game_start_fraction
        self.recovery_approach_weight = recovery_approach_weight
        if not np.isfinite(stationary_failure_penalty) or stationary_failure_penalty < 0 or not 0 <= stationary_rest_fraction <= 1:
            raise ValueError("invalid stationary completion curriculum")
        self.stationary_failure_penalty = stationary_failure_penalty
        self.stationary_rest_fraction = stationary_rest_fraction
        if not 0 <= stationary_replay_fraction <= 1 or not 0 <= correlated_warm_fraction <= 1:
            raise ValueError("invalid replay/warm curriculum fraction")
        self.stationary_replay_fraction = stationary_replay_fraction
        self.correlated_warm_fraction = correlated_warm_fraction
        if not 0 <= cold_practice_fraction <= 1:
            raise ValueError("cold practice fraction must be within [0,1]")
        self.cold_practice_fraction = cold_practice_fraction
        self.stationary_replay = None
        if stationary_replay is not None:
            with np.load(stationary_replay) as replay:
                self.stationary_replay = {k: replay[k].copy() for k in ('puck', 'paddle', 'previous_action', 'request')}
                source=json.loads(str(replay['environment_options'])) if 'environment_options' in replay else dict(accel=60,workspace_bounds_mm=None)
                from airhockey.neural_coordinates import action_coordinates
                self.stationary_replay['previous_action']=action_coordinates(
                    self.stationary_replay['previous_action'],source,
                    dict(accel=accel,workspace_bounds_mm=workspace_bounds_mm))
                if 'initial_load' in replay:
                    self.stationary_replay['initial_load']=replay['initial_load'].copy()
            count = len(self.stationary_replay['puck'])
            for key, width in (('puck',4),('paddle',2),('previous_action',6),('request',3)):
                if self.stationary_replay[key].shape != (count,width) or not count or not np.isfinite(self.stationary_replay[key]).all():
                    raise ValueError("invalid stationary failure replay")
            if 'initial_load' in self.stationary_replay:
                levels=self.stationary_replay['initial_load']
                if levels.shape!=(count,8):raise ValueError('invalid replay load shape')
                unspecified=np.isnan(levels).all(axis=1)
                valid=np.isfinite(levels).all(axis=1)&(levels>=0).all(axis=1)&(levels<shutdown_level).all(axis=1)
                if not (unspecified|valid).all():raise ValueError('replay loads must be below shutdown, or entirely unspecified')
        elif stationary_replay_fraction:
            raise ValueError("stationary replay fraction needs a dataset")
        self.readiness_weight = readiness_weight
        self.readiness_cost_weight = readiness_cost_weight
        self._readiness_running_cost = np.zeros(n_envs)
        self.possession_delay_weight = possession_delay_weight
        if not np.isfinite(calm_speed) or calm_speed <= 0:
            raise ValueError("calm_speed must be positive")
        self.calm_accel_weight = calm_accel_weight
        self.calm_speed = calm_speed
        self.calm_own_half_scale = calm_own_half_scale
        if calm_accel_power not in (1.0, 2.0):
            raise ValueError("calm_accel_power must be 1 (linear above the 5% floor) or 2 (squared)")
        self.calm_accel_power = calm_accel_power
        self.calm_seconds = np.zeros(n_envs)
        self.calm_cap_seconds = np.zeros(n_envs)
        self.calm_high_cap_seconds = np.zeros(n_envs)
        if (not np.isfinite([accel_duty_weight, reversal_weight, far_cap_weight, reversal_speed]).all()
                or min(accel_duty_weight, reversal_weight, far_cap_weight) < 0 or reversal_speed <= 0):
            raise ValueError("motion cost weights must be finite and nonnegative, the reversal speed positive")
        if not np.isfinite([accel_duty_threshold, far_cap_threshold]).all() or min(accel_duty_threshold, far_cap_threshold) <= 0:
            raise ValueError("motion cost thresholds must be finite and positive")
        self.accel_duty_weight, self.accel_duty_threshold = accel_duty_weight, accel_duty_threshold
        self.reversal_weight, self.reversal_speed = reversal_weight, reversal_speed
        self.far_cap_weight, self.far_cap_threshold = far_cap_weight, far_cap_threshold
        # Cumulative like calm_seconds: never cleared by reset.
        self.motion_totals = np.zeros((n_envs, len(MOTION_COLUMNS)))
        self._velocity_ring = np.zeros((REVERSAL_WINDOW_TICKS, n_envs, 2))
        self._velocity_head = 0
        self._reversal_clock = np.full(n_envs, np.inf)
        for value in (dead_puck_weight, dead_puck_grace, guard_weight, guard_unresolved_weight,
                      accel_effort_weight, idle_speed_weight):
            if not np.isfinite(value) or value < 0:
                raise ValueError("round-2 cost weights and the dead-puck grace must be finite and nonnegative")
        if not np.isfinite(accel_effort_threshold) or accel_effort_threshold < 0:
            raise ValueError("accel effort threshold must be finite and nonnegative")
        if calm_reachable_scale is not None and (not np.isfinite(calm_reachable_scale) or calm_reachable_scale < 0):
            raise ValueError("calm reachable scale must be finite and nonnegative")
        if far_cap_max_speed is not None and (not np.isfinite(far_cap_max_speed) or far_cap_max_speed <= 0):
            raise ValueError("far-cap mallet speed limit must be positive and finite")
        for fraction in (cross_bank_drill_fraction, corner_far_start_fraction):
            if not np.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError("drill fractions must be in [0,1]")
        self.dead_puck_weight, self.dead_puck_grace = dead_puck_weight, dead_puck_grace
        self.calm_reachable_scale = calm_reachable_scale
        self.guard_weight, self.guard_unresolved_weight = guard_weight, guard_unresolved_weight
        self.far_cap_max_speed = far_cap_max_speed
        self.accel_effort_weight, self.accel_effort_threshold = accel_effort_weight, accel_effort_threshold
        self.idle_speed_weight = idle_speed_weight
        self.cross_bank_drill_fraction = cross_bank_drill_fraction
        self.corner_far_start_fraction = corner_far_start_fraction
        self.dead_puck_clock = np.zeros(n_envs)
        for value in (dead_puck_cap_weight, dead_puck_cap_grace, own_corner_weight):
            if not np.isfinite(value) or value < 0:
                raise ValueError("round-4 cost weights and the dead-puck cap grace must be finite and nonnegative")
        for fraction in (reach_edge_drill_fraction, back_rail_drill_fraction, rail_rest_drill_fraction):
            if not np.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError("drill fractions must be in [0,1]")
        if far_cap_brake_seconds is not None and (
                far_cap_max_speed is None or not np.isfinite(far_cap_brake_seconds) or far_cap_brake_seconds <= 0):
            raise ValueError("the far-cap brake window must be positive and needs far_cap_max_speed")
        for value in (anchor_side_rail_open_y, anchor_front_margin):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError("anchor zone limits must be finite and nonnegative")
        self.far_cap_brake_seconds = far_cap_brake_seconds
        self.dead_puck_cap_weight, self.dead_puck_cap_grace = dead_puck_cap_weight, dead_puck_cap_grace
        self.reach_edge_drill_fraction = reach_edge_drill_fraction
        self.back_rail_drill_fraction = back_rail_drill_fraction
        self.rail_rest_drill_fraction = rail_rest_drill_fraction
        if not np.isfinite(defense_motion_scale) or defense_motion_scale < 1:
            raise ValueError("defense_motion_scale must be finite and at least 1")
        self.defense_motion_scale = defense_motion_scale
        if not np.isfinite(own_motion_scale) or not 0 <= own_motion_scale <= 1:
            raise ValueError("own_motion_scale must be finite and in [0,1]")
        self.own_motion_scale = float(own_motion_scale)
        if own_reversal_scale is not None and (not np.isfinite(own_reversal_scale) or own_reversal_scale < 0):
            raise ValueError("own_reversal_scale must be finite and nonnegative")
        self.own_reversal_scale = None if own_reversal_scale is None else float(own_reversal_scale)
        if not np.isfinite(incoming_motion_scale) or incoming_motion_scale < 1:
            raise ValueError("incoming_motion_scale must be finite and at least 1")
        self.incoming_motion_scale = incoming_motion_scale
        if not np.isfinite(prepared_shot_speed_max) or prepared_shot_speed_max <= 2.0:
            raise ValueError("prepared_shot_speed_max must be finite and above 2.0")
        if not np.isfinite(prepared_shot_speed_exponent) or prepared_shot_speed_exponent <= 0:
            raise ValueError("prepared_shot_speed_exponent must be finite and positive")
        if not np.isfinite(prepared_shot_open_weight) or prepared_shot_open_weight < 0:
            raise ValueError("prepared_shot_open_weight must be finite and nonnegative")
        if not np.isfinite(prepared_shot_clean_margin) or prepared_shot_clean_margin < 0:
            raise ValueError("prepared_shot_clean_margin must be finite and nonnegative")
        self.prepared_shot_speed_max = float(prepared_shot_speed_max)
        self.prepared_shot_speed_exponent = float(prepared_shot_speed_exponent)
        self.prepared_shot_open_weight = float(prepared_shot_open_weight)
        self.prepared_shot_clean_margin = float(prepared_shot_clean_margin)
        self._step_free_fast_aimed = np.zeros(n_envs, bool)
        for value in (substep_accel_effort_weight, substep_accel_effort_threshold,
                      jerk_weight, jerk_threshold, incoming_cap_weight):
            if not np.isfinite(value) or value < 0:
                raise ValueError("substep/jerk/incoming-cap weights and thresholds must be finite and nonnegative")
        if not np.isfinite(incoming_cap_threshold) or incoming_cap_threshold <= 0:
            raise ValueError("incoming_cap_threshold must be finite and positive")
        self.substep_accel_effort_weight = float(substep_accel_effort_weight)
        self.substep_accel_effort_threshold = float(substep_accel_effort_threshold)
        self.jerk_weight = float(jerk_weight)
        self.jerk_threshold = float(jerk_threshold)
        self.incoming_cap_weight = float(incoming_cap_weight)
        self.incoming_cap_threshold = float(incoming_cap_threshold)
        self._prev_realized_accel = np.zeros((n_envs, 2))
        self._has_prev_accel = np.zeros(n_envs, bool)
        if edge_drill_max_load is not None and not 0.05 < edge_drill_max_load <= 1:
            raise ValueError("edge_drill_max_load must be above 0.05 and at most 1")
        self.edge_drill_max_load = edge_drill_max_load
        if fringe_drill_max_load is not None and not 0.05 < fringe_drill_max_load <= 1:
            raise ValueError("fringe_drill_max_load must be above 0.05 and at most 1")
        self.fringe_drill_max_load = fringe_drill_max_load
        self.own_corner_weight = own_corner_weight
        self.anchor_side_rail_open_y = anchor_side_rail_open_y
        self.anchor_front_margin = anchor_front_margin
        # Corner pocket: was the puck in it, did the learner send it there
        # slowly, and has that entry been counted.
        self._pocket_inside = np.zeros(n_envs, bool)
        self._pocket_owned = np.zeros(n_envs, bool)
        self._pocket_counted = np.zeros(n_envs, bool)
        self.stagger_games = bool(stagger_games)
        self._stagger_pending = np.ones(n_envs, bool)
        if not np.isfinite(left_bank_request_weight) or left_bank_request_weight <= 0:
            raise ValueError("left-bank request weight must be positive and finite")
        if left_bank_request_weight != 1 and shot_request != "random":
            raise ValueError("left-bank request weight needs shot_request='random'")
        if not np.isfinite(free_request_share) or not 0 <= free_request_share <= 1:
            raise ValueError("free request share must be in [0,1]")
        if free_request_share and (shot_request != "random" or not shot_conditioned):
            raise ValueError("free requests need a shot-conditioned player and shot_request='random'")
        self.free_request_share = float(free_request_share)
        for fraction in (human_proxy_share, defense_strike_fraction, defense_strike_moving_fraction):
            if not np.isfinite(fraction) or not 0 <= fraction <= 1:
                raise ValueError("human proxy and strike-drill shares must be in [0,1]")
        self.human_proxy_share = human_proxy_share
        self.human_proxy_tiers = tuple(human_proxy_tiers)
        self.defense_strike_fraction = defense_strike_fraction
        self.defense_strike_speed = tuple(float(v) for v in defense_strike_speed)
        self.defense_strike_moving_fraction = defense_strike_moving_fraction
        self.strike_drill = np.zeros(n_envs, bool)
        # Built at the first reset, when the slot layout is known.
        self.people = None
        self._people_seed = seed
        self._people_wanted = bool(human_proxy_share or defense_strike_fraction)
        self._people_rows = np.zeros(0, dtype=int)
        self._stagger_rng = np.random.default_rng([int(seed) % 2**32, 20261111])
        self._people_row = np.full(n_envs, -1)
        self._people_game = np.zeros(n_envs, bool)
        self._strike_slot = np.zeros(n_envs, bool)
        self._far_view_cache = None
        self.game_episode_seconds = game_episode_seconds
        self.recovery_drill = np.zeros(n_envs, bool)
        if continuous_rallies:
            self.base.SHOT_CLOCK_S = 0
            self.base._stuck_unattended_steps = round(8 / self.base.action_dt)
            self.base._stuck_attended_steps = round(8 / self.base.action_dt)
            self.base.stuck_relaunch_filter = self._unreachable_dead_puck
        if thermal_gain is not None:
            if not np.isfinite(thermal_gain) or thermal_gain <= 0:
                raise ValueError("thermal gain must be finite and positive")
            for load_model in self.loads:
                load_model.gain[:] = thermal_gain
        self.stage = stage
        self.games = games
        if game_fraction is not None and not 0 <= game_fraction <= 1:
            raise ValueError("game fraction must be in [0,1]")
        self.game_fraction_override = game_fraction
        self.load_weight = load_weight
        if not np.isfinite(load_energy_weight) or load_energy_weight < 0:
            raise ValueError("load energy weight must be finite and nonnegative")
        if not np.isfinite([load_holding_weight,load_holding_horizon]).all() or load_holding_weight < 0 or load_holding_horizon <= 0:
            raise ValueError("invalid holding-load reward settings")
        for model in self.loads:
            if load_holding_weight and not model.spatial:
                raise ValueError("holding-load reward requires a spatial current model")
            model.energy_weight = float(load_energy_weight)
            model.holding_forecast_weight = float(load_holding_weight)
            model.holding_forecast_seconds = float(load_holding_horizon)
        for value in (capture_max_speed, capture_duration, control_speed_scale):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("capture speed, duration and potential speed scale must be positive")
        if not np.isfinite(capture_depth_margin) or not 0 <= capture_depth_margin <= .3:
            raise ValueError("invalid capture depth margin")
        if not np.isfinite(slow_cushion_weight) or slow_cushion_weight < 0:
            raise ValueError("invalid slow cushioning reward")
        if not 0 <= slow_receiving_fraction <= 1:
            raise ValueError("invalid slow receiving fraction")
        self.capture_max_speed = capture_max_speed
        self.capture_duration = capture_duration
        self.capture_depth_margin = capture_depth_margin
        self.slow_cushion_weight = slow_cushion_weight
        self.slow_receiving_fraction = slow_receiving_fraction
        self.control_speed_scale = control_speed_scale
        self.capture_weight = capture_weight
        self.conversion_weight = conversion_weight
        self.capture_first = capture_first
        self.receive_drill = receive_drill
        self.productive_receive_drill = productive_receive_drill
        if receive_drill and productive_receive_drill:
            raise ValueError("choose capture-only or productive receiving drills, not both")
        self.shot_power_weight = shot_power_weight
        if not np.isfinite(shot_power_exponent) or not 1 <= shot_power_exponent <= 4:
            raise ValueError("shot power exponent must be in [1,4]")
        self.shot_power_exponent = shot_power_exponent
        self.wide_defense = wide_defense
        self.off_target_penalty = off_target_penalty
        self.conversion_speed_weight = conversion_speed_weight
        self.discount = discount
        self.warm_start_max = warm_start_max
        self.terminate_overload = terminate_overload
        self.fixed_practice_roles = fixed_practice_roles
        self.random_practice_opponent = random_practice_opponent
        if not 0 <= fixed_opponent_style_fraction <= 1:
            raise ValueError("fixed opponent style fraction must be in [0,1]")
        self.fixed_opponent_style_fraction = fixed_opponent_style_fraction
        if not np.isfinite(shutdown_penalty) or shutdown_penalty < 0 or (shutdown_penalty == 0 and not goals_only):
            raise ValueError("shutdown penalty must be positive and finite")
        self.shutdown_penalty = shutdown_penalty
        self.game_goal_weight = game_goal_weight
        self.skill_goal_weight = skill_goal_weight
        self.skill_concede_weight = skill_concede_weight
        self.turnover_weight = turnover_weight
        if not 0 <= practice_selfplay_fraction <= 1:
            raise ValueError("practice self-play fraction must be in [0,1]")
        if practice_selfplay_fraction and stage < 3:
            raise ValueError(
                "practice self-play requires neural opponent actions (stage >=3)"
            )
        self.practice_selfplay_fraction = practice_selfplay_fraction
        self.reward_scale = reward_scale
        if not 0 < shutdown_level <= 1 or warm_start_max > shutdown_level:
            raise ValueError("shutdown level must cover warm starts and be in (0,1]")
        if not 0 <= practice_defense_fraction <= 1:
            raise ValueError("practice defense fraction must be in [0,1]")
        self.shutdown_level = shutdown_level
        self.practice_defense_fraction = practice_defense_fraction
        if not np.isfinite(defense_max_speed) or not 8<=defense_max_speed<=20:
            raise ValueError('defense maximum must be in [8,20] m/s')
        self.defense_max_speed=defense_max_speed
        self.cfg.max_puck_speed=max(self.cfg.max_puck_speed,defense_max_speed)
        if not 0 < defense_min_speed <= (defense_max_speed if stage >= 4 else 4 + 2 * min(stage, 2)):
            raise ValueError("defense minimum exceeds the stage's speed range")
        if not 0 <= random_defense_start_fraction <= 1:
            raise ValueError("random defense start fraction must be in [0,1]")
        if not np.isfinite(defense_clear_reward) or defense_clear_reward < 0:
            raise ValueError("defense clear reward must be finite and nonnegative")
        self.defense_min_speed = defense_min_speed
        self.random_defense_start_fraction = random_defense_start_fraction
        self.defense_clear_reward = defense_clear_reward
        self.defense_block_only = bool(defense_block_only)
        # A share of block-only defense drills that go on after the block:
        # the block is paid as usual, then the rebound is the learner's to
        # recover (get ahead of it, control it, shoot) until it leaves the
        # half. Block-only drills end at the block, so nothing in them ever
        # taught what to do with the puck the block leaves behind.
        if not 0 <= defense_followthrough_fraction <= 1 or (defense_followthrough_fraction and not defense_block_only):
            raise ValueError("defense followthrough fraction must be in [0,1] and needs defense_block_only")
        self.defense_followthrough_fraction = float(defense_followthrough_fraction)
        self.defense_follow = np.zeros(n_envs, bool)
        self._defense_blocked = np.zeros(n_envs, bool)
        self._defense_deadline = np.full(n_envs, np.inf)
        if not 0 <= defense_windup_fraction <= 1:
            raise ValueError("defense windup fraction must be in [0,1]")
        self.defense_windup_fraction = defense_windup_fraction
        if not np.isfinite(defense_windup_bank_fraction) or not 0 <= defense_windup_bank_fraction <= 1:
            raise ValueError("windup bank fraction must be within [0,1]")
        self.defense_windup_bank_fraction = defense_windup_bank_fraction
        self._windup_bank_side = np.zeros(n_envs, dtype=int)
        self.defense_windup = np.zeros(n_envs, bool)
        self._windup_release = np.full(n_envs, np.inf)
        self._windup_velocity = np.zeros((n_envs, 2))
        self._windup_aim = np.full(n_envs, .5)
        if not 1 < shot_speed_scale <= 12 or not 1 < conversion_speed_scale <= 12:
            raise ValueError("shot reward speed scales must be in (1,12]")
        self.shot_speed_scale = shot_speed_scale
        self.conversion_speed_scale = conversion_speed_scale
        if receiving_max_speed is not None and not 1 <= receiving_max_speed <= 12:
            raise ValueError("receiving maximum speed must be in [1,12]")
        self.receiving_max_speed = receiving_max_speed
        receiving_upper = receiving_max_speed or 1.2 + 0.8 * min(stage, 2)
        if not 0 < receiving_min_speed <= receiving_upper:
            raise ValueError("receiving minimum must be positive and below its maximum")
        self.receiving_min_speed = receiving_min_speed
        if not np.isfinite(rushed_shot_penalty) or rushed_shot_penalty < 0:
            raise ValueError("rushed shot penalty must be finite and nonnegative")
        self.rushed_shot_penalty = rushed_shot_penalty
        self.shot_conditioned = bool(shot_conditioned)
        self.obs_dim = 42 + 3 * self.shot_conditioned
        if shot_request not in ("random", "left", "right", "straight"):
            raise ValueError("shot request must be random, left, right or straight")
        if not 0 <= fallback_shot_scale <= 1:
            raise ValueError("fallback shot scale must be in [0,1]")
        for weight in (shot_request_weight, wrong_shot_penalty, unproductive_return_penalty,
                       setup_weight, control_potential_weight):
            if not np.isfinite(weight) or weight < 0:
                raise ValueError("shot and return reward weights must be nonnegative and finite")
        self.shot_request = shot_request
        self.setup_weight = setup_weight
        self.setup_avoid_puck = setup_avoid_puck
        self.control_potential_weight = control_potential_weight
        if not 0 <= shot_setup_fraction <= 1 or (shot_setup_fraction and not self.shot_conditioned):
            raise ValueError("shot setup curriculum requires conditioning and a fraction in [0,1]")
        self.shot_setup_fraction = shot_setup_fraction
        self.shot_request_weight = shot_request_weight
        self.wrong_shot_penalty = wrong_shot_penalty
        self.fallback_shot_scale = fallback_shot_scale
        self.unproductive_return_penalty = unproductive_return_penalty
        self._shutdown_reset = np.zeros(n_envs, bool)
        self.warm_game_start = warm_game_start
        self._initial_thermal_state = np.ones(n_envs, bool)
        self.base.symmetric_referee = True
        self.base.shot_types = self.shot_conditioned
        self.base._shot_type_p[:] = (
            [0, 1/3, 1/3, 1/3] if shot_request == "random"
            else np.eye(4)[("none", "left", "right", "straight").index(shot_request)]
        )
        if left_bank_request_weight != 1:
            # Both seats' requests: a robot-bodied far side is a copy, and its
            # route 1 is the same x = 0 rail, the one people bank off.
            self.base._shot_type_p[:] = np.array([0, left_bank_request_weight, 1, 1]) / (left_bank_request_weight + 2)
        # The far seat (a copy or a pool snapshot) keeps explicit requests:
        # older snapshots never saw "none" with the puck on their side.
        self._explicit_request_p = self.base._shot_type_p.copy()
        if self.free_request_share:
            self.base._shot_type_p[:] = np.concatenate((
                [self.free_request_share], (1 - self.free_request_share) * self._explicit_request_p[1:]))
        if self.fixed_opponent_style_fraction or self.free_request_share:
            self.base._shot_type_p_opp = np.tile(self._explicit_request_p, (n_envs, 1))
        self.base.max_score = 1000000
        self.base.max_episode_time = 1000000
        self.kind = np.zeros(n_envs, int)
        self.touch_count = np.zeros((2, n_envs), int)
        self.shot_count = np.zeros((2, n_envs), int)
        self.aimed_count = np.zeros((2, n_envs), int)
        self.fast_aimed_count = np.zeros((2, n_envs), int)
        self.unproductive_returns = np.zeros((2, n_envs), int)
        # Axes: body, environment, requested type, executed type.
        # Types: 0 none/unresolved, 1 left bank, 2 right bank, 3 straight.
        self.shot_route_counts = np.zeros((2, n_envs, 4, 4), int)
        self.aimed_route_counts = np.zeros_like(self.shot_route_counts)
        self.last_shot_route = np.zeros((2, n_envs), int)
        self.last_shot_request = np.zeros((2, n_envs), int)
        # The learner's shots of THIS step, for the trainer's route log:
        # [free / requested] x [unresolved, left, right, straight] x
        # [shots, aimed, goals]. A goal goes to the shot it followed.
        self.route_events = np.zeros((n_envs, 2, 4, 3), np.int16)
        self._scoring_shot = np.full((n_envs, 2), -1)
        self.shot_speed_sum = np.zeros((2, n_envs))
        self.shot_speed_histogram = np.zeros((2, n_envs, 5), int)
        self.target_histogram = np.zeros((2, n_envs, 3), int)
        self.turnovers = np.zeros((2, n_envs), int)
        self.entry_outcomes = np.zeros((2, n_envs, 6), int)
        self.entry_speed = np.zeros((2, n_envs))
        self.entry_outcomes_by_speed = np.zeros((2, n_envs, 4, 6), int)
        self.productive_entries_by_speed = np.zeros((2, n_envs, 4), int)
        self.opportunity_entries_by_speed = np.zeros((2, n_envs, 4), int)
        self.productive_opportunities_by_speed = np.zeros((2, n_envs, 4), int)
        self.entry_flags = np.zeros((2, n_envs, 4), bool)
        self.entry_active = np.zeros((2, n_envs), bool)
        self.entry_reachable_time = np.zeros((2, n_envs))
        self.capture_count = np.zeros((2, n_envs), int)
        self.convert_count = np.zeros((2, n_envs), int)
        self.captured = np.zeros((2, n_envs), bool)
        self.capture_paid = np.zeros((2, n_envs), bool)
        self._slow_cushion_touched = np.zeros((2, n_envs), bool)
        self.control_time = np.zeros((2, n_envs))
        self.contact_clock = np.full((2, n_envs), -100.0)
        self.reward_events = np.zeros((2, n_envs))
        self.prepared_events = np.zeros(n_envs)     # game_prepared_shot_weight income, paid at the next reward
        self.guard_changed = np.zeros((2, n_envs), int)
        self.guard_unresolved = np.zeros((2, n_envs), int)
        self.peak_load = np.zeros((2, n_envs))
        self.overload_seconds = np.zeros((2, n_envs))
        self.passive_returns = np.zeros(n_envs, int)
        self.own_touched = np.zeros(n_envs, bool)
        self._potential = np.zeros(n_envs)
        self._last_observation = None
        self.motion_accel_peak = np.zeros((2, n_envs))
        self.motion_speed_peak = np.zeros((2, n_envs))
        self.high_accel_seconds = np.zeros((2, n_envs))
        original_relaunch = self.base._relaunch

        def relaunch(mask, *args, **kwargs):
            ids = np.flatnonzero(mask)
            own = self.engine.puck_y[ids] < 1
            self.turnovers[0, ids[own]] += 1
            self.turnovers[1, ids[~own]] += 1
            return original_relaunch(mask, *args, **kwargs)

        self.base._relaunch = relaunch

    def _motion(self, dt, old_agent_v, old_opp_v):
        super()._motion(dt, old_agent_v, old_opp_v)
        for side, (dyn, old) in enumerate(
            ((self.base._agent_dyn, old_agent_v), (self.base._opp_dyn, old_opp_v))
        ):
            velocity = np.column_stack((dyn["vx"], dyn["vy"]))
            acceleration = np.linalg.norm((velocity - old) / dt, axis=1)
            self.motion_accel_peak[side] = np.maximum(
                self.motion_accel_peak[side], acceleration
            )
            self.motion_speed_peak[side] = np.maximum(
                self.motion_speed_peak[side], np.linalg.norm(velocity, axis=1)
            )
            self.high_accel_seconds[side] += dt * (acceleration > 40)

    def _features(self, base_obs, opponent=False):
        # Measured physical state, command history and measured-load proxy.
        # No drill identity, phase or timer. Optional shot requests are explicit
        # user-facing inputs, held fixed for a possession by the base env.
        from airhockey.neural_observation import neural_features
        dyn = self.base._opp_dyn if opponent else self.base._agent_dyn
        cart = self._cart(dyn, opponent)
        queued = np.column_stack((dyn["command_x"], dyn["command_y"]))
        if opponent:
            queued[:, 1] = self.cfg.height - queued[:, 1]
        return neural_features(
            base_obs, self.last_opp_action if opponent else self.last_action,
            self.loads[int(opponent)].features(),
            np.column_stack((cart.ax, cart.ay)), queued, dyn["command_accel"],
            dyn["max_accel"], self.decoder.low, self.decoder.high,
            shot_conditioned=self.shot_conditioned,
            shot_request=self.base._shot_onehot(
                self.base._shot_type_opp if opponent else self.base._shot_type))

    def critic_context(self):
        # A training-only baseline may observe reward/episode state. These
        # columns never enter the actor, its exploration head, or act().
        return np.column_stack(
            (
                np.eye(4)[self.kind],
                np.where(self.kind == 3, 0, np.minimum(self.elapsed / np.where(self.edge_drill, 12, 4), 1)),
                self.captured.T,
                self.capture_paid.T,
            )
        ).astype(np.float32)

    def _decode(self, action, opponent=False):
        limited = self.body_accel is not None and not opponent
        dyn = self.base._opp_dyn if opponent else self.base._agent_dyn
        if limited:
            from airhockey.neural_coordinates import limit_cap
            action = limit_cap(np.asarray(action), float(np.max(dyn["max_accel"])), self.body_accel)
        target, cap = super()._decode(action, opponent)
        ids = (
            np.flatnonzero(self.base._opp_policy_id == _OPP_POLICY_MAP["external"])
            if opponent
            else np.arange(self.n_envs)
        )
        if not len(ids):
            return target, cap
        previous = np.column_stack((dyn["command_x"], dyn["command_y"]))
        if opponent:
            previous[:, 1] = self.cfg.height - previous[:, 1]
        full = self._cart(dyn, opponent)
        cart = CartState(len(ids))
        for key in CartState.__slots__:
            getattr(cart, key)[:] = getattr(full, key)[ids]
        target[ids], cap[ids], changed, unresolved = guard_command(
            cart,
            target[ids],
            cap[ids],
            previous[ids],
            dyn["command_accel"][ids],
            bounds=self.decoder.bounds,
            max_accel=np.minimum(dyn["max_accel"][ids], self.body_accel) if limited else dyn["max_accel"][ids],
            max_speed=dyn["max_speed"][ids],
            delay=self.base.command_delay_s,
            action_dt=self.base.action_dt,
        )
        self.guard_changed[int(opponent), ids] += changed
        self.guard_unresolved[int(opponent), ids] += unresolved
        return target, cap

    def _contact(self, event):
        side = int(event["body"] != "agent")
        ids = event["indices"]
        first_possession_touch = ~self._slow_cushion_touched[side, ids]
        self._slow_cushion_touched[side, ids] = True
        self.touch_count[side, ids] += 1
        self.entry_flags[side, ids, 0] = True
        self.own_touched[ids] |= side == 0
        incoming, outgoing = (
            event["incoming"].copy(),
            event["outgoing_before_speed_cap"].copy(),
        )
        if side:
            incoming[:, 1] *= -1
            outgoing[:, 1] *= -1
        fresh = self.elapsed[ids] - self.contact_clock[side, ids] > 0.20
        self.contact_clock[side, ids] = self.elapsed[ids]
        speed = np.linalg.norm(outgoing, axis=1)
        outgoing *= np.minimum(1, self.cfg.max_puck_speed / np.maximum(speed, 1e-9))[
            :, None
        ]
        speed = np.minimum(speed, self.cfg.max_puck_speed)
        incoming_speed = np.linalg.norm(incoming, axis=1)
        if self.edge_recovery_weight:
            # Label a slow contact at a side fringe. A later reward requires
            # actual return to the interior; touching alone earns nothing.
            x = self.engine.puck_x[ids]
            fringe = (x < self.decoder.low[0] + .04) | (x > self.decoder.high[0] - .04)
            self._edge_contact[side, ids] |= fringe & (incoming_speed < 2)
        if side == 0 and (self.recovery_cushion_bonus or self.recovery_get_ahead_bonus):
            # Separate approach and cushioning signals for the difficult first
            # catch. Only the first outgoing recovery contact counts;
            # subsequent taps cannot farm it. Full control credit is separate.
            leading = (incoming[:, 1] > .05) & ((event["normal"] * incoming).sum(axis=1) < -.05)
            eligible = self.recovery_drill[ids] & (self.touch_count[side, ids] == 1) & leading
            if self.recovery_get_ahead_bonus:
                # A first leading-side collision also establishes progress
                # from a trailing start. The sampled geometric milestone is
                # narrower and can miss an oblique/fast approach before contact.
                # Share its once-only ledger: never pay twice or reward a
                # later front contact after first pushing from behind.
                progressed = (eligible & self._recovery_started_behind[ids]
                              & ~self._recovery_ahead_paid[ids])
                self.reward_events[side, ids] += self.recovery_get_ahead_bonus * progressed
                self._recovery_ahead_paid[ids] |= progressed
            slowed = np.clip(1 - speed / np.maximum(incoming_speed, 1e-6), 0, 1)
            if self.recovery_cushion_signed:
                # The positive-only reward is flat for every overpowered
                # contact. Give bounded, continuous feedback on that side too:
                # zero for unchanged speed, positive for cushioning, negative
                # for accelerating the puck. Still first leading contact only.
                ratio = speed / np.maximum(incoming_speed, 1e-6)
                slowed = np.exp(-np.minimum(ratio**2, 80)) - np.exp(-1)
            self.reward_events[side, ids] += self.recovery_cushion_bonus * eligible * slowed
        slow = (incoming_speed > 0.8) & fresh
        self.reward_events[side, ids] += (
            (4 if self.capture_first else 1)
            * slow
            * np.maximum(0, 1 - speed / np.maximum(incoming_speed, 1e-6))
        )
        # Reward one distinct return, never persistent overlap/contact chatter.
        # A controlled puck can be struck immediately after cushioning. A
        # blanket contact debounce would erase that very sequence's credit.
        if self.slow_cushion_weight:
            # Once on the first touch of this possession: favor absorbing a
            # moving slow puck, with negative credit for accelerating it away.
            # Accurate fast fallback shots retain their normal shot rewards.
            slow_incoming = (incoming_speed >= .15) & (incoming_speed < 2)
            quality = np.clip(1 - speed / np.maximum(incoming_speed, .15), -1, 1)
            self.reward_events[side, ids] += (
                self.slow_cushion_weight * slow_incoming * first_possession_touch * quality
            )
        launch = (
            fresh
            | self.captured[side, ids]
            | ((incoming[:, 1] < 1.0) & (outgoing[:, 1] - incoming[:, 1] > 0.5))
        )
        shot = (outgoing[:, 1] > 1.0) & launch
        y = self.engine.puck_y[ids]
        if side:
            y = self.cfg.height - y
        crossing, aimed, banks, rail = first_goal_crossing(
            np.column_stack((self.engine.puck_x[ids], y, outgoing)),
            {k: getattr(self.engine, k)[ids] for k in PARAMETERS},
            self.cfg,
            return_route=True,
        )
        requested = (self.base._shot_type_opp if side else self.base._shot_type)[ids]
        route = np.where(np.isfinite(crossing), np.where(banks == 0, 3, np.where(rail < 0, 1, 2)), 0)
        matched = shot_matches_type(requested, banks, rail)
        route_ok = (requested == 0) | matched
        self.last_shot_route[side, ids] = route
        self.last_shot_request[side, ids] = requested
        np.add.at(self.shot_route_counts[side], (ids[shot], requested[shot], route[shot]), 1)
        np.add.at(self.aimed_route_counts[side], (ids[shot & aimed], requested[shot & aimed], route[shot & aimed]), 1)
        if side == 0:
            explicit = (requested != 0).astype(int)
            np.add.at(self.route_events, (ids[shot], explicit[shot], route[shot], 0), 1)
            np.add.at(self.route_events, (ids[shot & aimed], explicit[shot & aimed], route[shot & aimed], 1), 1)
            self._scoring_shot[ids[shot]] = np.column_stack((explicit, route))[shot]
        else:
            self._scoring_shot[ids] = -1
        # After initial contact training, every point within the goal mouth
        # receives equal accuracy shaping. No permanent center-shot preference.
        error = abs(crossing - 0.5)
        if self.stage:
            error = np.maximum(
                error - (self.cfg.goal_width / 2 - self.cfg.puck_radius), 0
            )
        precision = np.exp(-np.minimum((error / 0.15) ** 2, 80))
        self.shot_count[side, ids] += shot
        self.aimed_count[side, ids] += shot & aimed
        self.fast_aimed_count[side, ids] += shot & aimed & (speed >= 4)
        self.entry_flags[side, ids, 2] |= shot & aimed
        self.entry_flags[side, ids, 3] |= shot & aimed & (speed >= 4)
        self.shot_speed_sum[side, ids] += shot * speed
        speed_bin = np.digitize(speed, [2, 4, 6, 8])
        self.shot_speed_histogram[side, ids[shot], speed_bin[shot]] += 1
        goal_half = self.cfg.goal_width / 2 - self.cfg.puck_radius
        target_bin = np.digitize(crossing, [0.5 - goal_half / 3, 0.5 + goal_half / 3])
        self.target_histogram[side, ids[shot & aimed], target_bin[shot & aimed]] += 1
        reward = (
            1.0
            + 2.0 * precision
            + self.shot_power_weight
            * aimed
            * np.minimum(speed / self.shot_speed_scale, 1) ** self.shot_power_exponent
            - (self.off_target_penalty if self.stage else 0.0) * ~aimed
        )
        if self.capture_first:
            rushed = (incoming_speed > 0.8) & ~self.captured[side, ids]
            # Configurable fallback credit for accurate immediate returns.
            # Capturing then shooting earns the additional conversion reward.
            reward = np.where(
                rushed, np.minimum(reward, 0) + self.fallback_shot_scale * np.maximum(reward, 0), reward
            )
            reward -= self.rushed_shot_penalty * rushed
        route_scale = np.where(route_ok, 1.0, 0.25) if self.shot_conditioned else 1.0
        if self.shot_conditioned:
            reward = np.minimum(reward, 0) + route_scale * np.maximum(reward, 0)
            # A free possession (no request): any aimed route earns what a
            # matched one does, so the choice is left to what scores.
            honoured = matched | ((requested == 0) & bool(self.free_request_share))
            reward += self.shot_request_weight * aimed * honoured * np.minimum(speed / self.shot_speed_scale, 1) ** self.shot_power_exponent
            # A defensive return can remain useful even if the requested route
            # is unavailable. Penalize mismatches only after control/slow setup.
            prepared = self.captured[side, ids] | (incoming_speed <= 0.8)
            reward -= self.wrong_shot_penalty * ~route_ok * prepared
        if side == 0:
            # Early recovery curricula can require control. Later curricula
            # may also credit a fast requested shot when a catch is unlikely;
            # separate capture/approach/conversion rewards still favor control.
            # This labels outcomes only and never chooses an actor action.
            recovery_without_control = self.recovery_drill[ids] & ~self.captured[side, ids]
            qualified_fallback = shot & aimed & route_ok & (speed >= 6)
            self._recovery_fast_fallback[ids] |= (
                recovery_without_control & qualified_fallback & (self.recovery_fallback_scale > 0)
            )
            reward = np.where(
                recovery_without_control,
                np.minimum(reward, 0) + self.recovery_fallback_scale * qualified_fallback * np.maximum(reward, 0),
                reward,
            )
        self.reward_events[side, ids] += shot * reward
        converted = shot & aimed & self.captured[side, ids]
        self.convert_count[side, ids] += converted
        if side == 0:
            self._step_free_fast_aimed[ids] |= shot & aimed & (requested == 0) & (speed >= 5.5)
        if (self.game_prepared_shot_weight or self.prepared_shot_open_weight) and side == 0:
            speed_ramp = np.clip((speed - 2.0) / (self.prepared_shot_speed_max - 2.0), 0.0, 1.0) ** self.prepared_shot_speed_exponent
            clean_scale = 1.0
            if self.prepared_shot_clean_margin > 0:
                margin = min(self.prepared_shot_clean_margin, goal_half - 1e-4)
                post_excess = np.clip((np.abs(crossing - 0.5) - margin) / max(goal_half - margin, 1e-4), 0.0, 1.0)
                clean_scale = 1.0 - 0.4 * post_excess
            if self.game_prepared_shot_weight:
                self.prepared_events[ids] += self.game_prepared_shot_weight * converted * speed_ramp * clean_scale
            if self.prepared_shot_open_weight:
                opp_clearance = np.clip((np.abs(crossing - self.engine.paddle_opp_x[ids]) - 0.08) / 0.22, 0.0, 1.0)
                self.prepared_events[ids] += self.prepared_shot_open_weight * converted * speed_ramp * opp_clearance * clean_scale
        quality = (
            1 - self.conversion_speed_weight
        ) + self.conversion_speed_weight * np.clip(
            (speed - 1) / (self.conversion_speed_scale - 1), 0, 1
        )
        self.reward_events[side, ids] += self.conversion_weight * converted * quality * route_scale
        self.captured[side, ids[shot]] = False
        self.control_time[side, ids[shot]] = 0
        self.captured[1 - side, ids] = False
        self.capture_paid[1 - side, ids] = False
        self.control_time[1 - side, ids] = 0
        self.reward_events[side, ids] += 0.25 * fresh

    def _goal(self, event):
        # Goals are accounted from score deltas, including both sides.
        pass

    def _recovery_approach_event(self):
        """Once-only progress reward for going around an outgoing puck.

        A trailing start must reach the leading side without first touching the
        puck. This intermediate training event does not terminate the exercise
        or choose an action; cushioning, control and shooting are still needed.
        """
        e = self.engine
        velocity = np.column_stack((e.puck_vx, e.puck_vy))
        speed = np.linalg.norm(velocity, axis=1)
        direction = velocity / np.maximum(speed[:, None], 1e-6)
        delta = np.column_stack((e.paddle_agent_x-e.puck_x, e.paddle_agent_y-e.puck_y))
        ahead = (delta * direction).sum(axis=1)
        lateral = np.abs(delta[:, 0]*direction[:, 1]-delta[:, 1]*direction[:, 0])
        radius = self.cfg.puck_radius + self.cfg.paddle_radius
        event = (self.recovery_drill & self._recovery_started_behind & ~self._recovery_ahead_paid
                 & (self.touch_count[0] == 0) & (e.puck_vy > .05) & (speed < 2)
                 & (ahead > radius+.01) & (lateral < .12)
                 & (np.linalg.norm(delta, axis=1) < .25) & (e.puck_y < self.cfg.height/2))
        self._recovery_ahead_paid |= event
        return event

    def _unreachable_dead_puck(self):
        """Only replace dead pucks outside both robot paddles' contact reach."""
        puck = np.column_stack((self.engine.puck_x, self.engine.puck_y))
        radius = self.cfg.puck_radius + self.cfg.paddle_radius
        # The motion guard retains about1mm inside the center workspace. A
        # generous outside tolerance would strand genuinely untouchable pucks
        # indefinitely, so require actual contact from a guarded paddle pose.
        low, high = self.decoder.low + .001, self.decoder.high - .001
        own = np.linalg.norm(puck - np.clip(puck, low, high), axis=1) < radius - 1e-5
        far = puck.copy()
        far[:, 1] = self.cfg.height - far[:, 1]
        opponent = np.linalg.norm(far - np.clip(far, low, high), axis=1) < radius - 1e-5
        return ~(own | opponent)

    def _in_corner_pocket(self):
        """Puck centre behind the mallet-centre box's back edge and outside a side edge."""
        e = self.engine
        return (e.puck_y < self.decoder.low[1]) & ((e.puck_x < self.decoder.low[0]) | (e.puck_x > self.decoder.high[0]))

    def _edge_recovery_event(self, side, excluded=None):
        """Once per possession: a touched fringe puck returns at controllable speed."""
        e = self.engine
        y = self.cfg.height - e.puck_y if side else e.puck_y
        interior = ((e.puck_x >= self.decoder.low[0] + .04)
                    & (e.puck_x <= self.decoder.high[0] - .04)
                    & (y >= self.decoder.low[1] + .04)
                    & (y <= self.decoder.high[1])
                    & (np.hypot(e.puck_vx, e.puck_vy) < 2))
        event = self._edge_contact[side] & ~self._edge_paid[side] & interior
        if excluded is not None:
            event &= ~excluded
        self._edge_paid[side] |= event
        self.edge_recovery_count[side] += event
        return event

    def _slow_possession_loss(self, side, excluded):
        """Lost reachable slow possession, even after a brief earlier capture."""
        e = self.engine
        y = self.cfg.height-e.puck_y if side else e.puck_y
        vy = -e.puck_vy if side else e.puck_vy
        radius = self.cfg.puck_radius+self.cfg.paddle_radius
        lost = (self.entry_active[side] & ~self._slow_loss_paid[side]
                & (self.entry_reachable_time[side] >= .1)
                & (y > self.decoder.high[1]+radius) & (y < self.cfg.height/2)
                & (vy > .05) & (np.hypot(e.puck_vx, e.puck_vy) < 2)
                & ~self.entry_flags[side, :, 3] & ~excluded)
        self._slow_loss_paid[side] |= lost
        self.slow_possession_losses[side] += lost
        return lost

    def _setup_people(self):
        """Lay out the human-proxy slots once the game slots are known."""
        from airhockey.training_proxies import ProxyPanel, human_proxy_slots, spread_slots
        ids = np.arange(self.n_envs)
        game_count = round(self.n_envs * self.game_fraction)
        self._people_game = human_proxy_slots(self.n_envs, game_count, self.human_proxy_share)
        defense = ids >= game_count
        if self.receive_drill:
            defense &= ids % 10 >= 9
        elif self.fixed_practice_roles or self.productive_receive_drill:
            defense &= ids % 20 >= round(20 * (1 - self.practice_defense_fraction))
        self._strike_slot[spread_slots(np.flatnonzero(defense), self.defense_strike_fraction)] = True
        rows = np.flatnonzero(self._people_game | self._strike_slot)
        if not len(rows):
            raise ValueError("no slot for a human proxy; check the game fraction and the shares")
        self._people_rows = rows
        self._people_row[rows] = np.arange(len(rows))
        self.people = ProxyPanel(len(rows), self.human_proxy_tiers, seed=self._people_seed,
                                 config=self.cfg, strike_speed=self.defense_strike_speed)

    def _far_view(self):
        # base.opponent_obs() differences the far mallet between calls: one
        # call per tick, shared by the people and by opponent_obs().
        if self._far_view_cache is None:
            self._far_view_cache = self.base.opponent_obs()
        return self._far_view_cache

    def opponent_obs(self):
        if self.people is None:
            return super().opponent_obs()
        return self._features(self._far_view(), True)

    def _begin_strike_drills(self, ids, rng):
        """Defense drill released by a person: the puck where they play it
        from, their mallet on its station. Reset states only; the strike is
        HumanProxy's, seen by the robot through the camera like any other."""
        b, e, cfg = self.base, self.engine, self.cfg
        k = len(ids)
        self.strike_drill[ids] = True
        self.defense_windup[ids] = False
        self._windup_release[ids] = np.inf
        b._opp_policy_id[ids] = _OPP_POLICY_MAP["human_proxy"]
        b._opp_free[ids] = True
        e.puck_x[ids] = rng.uniform(.25, .75, k)
        e.puck_y[ids] = rng.uniform(1.20, 1.65, k)
        e.puck_vx[ids] = e.puck_vy[ids] = 0
        if self.defense_strike_moving_fraction:
            # Still rolling in from the centre line: people strike these too.
            moving = ids[rng.random(k) < self.defense_strike_moving_fraction]
            e.puck_y[moving] = rng.uniform(1.05, 1.25, len(moving))
            e.puck_vx[moving] = rng.uniform(-.5, .5, len(moving))
            e.puck_vy[moving] = rng.uniform(1.0, 3.0, len(moving))
        e.paddle_opp_x[ids] = b._proxy_target_x[ids] = cfg.width / 2
        e.paddle_opp_y[ids] = b._proxy_target_y[ids] = cfg.height - b.PROXY_STATION_Y
        b._proxy_speed[ids], b._proxy_accel[ids] = b.PROXY_IDLE_SPEED, b.PROXY_IDLE_ACCEL
        for axis in ("x", "y"):
            value = getattr(e, "paddle_opp_" + axis)[ids]
            for dyn in (b._opp_dyn, b._opp_dyn_free):
                dyn[axis][ids] = value
                dyn["command_" + axis][ids] = value
                dyn["v" + axis][ids] = 0
            for prefix in ("opp", "own_opp"):
                getattr(b, "_prev_" + prefix + "_" + axis)[ids] = value
        if b._perception is not None:
            b._perception.reset(e.puck_x, e.puck_y, ids)
        if b._cam_active:
            for col, name in enumerate(("puck_x", "puck_y", "puck_vx", "puck_vy", "paddle_opp_x", "paddle_opp_y")):
                b._cam_ring[:, ids, col] = getattr(e, name)[ids]
            b._cam_ring[:, ids, 8] = 0
            b._sync_far_view(ids)

    def _command_people(self):
        """This tick's command of every person, from the far side's view."""
        b, rows = self.base, self._people_rows
        command, began, lag = self.people.command(self._far_view()[rows, :12])
        playing = b._opp_policy_id[rows] == _OPP_POLICY_MAP["human_proxy"]
        values = [v.copy() for v in (b._proxy_target_x, b._proxy_target_y, b._proxy_speed, b._proxy_accel)]
        for value, new in zip(values, command):
            value[rows[playing]] = new[playing]
        constant = None
        if len(began):
            constant = b._opp_dyn_free["time_constant"].copy()
            constant[rows[began]] = lag
        b.set_human_proxy_command(*values, time_constant=constant)

    def _reversal_events(self, velocity):
        """Velocity reversed within 100 ms with reversal_speed on both sides;
        events at least 150 ms apart (airhockey.playability's count)."""
        past = self._velocity_ring[self._velocity_head]
        self._reversal_clock += self.base.action_dt
        event = (((velocity * past).sum(axis=1) < 0)
                 & (np.linalg.norm(velocity, axis=1) >= self.reversal_speed)
                 & (np.linalg.norm(past, axis=1) >= self.reversal_speed)
                 & (self._reversal_clock > REVERSAL_GAP_S))
        self._reversal_clock[event] = 0
        self._velocity_ring[self._velocity_head] = velocity
        self._velocity_head = (self._velocity_head + 1) % REVERSAL_WINDOW_TICKS
        return event

    def potential(self):
        e = self.engine
        puck = np.column_stack((e.puck_x, e.puck_y))
        pad = np.column_stack((e.paddle_agent_x, e.paddle_agent_y))
        speed = np.hypot(e.puck_vx, e.puck_vy)
        direction = np.column_stack((0.5 - puck[:, 0], self.cfg.height - puck[:, 1]))
        if self.shot_conditioned:
            request = self.base._shot_type
            bank = (request == 1) | (request == 2)
            rail_x = np.where(request == 1, self.cfg.puck_radius, self.cfg.width - self.cfg.puck_radius)
            # Unfold a single bank using the calibrated normal/tangent ratio.
            # This only shapes slow-puck setup reward, never an action or input.
            bank_dx = rail_x - puck[:, 0] + (
                e.wall_tangential / np.maximum(e.wall_restitution, 1e-6)
            ) * (rail_x - self.cfg.width / 2)
            direction[bank, 0] = bank_dx[bank]
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-8)
        behind = np.clip(puck - 0.13 * direction, self.decoder.low, self.decoder.high)
        # Potential shapes approach/setup only; it never changes an action.
        setup_distance = np.linalg.norm(pad - behind, axis=1)
        if self.setup_avoid_puck:
            from airhockey.neural_possession import disc_avoiding_distance
            radius = self.cfg.puck_radius+self.cfg.paddle_radius+.005
            clear_target = np.linalg.norm(behind-puck,axis=1) > radius
            detour = disc_avoiding_distance(pad, behind, puck, radius)
            setup_distance = np.where(clear_target, detour, setup_distance)
        contact_distance = np.maximum(np.linalg.norm(pad - puck, axis=1) - 0.09, 0)
        slow = np.exp(-np.minimum((speed / 1.0) ** 4, 80))
        distance = slow * setup_distance + (1 - slow) * contact_distance
        own = np.clip((1.1 - puck[:, 1]) / 0.2, 0, 1)
        potential = -self.setup_weight * np.minimum(distance, 1) * own
        if self.recovery_approach_weight:
            # A departing puck must first be met on its leading side, whereas
            # shooting setup rewards approach from behind. Blend out that
            # conflicting setup potential until the puck has been controlled.
            # This is reward shaping only: no target reaches the actor/decoder.
            velocity = np.column_stack((e.puck_vx, e.puck_vy))
            leading = puck + velocity * (.08 + .13 / np.maximum(speed, .05))[:, None]
            leading = np.clip(leading, self.decoder.low, self.decoder.high)
            outgoing = np.clip(e.puck_vy / .2, 0, 1)
            recover = outgoing * np.clip((2 - speed) / .8, 0, 1) * ~self.captured[0]
            from airhockey.neural_possession import disc_avoiding_distance
            approach = np.minimum(disc_avoiding_distance(pad, leading, puck,
                self.cfg.puck_radius+self.cfg.paddle_radius+.005), 1)
            potential = (1 - recover) * potential - self.recovery_approach_weight * recover * approach * own
        if self.control_potential_weight:
            # Smooth training feedback for slowing a recently touched puck
            # nearby. This is a bounded potential, used through gamma*Phi'-Phi;
            # it pays no repeatable holding bonus and never chooses an action.
            gap = np.linalg.norm(pad - puck, axis=1) - (
                self.cfg.puck_radius + self.cfg.paddle_radius
            )
            reachable = np.linalg.norm(
                puck - np.clip(puck, self.decoder.low, self.decoder.high), axis=1
            ) <= self.cfg.puck_radius + self.cfg.paddle_radius
            recent = self.elapsed - self.contact_clock[0] < .6
            close = np.exp(-np.minimum((np.maximum(gap, 0) / .12) ** 2, 80))
            slow_quality = np.exp(-np.minimum((speed / self.control_speed_scale) ** 2, 80))
            potential += self.control_potential_weight * close * slow_quality * (
                recent & reachable & (gap > -.02) & (puck[:, 1] < 1)
            )
        if self.readiness_weight or self.readiness_cost_weight:
            from airhockey.neural_possession import direct_goal_coverage_cost
            velocity = np.column_stack((e.paddle_agent_vx, e.paddle_agent_vy))
            preparing = (e.puck_vy >= 0) | (speed < 2)
            risk = direct_goal_coverage_cost(puck, pad, velocity, self.decoder.bounds, self.cfg,
                acceleration=self.base._agent_dyn['nominal_accel'],shot_speed=self.defense_max_speed,
                lateral_uncertainty=self.readiness_lateral_uncertainty * preparing)
            # While the opponent has the puck, learn positions from which
            # several direct attacks can be covered. No fixed home target,
            # forecast, task label, or risk score enters the actor's input.
            potential -= self.readiness_weight * risk * np.clip((puck[:, 1] - 1) / .15, 0, 1)
            # Charge time spent exposed while an opponent can prepare a shot,
            # including the flight of our outgoing shot. Once a fast return
            # is incoming, actual saving outcomes govern the interception.
            self._readiness_running_cost = risk * preparing * np.clip((puck[:, 1] - 1) / .15, 0, 1)
        if self.edge_approach_weight:
            # A clipped behind-the-puck shot setup can be unable to touch a
            # fringe puck. Shape progress toward a feasible contact instead;
            # the actor still chooses all actions and any recovery route.
            depth = np.maximum(self.decoder.low[0] + .04 - puck[:, 0],
                               puck[:, 0] - (self.decoder.high[0] - .04))
            blend = np.clip(depth / .04, 0, 1) * np.clip((2 - speed) / 1.5, 0, 1)
            blend *= (puck[:, 1] < self.decoder.high[1]) & (puck[:, 1] > self.cfg.puck_radius)
            contact = np.clip(puck, self.decoder.low + .002, self.decoder.high - .002)
            distance = np.linalg.norm(pad - contact, axis=1)
            potential = (1 - blend) * potential - blend * self.edge_approach_weight * distance
        if self.edge_clearance_weight:
            # A bounded state potential supplies incremental credit for
            # getting a fringe puck into playable space. Gamma*Phi'-Phi is
            # applied below, so repeated visits cannot farm a recovery bonus.
            # No preferred paddle position, route, or motion is prescribed.
            margins=np.column_stack((puck[:,0]-self.cfg.puck_radius,
                self.cfg.width-self.cfg.puck_radius-puck[:,0],
                puck[:,1]-self.cfg.puck_radius))
            clearance=np.array([self.decoder.low[0]+.04-self.cfg.puck_radius,
                self.cfg.width-self.decoder.high[0]+.04-self.cfg.puck_radius,
                self.decoder.low[1]+.04-self.cfg.puck_radius])
            debt=np.square(np.clip(1-margins/clearance,0,1)).sum(axis=1)
            potential-=self.edge_clearance_weight*debt*np.clip((1-puck[:,1])/.15,0,1)
        return potential

    def reset(self, *, seed=None, mask=None, fixtures=None, opponent=None):
        mask = np.ones(self.n_envs, bool) if mask is None else np.asarray(mask, bool)
        ids = np.flatnonzero(mask)
        n = len(ids)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        rng = self.rng
        starting_requests = np.zeros(n, dtype=int)
        recovery = np.zeros(n, bool)
        windup = np.zeros(n, bool)
        release_velocity = np.zeros((n, 2))
        replay_actions = np.full((n, 6), np.nan)
        replay_loads = np.full((n, 8), np.nan)
        replay_fringe = np.zeros(n, bool)
        edge = np.zeros(n, bool)
        self.game_fraction = 1.0 if self.games else (self.game_fraction_override if self.game_fraction_override is not None else (0 if self.stage < 3 else 0.5))
        if self._people_wanted and self.people is None:
            self._setup_people()
        drills = fixtures is None
        if fixtures is None:
            kind = rng.choice(
                3,
                n,
                p=(
                    [0.2, 0.7, 0.1]
                    if self.capture_first and self.stage < 2
                    else [0.3, 0.45, 0.25]
                    if self.capture_first
                    else [0.8, 0.2, 0]
                    if self.stage == 0
                    else [0.45, 0.4, 0.15]
                    if self.stage == 1
                    else [0.3, 0.4, 0.3]
                ),
            )
            self.kind[ids] = kind
            if self.fixed_practice_roles:
                stationary_end = round(20 * 0.4 * (1 - self.practice_defense_fraction))
                receiving_end = round(20 * (1 - self.practice_defense_fraction))
                kind = np.where(
                    ids % 20 < stationary_end,
                    0,
                    np.where(ids % 20 < receiving_end, 1, 2),
                )
                self.kind[ids] = kind
            if self.receive_drill:
                kind = np.where(ids % 10 < 2, 0, np.where(ids % 10 < 9, 1, 2))
                self.kind[ids] = kind
            elif self.productive_receive_drill:
                # Honor the configured defense allocation. The former 10-slot
                # override silently reduced it to 10% of practice slots.
                defense_start = round(20 * (1 - self.practice_defense_fraction))
                stationary_end = min(4, defense_start)
                kind = np.where(ids % 20 < stationary_end, 0,
                                np.where(ids % 20 < defense_start, 1, 2))
                self.kind[ids] = kind
            puck = np.zeros((n, 4))
            spread = min(self.stage, 2)
            puck[:, 0] = rng.uniform(0.35 - 0.09 * spread, 0.65 + 0.09 * spread, n)
            puck[:, 1] = rng.uniform(0.40, 0.60 + 0.025 * spread, n)
            if self.stage >= 2:
                stationary = kind == 0
                puck[stationary, 1] = rng.uniform(
                    self.decoder.low[1]
                    + self.cfg.puck_radius
                    + self.cfg.paddle_radius
                    + 0.03,
                    self.decoder.high[1]
                    + self.cfg.puck_radius
                    + self.cfg.paddle_radius
                    - 0.02,
                    stationary.sum(),
                )
            paddle = puck[:, :2] + rng.uniform(
                [-0.025 - 0.04 * spread, -0.20], [0.025 + 0.04 * spread, -0.12], (n, 2)
            )
            receiving = kind == 1
            k = receiving.sum()
            puck[receiving, 1] += 0.14
            puck[receiving, 2] = rng.uniform(-0.2, 0.2, k) * (1 + spread)
            incoming_speed = rng.uniform(
                self.receiving_min_speed, self.receiving_max_speed or 1.2 + 0.8 * spread, k
            )
            puck[receiving, 3] = -incoming_speed
            # Fast receiving exercises need room to observe and accelerate
            # before contact. This changes initial states only; no target or
            # intercept suggestion is exposed to the policy.
            puck[receiving, 1] += 0.08 * np.maximum(incoming_speed - 3, 0)
            recovery = receiving & (rng.random(n) < self.recovery_fraction) if self.recovery_fraction else np.zeros(n, bool)
            if recovery.any():
                k = recovery.sum()
                # Drifting away from the robot: it must get around the puck,
                # cushion it, and complete a shot rather than chase from behind.
                puck[recovery, 0] = rng.uniform(self.decoder.low[0] + .10, self.decoder.high[0] - .10, k)
                puck[recovery, 1] = rng.uniform(self.decoder.low[1] + .18, self.decoder.high[1] - .12, k)
                angle = rng.uniform(-.65, .65, k)
                speed = rng.uniform(self.recovery_min_speed, self.recovery_max_speed, k)
                puck[recovery, 2:] = speed[:, None] * np.column_stack((np.sin(angle), np.cos(angle)))
                paddle[recovery] = puck[recovery, :2] + rng.uniform([-.12, -.22], [.12, -.12], (k, 2))
                if self.recovery_easy_fraction:
                    easier = np.flatnonzero(recovery)[rng.random(k) < self.recovery_easy_fraction]
                    direction = puck[easier, 2:] / np.linalg.norm(puck[easier, 2:], axis=1, keepdims=True)
                    if self.recovery_easy_arc:
                        angle = rng.uniform(-self.recovery_easy_arc, self.recovery_easy_arc, len(easier))
                        dx, dy = direction.T.copy()
                        direction = np.column_stack((dx*np.cos(angle)-dy*np.sin(angle), dx*np.sin(angle)+dy*np.cos(angle)))
                    paddle[easier] = puck[easier, :2] + direction*rng.uniform(.13, .19, (len(easier), 1))
            if self.slow_receiving_fraction:
                shallow = receiving & ~recovery & (rng.random(n) < self.slow_receiving_fraction)
                k = shallow.sum()
                puck[shallow, 0] = rng.uniform(.18, .82, k)
                puck[shallow, 1] = rng.uniform(.78, .98, k)
                puck[shallow, 2] = rng.uniform(-.18, .18, k)
                puck[shallow, 3] = -rng.uniform(.15, 1.2, k)
                paddle[shallow] = rng.uniform(self.decoder.low + .015, self.decoder.high - .015, (k, 2))
                overlap = shallow & (np.linalg.norm(paddle - puck[:, :2], axis=1) < .13)
                paddle[overlap, 1] = puck[overlap, 1] - .16
            defense = kind == 2
            k = defense.sum()
            puck[defense, 0] = rng.uniform(0.15, 0.85, k)
            puck[defense, 1] = rng.uniform(0.9, 1.6, k)
            mouth = self.cfg.goal_width / 2 - self.cfg.puck_radius - .005
            aim_half = mouth if self.wide_defense else .07
            velocity = np.column_stack(
                (rng.uniform(.5-aim_half, .5+aim_half, k) - puck[defense, 0], -puck[defense, 1])
            )
            max_incoming = self.defense_max_speed if self.stage >= 4 else 4 + 2 * spread
            velocity *= rng.uniform(self.defense_min_speed, max_incoming, k)[:, None] / np.maximum(
                np.linalg.norm(velocity, axis=1, keepdims=True), 1e-8
            )
            puck[defense, 2:] = velocity
            if self.stage >= 4:
                from airhockey.policy_benchmark import bank_defense_launches

                # Independent of slot index: otherwise an odd-only defense
                # role receives banks exclusively and never direct attacks.
                banks = defense & (rng.random(n) < .5)
                puck[banks] = bank_defense_launches(
                    int(rng.integers(2**31)), banks.sum(),
                    config=self.cfg,
                    **(dict(speed_range=(self.defense_min_speed, max_incoming),
                            goal_half_width=mouth) if self.wide_defense else {})
                )
                # The benchmark alternates wall sides within a batch. Training
                # often resets only one finished drill, which would otherwise
                # always select its first (right-wall) launch. Random reflection
                # keeps both directions represented even for singleton resets.
                reflect = banks & (rng.random(n) < 0.5)
                puck[reflect, 0] = self.cfg.width - puck[reflect, 0]
                puck[reflect, 2] *= -1
            if self.defense_windup_fraction:
                windup = defense & (rng.random(n) < self.defense_windup_fraction)
                k = windup.sum()
                # An isolated shooting-machine exercise: give the learner time
                # to prepare before a sudden fast direct launch. Existing
                # immediate-launch drills primarily teach reacting afterward.
                # Launch time/direction are hidden from the actor.
                puck[windup, 0] = rng.uniform(.15, .85, k)
                puck[windup, 1] = rng.uniform(1.08, 1.25, k)
                velocity = np.column_stack((rng.uniform(.5-mouth, .5+mouth, k) - puck[windup, 0], -puck[windup, 1]))
                velocity *= rng.uniform(8, self.defense_max_speed, k)[:, None] / np.linalg.norm(velocity, axis=1, keepdims=True)
                release_velocity[windup] = velocity
                puck[windup, 2:] = 0
                if self.defense_windup_lateral_speed:
                    # Actual free puck motion before an externally timed shot;
                    # use the normal physics (including friction/wall bounces).
                    puck[windup, 2] = rng.uniform(-self.defense_windup_lateral_speed,
                                                self.defense_windup_lateral_speed, k)
            paddle[defense] = [0.5, 0.25]
            if self.random_defense_start_fraction:
                from airhockey.policy_benchmark import random_paddle_starts

                varied = defense & (rng.random(n) < self.random_defense_start_fraction)
                paddle[varied] = random_paddle_starts(
                    rng, puck[varied], self.base._ws,
                    self.cfg.puck_radius + self.cfg.paddle_radius + .01,
                )
            if self.stage >= 2:
                random_start = (kind == 0) & (rng.random(n) < 0.5)
                paddle[random_start] = rng.uniform(
                    self.decoder.low + 0.02,
                    self.decoder.high - 0.02,
                    (random_start.sum(), 2),
                )
                bad = np.linalg.norm(paddle - puck[:, :2], axis=1) < 0.11
                paddle[bad] = puck[bad, :2] - [0, 0.16]
            paddle = np.clip(
                paddle, self.decoder.low + 0.005, self.decoder.high - 0.005
            )
            if self.shot_setup_fraction:
                # Easy striking starts expose successful examples of all routes.
                # This changes reset states only; the actor still chooses every
                # action, and explicit evaluation fixtures are never modified.
                requests = rng.choice(4, n, p=self.base._shot_type_p)
                setup_requests = requests
                if self.free_request_share:
                    # A free start is laid out for some route and stays free
                    # (4: no request, where 0 leaves the env's own draw).
                    setup_requests = np.where(requests == 0, 4, requests)
                    requests = np.where(requests == 0, rng.choice(4, n, p=self._explicit_request_p), requests)
                rail_x = np.where(requests == 1, self.cfg.puck_radius, self.cfg.width - self.cfg.puck_radius)
                dx = np.where(requests == 3, self.cfg.width / 2 - puck[:, 0],
                              rail_x - puck[:, 0] + self.cfg.wall_tangential / self.cfg.wall_restitution * (rail_x - self.cfg.width / 2))
                direction = np.column_stack((dx, self.cfg.height - puck[:, 1]))
                direction /= np.linalg.norm(direction, axis=1, keepdims=True)
                gap = self.cfg.puck_radius + self.cfg.paddle_radius + rng.uniform(.004, .025, n)
                ready = puck[:, :2] - gap[:, None] * direction
                eligible = (kind == 0) & (rng.random(n) < self.shot_setup_fraction)
                eligible &= ((ready > self.decoder.low + .002) & (ready < self.decoder.high - .002)).all(1)
                paddle[eligible] = ready[eligible]
                starting_requests[eligible] = setup_requests[eligible]
            if self.stationary_replay is not None:
                selected = np.flatnonzero((kind == 0) & (rng.random(n) < self.stationary_replay_fraction))
                examples = rng.integers(len(self.stationary_replay['puck']), size=len(selected))
                puck[selected] = self.stationary_replay['puck'][examples]
                puck[selected, 2:] = 0
                puck[selected, :2] += rng.uniform(-.005, .005, (len(selected), 2))
                paddle[selected] = np.clip(self.stationary_replay['paddle'][examples], self.decoder.low+.002, self.decoder.high-.002)
                replay_actions[selected] = self.stationary_replay['previous_action'][examples]
                if 'initial_load' in self.stationary_replay:
                    replay_loads[selected]=self.stationary_replay['initial_load'][examples]
                    exact=np.isfinite(replay_loads[selected]).all(axis=1)
                    # Measured failure starts include tight rail clearances;
                    # preserve them rather than jittering through a wall.
                    puck[selected[exact]]=self.stationary_replay['puck'][examples[exact]]
                    fringe=((puck[selected,:2]<self.decoder.low+.04)
                            |(puck[selected,:2]>self.decoder.high-.04)).any(axis=1)
                    replay_fringe[selected]=exact&fringe
                starting_requests[selected] = 1 + self.stationary_replay['request'][examples].argmax(1)
            if self.cross_bank_drill_fraction:
                # The open-table stall of v4 and v5a (2026-11-10): a puck at
                # rest in the forward strip, the bank off the OPPOSITE rail
                # requested, the mallet settled 0.2 m behind it re-issuing one
                # full-length arrival through the puck at the cap floor.
                # Reset states only: what ends the hover is the learner's.
                cross = np.flatnonzero((kind == 0) & (rng.random(n) < self.cross_bank_drill_fraction))
                k = len(cross)
                radius = self.cfg.puck_radius + self.cfg.paddle_radius
                right = rng.random(k) < .5
                offset = rng.uniform(.05, .35, k)
                puck[cross, 0] = self.cfg.width / 2 + np.where(right, offset, -offset)
                puck[cross, 1] = rng.uniform(.60, self.decoder.high[1] + radius - .02, k)
                puck[cross, 2:] = 0
                # Along the unfolded bank off the far rail, as potential() aims it.
                rail_x = np.where(right, self.cfg.puck_radius, self.cfg.width - self.cfg.puck_radius)
                direction = np.column_stack((
                    rail_x - puck[cross, 0] + self.cfg.wall_tangential / self.cfg.wall_restitution * (rail_x - self.cfg.width / 2),
                    self.cfg.height - puck[cross, 1]))
                direction /= np.linalg.norm(direction, axis=1, keepdims=True)
                hover = rng.random(k) < .6
                pose = puck[cross, :2] - rng.uniform(.15, .26, (k, 1)) * direction + rng.uniform(-.03, .03, (k, 2))
                pose = np.clip(pose, self.decoder.low + .005, self.decoder.high - .005)
                elsewhere = rng.uniform(self.decoder.low + .02, self.decoder.high - .02, (k, 2))
                start = np.where(hover[:, None], pose, elsewhere)
                overlap = np.linalg.norm(start - puck[cross, :2], axis=1) < radius + .02
                start[overlap] = puck[cross[overlap], :2] - [0, .16]
                paddle[cross] = start
                span = self.decoder.high - self.decoder.low
                held = np.zeros((k, 6))
                held[:, :2] = np.clip(2 * (puck[cross, :2] + .05 * direction - self.decoder.low) / span - 1, -1, 1)
                held[:, 2:4] = direction * rng.uniform(.8, 1., (k, 1))
                held[:, 4] = rng.uniform(.88, .97, k)
                held[:, 5] = rng.uniform(-.96, -.75, k)
                replay_actions[cross] = np.where((hover & ~overlap)[:, None], held, np.nan)
                replay_loads[cross] = np.nan
                replay_fringe[cross] = False
                # Mostly the cross-table bank; the rest keep a drawn request.
                asked = rng.random(k) < .7
                starting_requests[cross] = np.where(asked, np.where(right, 1, 2), 0)
            if self.reach_edge_drill_fraction:
                # The resting pucks a3 still left (2026-11-10): the front edge
                # of reach (the stationary and cross-bank drills stop 20 mm
                # short of it; a push from the forward limit sends such a puck
                # over the line) and the side rails forward of the edge
                # drill's y range. Not an edge-drill slot: 6 s, the dead-puck
                # clock, and no reference anchor. Reset states only.
                sel = np.flatnonzero((kind == 0) & (rng.random(n) < self.reach_edge_drill_fraction))
                k = len(sel)
                radius = self.cfg.puck_radius + self.cfg.paddle_radius
                front_y = self.decoder.high[1] + radius
                front = rng.random(k) < .6
                left = rng.random(k) < .5
                clear = self.cfg.puck_radius + .001
                x_side = np.where(left, rng.uniform(clear, self.decoder.low[0] + RAIL_ZONE_MARGIN, k),
                                  rng.uniform(self.decoder.high[0] - RAIL_ZONE_MARGIN, self.cfg.width - clear, k))
                puck[sel, 0] = np.where(front, rng.uniform(clear, self.cfg.width - clear, k), x_side)
                puck[sel, 1] = np.where(front, rng.uniform(front_y - .05, front_y - .004, k),
                                        rng.uniform(.58, front_y - .05, k))
                puck[sel, 2:] = 0
                # Half start anywhere; half within a short move of the puck,
                # behind or beside it, so the push is in reach of the noise.
                start = rng.uniform(self.decoder.low + .005, self.decoder.high - .005, (k, 2))
                near = rng.random(k) < .5
                beside = puck[sel, :2] + np.column_stack((rng.uniform(-.25, .25, k), -rng.uniform(.10, .30, k)))
                start = np.where(near[:, None], np.clip(beside, self.decoder.low + .005, self.decoder.high - .005), start)
                overlap = np.linalg.norm(start - puck[sel, :2], axis=1) < radius + .01
                start[overlap] = np.clip(puck[sel[overlap], :2] - [0, .20], self.decoder.low + .005, self.decoder.high - .005)
                paddle[sel] = start
                replay_actions[sel] = np.nan
                replay_loads[sel] = np.nan
                replay_fringe[sel] = False
                starting_requests[sel] = 0
            if self.rail_rest_drill_fraction:
                # The rest spell v4.4.7 still has in games (2026-11-19, 2 of
                # 64, 43 and 56 s): its own dribble leaves the puck at rest
                # on or just off a side rail at mid depth, and the mallet
                # then creeps BESIDE it, level with it and 10-25 mm short of
                # contact, for the rest of the game. The edge drill has the
                # puck there but starts the mallet anywhere; the stall map's
                # placed rail pucks do not show it. So: a puck at rest from
                # touching a side rail to 45 mm off it, anywhere up the rail
                # below the front edge, and the mallet mostly where it gets
                # stuck -- half level with the puck and just short of it,
                # a quarter below it, a quarter anywhere. Reset states only;
                # a stationary slot like the reach-edge drill's.
                sel = np.flatnonzero((kind == 0) & (rng.random(n) < self.rail_rest_drill_fraction))
                k = len(sel)
                radius = self.cfg.puck_radius + self.cfg.paddle_radius
                low, high = self.decoder.low + .005, self.decoder.high - .005
                left = rng.random(k) < .5
                off = self.cfg.puck_radius + rng.uniform(.001, .045, k)
                puck[sel, 0] = np.where(left, off, self.cfg.width - off)
                puck[sel, 1] = rng.uniform(self.decoder.low[1] + .10, self.decoder.high[1] + radius - .05, k)
                puck[sel, 2:] = 0
                inward = np.where(left, 1.0, -1.0)
                level = np.column_stack((puck[sel, 0] + inward * (radius + rng.uniform(.008, .07, k)),
                                         puck[sel, 1] + rng.uniform(-.06, .06, k)))
                below = np.column_stack((puck[sel, 0] + inward * rng.uniform(0, .15, k),
                                         puck[sel, 1] - rng.uniform(.10, .30, k)))
                where = rng.random(k)
                start = np.where((where < .5)[:, None], level,
                                 np.where((where < .75)[:, None], below, rng.uniform(low, high, (k, 2))))
                start = np.clip(start, low, high)
                overlap = np.linalg.norm(start - puck[sel, :2], axis=1) < radius + .005
                start[overlap, 0] = np.clip(puck[sel[overlap], 0] + inward[overlap] * (radius + .02), low[0], high[0])
                overlap = np.linalg.norm(start - puck[sel, :2], axis=1) < radius + .005
                start[overlap] = np.clip(puck[sel[overlap], :2] - [0, .20], low, high)
                paddle[sel] = start
                replay_actions[sel] = np.nan
                replay_loads[sel] = np.nan
                replay_fringe[sel] = False
                starting_requests[sel] = 0
            if self.back_rail_drill_fraction:
                # Before the wedged corner puck (about one a3 game in 64): a
                # slow puck on the back rail between the corners, at rest or
                # sliding along the rail. The mallet's centre cannot get
                # behind it, so a push sends it along the rail toward a
                # corner pocket unless it is taken out forward. Reset only.
                sel = np.flatnonzero((kind == 0) & (rng.random(n) < self.back_rail_drill_fraction))
                k = len(sel)
                radius = self.cfg.puck_radius + self.cfg.paddle_radius
                puck[sel, 0] = rng.uniform(self.decoder.low[0] + .03, self.decoder.high[0] - .03, k)
                puck[sel, 1] = rng.uniform(self.cfg.puck_radius + .001, self.decoder.low[1] + .02, k)
                sliding = rng.random(k) < .5
                puck[sel, 2] = np.where(sliding, rng.uniform(-.8, .8, k), 0)
                puck[sel, 3] = 0
                start = rng.uniform(self.decoder.low + .005, self.decoder.high - .005, (k, 2))
                overlap = np.linalg.norm(start - puck[sel, :2], axis=1) < radius + .02
                start[overlap, 1] = puck[sel[overlap], 1] + radius + .08
                paddle[sel] = start
                replay_actions[sel] = np.nan
                replay_loads[sel] = np.nan
                replay_fringe[sel] = False
                starting_requests[sel] = 0
            if self.edge_drill_fraction:
                edge = (kind == 0) & (rng.random(n) < self.edge_drill_fraction)
                k = int(edge.sum())
                radius = self.cfg.puck_radius + self.cfg.paddle_radius
                # Both side fringes, including the narrow contact strip outside
                # paddle-center travel. Leave a real guarded contact margin.
                left = rng.random(k) < .5
                margin = rng.uniform(.0005, radius, k)
                # Half the drills cover the thin, still-contactable strip where
                # a small alignment error prevents contact entirely.
                thin = rng.random(k) < .5
                margin[thin] = rng.uniform(.0005, .01, int(thin.sum()))
                puck[edge, 0] = np.where(left, self.decoder.low[0] + .002 - radius + margin,
                                         self.decoder.high[0] - .002 + radius - margin)
                puck[edge,0]=np.clip(puck[edge,0],self.cfg.puck_radius+.001,self.cfg.width-self.cfg.puck_radius-.001)
                puck[edge, 1] = rng.uniform(self.decoder.low[1] + .12, self.decoder.high[1] - .05, k)
                puck[edge, 2:] = 0
                paddle[edge] = rng.uniform(self.decoder.low + .005, self.decoder.high - .005, (k, 2))
                # The expanded workspace permits starts overlapping a rail
                # puck; those would grant a contact without an actual approach.
                overlap=np.linalg.norm(paddle[edge]-puck[edge,:2],axis=1)<radius+.005
                selected=np.flatnonzero(edge)[overlap]
                paddle[selected]=[(self.decoder.low[0]+self.decoder.high[0])/2,
                                  (self.decoder.low[1]+self.decoder.high[1])/2]
                replay_actions[edge] = np.nan
                starting_requests[edge] = 0
            if self.corner_drill_fraction:
                # Reset-only practice for pucks behind/beside the paddle.
                # Bouncing them out or leaving an expensive hold is learned.
                corner=(kind==0)&(rng.random(n)<self.corner_drill_fraction)
                k=int(corner.sum());left=rng.random(k)<.5
                inset=rng.uniform(self.cfg.puck_radius+.002,self.decoder.low[0]+.015,k)
                puck[corner,0]=np.where(left,inset,self.cfg.width-inset)
                puck[corner,1]=rng.uniform(self.cfg.puck_radius+.002,self.decoder.low[1]+.02,k)
                tight=rng.random(k)<.35
                inset=np.where(tight,self.cfg.puck_radius+.0002,inset)
                puck[corner,0]=np.where(left,inset,self.cfg.width-inset)
                puck[np.flatnonzero(corner)[tight],1]=self.cfg.puck_radius+.0002
                puck[corner,2:]=0
                paddle[corner,0]=np.where(left,self.decoder.low[0]+.015,self.decoder.high[0]-.015)
                paddle[corner,1]=puck[corner,1]+rng.uniform(.12,.22,k)
                # Practice approaching both along the side rail and along the
                # back rail. These are reset poses, never prescribed actions.
                side_start=rng.random(k)<.5
                ids_side=np.flatnonzero(corner)[side_start]
                distance=rng.uniform(.12,.22,len(ids_side))
                paddle[ids_side,0]=puck[ids_side,0]+np.where(left[side_start],distance,-distance)
                paddle[ids_side,1]=self.decoder.low[1]+.015
                if self.corner_far_start_fraction:
                    # Games and the fringe benchmark reach a corner puck from
                    # anywhere; the two poses above are 0.12-0.22 m from it.
                    away = np.flatnonzero(corner)[rng.random(k) < self.corner_far_start_fraction]
                    paddle[away] = rng.uniform(self.decoder.low + .005, self.decoder.high - .005, (len(away), 2))
                    close = np.linalg.norm(paddle[away] - puck[away, :2], axis=1) < self.cfg.puck_radius + self.cfg.paddle_radius + .005
                    paddle[away[close]] = (self.decoder.low + self.decoder.high) / 2
                replay_actions[corner]=np.nan;starting_requests[corner]=0
                edge|=corner
            edge |= replay_fringe & np.isfinite(replay_actions[:,0])
            fixtures = Fixtures(np.zeros(n, int), puck, paddle, np.full(n, 0.5))
        else:
            self.kind[ids] = fixtures.task
        # Preserve the caller's fixtures but use a uniform reward/task semantics.
        fi = Fixtures(np.zeros(n, int), fixtures.puck, fixtures.paddle, fixtures.aim)
        obs = super().reset(
            seed=seed, mask=mask, fixtures=fi, opponent=opponent or "idle"
        )
        game_ids = ids[ids < round(self.n_envs * self.game_fraction)]
        if len(game_ids):
            game_mask = np.zeros(self.n_envs, bool)
            game_mask[game_ids] = True
            # Base reset initializes real game serves and synchronizes histories.
            self.base._opp_policy_id[game_ids] = _OPP_POLICY_MAP[opponent or "external"]
            if self.people is not None and opponent is None:
                self.base._opp_policy_id[game_ids[self._people_game[game_ids]]] = _OPP_POLICY_MAP["human_proxy"]
            self.base.reset(mask=game_mask)
            self.task[game_ids] = 3
            self.kind[game_ids] = 3
        self.recovery_drill[ids] = recovery & (self.kind[ids] == 1)
        self._recovery_fast_fallback[ids] = False
        velocity = np.column_stack((self.engine.puck_vx[ids], self.engine.puck_vy[ids]))
        delta = np.column_stack((self.engine.paddle_agent_x[ids]-self.engine.puck_x[ids],
                                self.engine.paddle_agent_y[ids]-self.engine.puck_y[ids]))
        self._recovery_started_behind[ids] = (delta*velocity).sum(axis=1) < 0
        self._recovery_ahead_paid[ids] = False
        self.defense_windup[ids] = windup & (self.kind[ids] == 2)
        self.edge_drill[ids] = edge & (self.kind[ids] == 0)
        self.defense_follow[ids] = False
        if self.defense_followthrough_fraction:
            self.defense_follow[ids] = (self.kind[ids] == 2) & (rng.random(len(ids)) < self.defense_followthrough_fraction)
        self._defense_blocked[ids] = False
        self._defense_deadline[ids] = np.inf
        self._edge_contact[:, ids] = False
        self._edge_paid[:, ids] = False
        self.edge_recovery_count[:, ids] = 0
        self._windup_release[ids] = np.inf
        self._windup_aim[ids] = .5
        self._windup_bank_side[ids] = 0
        windup_ids = ids[self.defense_windup[ids]]
        if len(windup_ids):
            self._windup_release[windup_ids] = rng.uniform(.3, 1.2, len(windup_ids))
            self._windup_velocity[windup_ids] = release_velocity[self.defense_windup[ids]]
            v = self._windup_velocity[windup_ids]
            self._windup_aim[windup_ids] = (self.engine.puck_x[windup_ids]
                - self.engine.puck_y[windup_ids] * v[:, 0] / v[:, 1])
            if self.defense_windup_bank_fraction:
                bank_ids = windup_ids[rng.random(len(windup_ids)) < self.defense_windup_bank_fraction]
                self._windup_bank_side[bank_ids] = rng.choice([-1, 1], len(bank_ids))
                from airhockey.neural_possession import goal_shot_velocity
                e = self.engine
                self._windup_velocity[bank_ids] = goal_shot_velocity(
                    np.column_stack((e.puck_x[bank_ids], e.puck_y[bank_ids])),
                    self._windup_aim[bank_ids], np.linalg.norm(self._windup_velocity[bank_ids], axis=1),
                    self._windup_bank_side[bank_ids], self.cfg,
                    e.wall_restitution[bank_ids], e.wall_tangential[bank_ids])
            self.base._opp_policy_id[windup_ids] = _OPP_POLICY_MAP["idle"]
        if self.random_practice_opponent:
            practice_ids = ids[(ids >= round(self.n_envs * self.game_fraction)) & ~self.defense_windup[ids]]
            if len(practice_ids):
                local = rng.uniform(
                    self.decoder.low, self.decoder.high, (len(practice_ids), 2)
                )
                local[:, 1] = self.cfg.height - local[:, 1]
                b, e = self.base, self.engine
                for col, axis in enumerate(("x", "y")):
                    value = local[:, col]
                    getattr(e, "paddle_opp_" + axis)[practice_ids] = value
                    for dyn in (b._opp_dyn, b._opp_dyn_free):
                        dyn[axis][practice_ids] = value
                        dyn["command_" + axis][practice_ids] = value
                    for prefix in ("opp", "own_opp"):
                        getattr(b, "_prev_" + prefix + "_" + axis)[practice_ids] = value
                    if b._cam_active:
                        b._cam_ring[:, practice_ids, 4 + col] = value
                b._sync_far_view(practice_ids)
        if self.practice_selfplay_fraction:
            practice_ids = ids[(ids >= round(self.n_envs * self.game_fraction)) & ~self.defense_windup[ids]]
            active = practice_ids[
                rng.random(len(practice_ids)) < self.practice_selfplay_fraction
            ]
            self.base._opp_policy_id[active] = _OPP_POLICY_MAP["external"]
        if self.stagger_games:
            # 900 s games started together end together, in one rollout and at
            # one thermal phase. The first game of each slot starts part-way
            # through its clock (its own stream); later ones run full length.
            first = ids[self._stagger_pending[ids] & (self.kind[ids] == 3)]
            self.elapsed[first] = self._stagger_rng.uniform(0, self.game_episode_seconds, len(first))
            self._stagger_pending[ids] = False
        if self.people is not None:
            self.strike_drill[ids] = False
            strike = ids[self._strike_slot[ids] & (self.kind[ids] == 2)] if drills else ids[:0]
            if len(strike):
                self._begin_strike_drills(strike, rng)
            playing = ids[(self._people_row[ids] >= 0)
                          & (self.base._opp_policy_id[ids] == _OPP_POLICY_MAP["human_proxy"])]
            self.people.restart(self._people_row[playing], strike=self.strike_drill[playing])
        self._velocity_ring[:, ids] = 0
        self._reversal_clock[ids] = np.inf
        self._prev_realized_accel[ids] = 0
        self._has_prev_accel[ids] = False
        self.dead_puck_clock[ids] = 0
        # A puck placed in a pocket by a reset was not sent there by anyone.
        self._pocket_inside[ids] = self._in_corner_pocket()[ids]
        self._pocket_owned[ids] = self._pocket_counted[ids] = False
        self._scoring_shot[ids] = -1
        self.prepared_events[ids] = 0
        for value in (
            self.touch_count,
            self.shot_count,
            self.aimed_count,
            self.fast_aimed_count,
            self.unproductive_returns,
            self.slow_possession_losses,
            self._slow_loss_paid,
            self.shot_route_counts,
            self.aimed_route_counts,
            self.last_shot_route,
            self.last_shot_request,
            self.shot_speed_sum,
            self.capture_count,
            self.convert_count,
            self.captured,
            self.capture_paid,
            self._slow_cushion_touched,
            self.control_time,
            self.reward_events,
            self.guard_changed,
            self.guard_unresolved,
            self.peak_load,
            self.overload_seconds,
            self.motion_accel_peak,
            self.motion_speed_peak,
            self.high_accel_seconds,
            self.shot_speed_histogram,
            self.target_histogram,
            self.turnovers,
            self.entry_outcomes,
            self.entry_speed,
            self.entry_outcomes_by_speed,
            self.productive_entries_by_speed,
            self.opportunity_entries_by_speed,
            self.productive_opportunities_by_speed,
            self.entry_flags,
            self.entry_active,
            self.entry_reachable_time,
        ):
            value[:, ids] = 0
        self.contact_clock[:, ids] = -100
        self.passive_returns[ids] = 0
        self.own_touched[ids] = False
        self.entry_active[0, ids] = self.engine.puck_y[ids] < 1
        self.entry_active[1, ids] = self.engine.puck_y[ids] > 1
        self.entry_speed[:, ids] = np.hypot(self.engine.puck_vx[ids], self.engine.puck_vy[ids])
        if self.shot_conditioned:
            # Fixtures may replace the original serve after base.reset().
            # Initialize requests against the actual new puck state and keep
            # base possession tracking synchronized, including partial resets.
            own = self.engine.puck_y < self.cfg.height / 2
            far = self.engine.puck_y > self.cfg.height / 2
            self.base._prev_in_half[ids] = own[ids]
            self.base._prev_in_far[ids] = far[ids]
            self.base._shot_type[ids] = 0
            self.base._shot_type_opp[ids] = 0
            if self.fixed_opponent_style_fraction:
                probabilities = self.base._shot_type_p_opp
                probabilities[ids] = self._explicit_request_p
                fixed = ids[(self.kind[ids] == 3) & (rng.random(len(ids)) < self.fixed_opponent_style_fraction)]
                probabilities[fixed] = np.eye(4)[rng.integers(1, 4, len(fixed))]
            self.base._draw_shot_types(mask & own, agent=True)
            self.base._draw_shot_types(mask & far, agent=False)
            prepared = (starting_requests != 0) & (self.kind[ids] != 3)
            self.base._shot_type[ids[prepared]] = starting_requests[prepared] % 4
            if len(windup_ids):
                self.base._shot_type[windup_ids] = rng.integers(1, 4, len(windup_ids))
        # Randomize initial heat in training drills; keep game heat continuous.
        skill_ids = ids[(self.kind[ids] != 3) | self._shutdown_reset[ids]
                        | (self.warm_game_start & self._initial_thermal_state[ids])]
        if len(skill_ids):
            for load in self.loads:
                level = rng.uniform(0.05, self.warm_start_max, (len(skill_ids), 2, 4))
                if self.correlated_warm_fraction:
                    hot = rng.random(len(skill_ids)) < self.correlated_warm_fraction
                    level[hot] = rng.uniform(min(.75, self.warm_start_max), self.warm_start_max, (hot.sum(), 1, 1))
                if self.cold_practice_fraction:
                    cold = (self.kind[skill_ids] != 3) & (rng.random(len(skill_ids)) < self.cold_practice_fraction)
                    level[cold] = rng.uniform(.05, min(.4,self.warm_start_max), (cold.sum(),2,4))
                if self.cold_game_start_fraction:
                    cold = ((self.kind[skill_ids] == 3) & self._initial_thermal_state[skill_ids]
                            & (rng.random(len(skill_ids)) < self.cold_game_start_fraction))
                    level[cold] = rng.uniform(.05, min(.4,self.warm_start_max), (cold.sum(),2,4))
                if self.edge_drill_max_load is not None:
                    # Side-rail practice from loads at which the visit a strike
                    # takes cannot trip a drive. With the usual starts (a third
                    # at 0.75-0.94) a stay by the right rail trips motor 0's
                    # fast limit in the drill, 12000 against 600 for leaving the
                    # puck, and without the rail anchor the arm learnt to leave
                    # every right-rail puck, cold ones too (v4.4.2 -> v4.4.10:
                    # 10% -> 67% of them never touched).
                    rail = self.edge_drill[skill_ids]
                    level[rail] = rng.uniform(.05, self.edge_drill_max_load, (rail.sum(), 2, 4))
                if self.fringe_drill_max_load is not None:
                    # The same for every stationary drill whose puck starts at
                    # rest at the edge of what the mallet reaches, whichever
                    # drill put it there (front edge, side rails, back rail,
                    # corners): the workspace's edges are where holding is
                    # dearest (1.2-1.6 of the limit if held), and v4.4.13,
                    # with the side rails cured this way, still left 8% of
                    # front-edge pucks.
                    e = self.engine
                    px, py = e.puck_x[skill_ids], e.puck_y[skill_ids]
                    still = np.hypot(e.puck_vx[skill_ids], e.puck_vy[skill_ids]) < DEAD_PUCK_SPEED
                    reach = self.cfg.puck_radius + self.cfg.paddle_radius
                    fringe = ((px < self.decoder.low[0] + FRINGE_DRILL_MARGIN)
                              | (px > self.decoder.high[0] - FRINGE_DRILL_MARGIN)
                              | (py < self.decoder.low[1] + FRINGE_DRILL_MARGIN)
                              | (py > self.decoder.high[1] + reach - FRINGE_DRILL_FRONT))
                    chosen = (self.kind[skill_ids] == 0) & still & fringe
                    level[chosen] = rng.uniform(.05, self.fringe_drill_max_load, (chosen.sum(), 2, 4))
                load.h[skill_ids] = level**2
                load.observed[skill_ids] = level
        self._shutdown_reset[ids] = False
        self._initial_thermal_state[ids] = False
        if self.stationary_rest_fraction:
            resting = ids[(self.kind[ids] == 0) & (rng.random(n) < self.stationary_rest_fraction)]
            if len(resting):
                # A physically consistent previous arrival action that held
                # the current paddle still. Quiet full-game states otherwise
                # differ from every drill's all-zero action-history reset.
                point = np.column_stack((self.engine.paddle_agent_x[resting], self.engine.paddle_agent_y[resting]))
                self.last_action[resting] = 0
                self.last_action[resting, :2] = 2 * (point-self.decoder.low) / (self.decoder.high-self.decoder.low) - 1
                self.last_action[resting, 4] = rng.uniform(-1, 1, len(resting))
                self.last_action[resting, 5] = 1
        replayed = np.isfinite(replay_actions[:, 0]) & (self.kind[ids] == 0)
        self.last_action[ids[replayed]] = replay_actions[replayed]
        thermal_replay=replayed&np.isfinite(replay_loads).all(axis=1)
        if thermal_replay.any():
            levels=replay_loads[thermal_replay].reshape(-1,2,4)
            self.loads[0].h[ids[thermal_replay]]=levels**2
            self.loads[0].observed[ids[thermal_replay]]=levels
        # Reset already computed observation may contain pre-randomization loads.
        # Reuse raw measured state; no extra _make_obs_direct velocity update.
        raw = self.base._make_obs_direct()
        obs = self._features(raw)
        if self._last_observation is not None:
            obs[~mask] = self._last_observation[~mask]
        self._last_observation = obs.copy()
        self._potential = self.potential()
        if not self.selfplay_lift:
            self.engine.agent_lift[:] = ~((self.kind == 3) & (self.base._opp_policy_id == _OPP_POLICY_MAP["external"]))
        if self.people is not None:
            # Other games keep the view of this tick they were already given.
            fresh = self.base.opponent_obs()
            if self._far_view_cache is None:
                self._far_view_cache = fresh
            else:
                self._far_view_cache[mask] = fresh[mask]
        return obs

    def defensive_depth_cost(self):
        e = self.engine
        preparing = (e.puck_vy >= 0) | (np.hypot(e.puck_vx, e.puck_vy) < 2)
        opponent_half = np.clip((e.puck_y - 1.0) / .15, 0, 1)
        excess = np.clip((e.paddle_agent_y - self.defensive_depth_target) /
                         max(self.decoder.high[1] - self.defensive_depth_target, .01), 0, 1)
        return preparing * opponent_half * excess**2

    def roam_reward(self, target_y=None):
        """0..1: how far forward in its workspace the mallet stands, and is
        being SENT (target_y, the destination of the arrival just asked for), while the opponent
        has the puck and no fast shot is on its way.

        Half on the command because one tick of a nudged target moves the
        mallet a millimetre or two at an idle cap: paid on position alone
        (weight 60, 26M steps) the term gave exploration nothing to find.

        Measured from the BACK edge of the workspace, so the slope is there
        where the full-strength model stands (0.13 m off its goal line). The
        first version started at the guard depth of 0.3 m: flat under the
        mallet, and 34M steps at weights 40 and 120 moved nothing."""
        e = self.engine
        preparing = (e.puck_vy >= 0) | (np.hypot(e.puck_vx, e.puck_vy) < 2)
        opponent_half = np.clip((e.puck_y - 1.0) / .15, 0, 1)
        low, high = self.decoder.low[1], self.decoder.high[1]
        forward = np.clip((e.paddle_agent_y - low) / max(high - low, .01), 0, 1)
        if target_y is not None:
            forward = .5 * (forward + np.clip((np.asarray(target_y) - low) / max(high - low, .01), 0, 1))
        return preparing * opponent_half * forward

    def step(self, action):
        action = np.asarray(action, np.float32)
        if action.shape != (self.n_envs, 6) or not np.isfinite(action).all():
            raise ValueError("expected finite [N,6] arrival actions")
        action = np.clip(action, -1, 1)
        guarded = np.stack((self.guard_changed[0], self.guard_unresolved[0]))
        target, cap = self._decode(action)
        # The arrival's DESTINATION, not this tick's waypoint (which sits a
        # few mm from the mallet whatever was asked).
        roam_target_y = self.decoder.unpack(action)[0][:, 1] if self.roam_weight else None
        guarded = np.stack((self.guard_changed[0], self.guard_unresolved[0])) - guarded
        b, e = self.base, self.engine
        launch = self.elapsed >= self._windup_release
        if launch.any():
            if self.defense_windup_lateral_speed or self.defense_windup_bank_fraction:
                # Retain the sampled hidden goal target and shot speed, but
                # launch from where the puck actually drifted to. No teleport.
                ids = np.flatnonzero(launch)
                v = self._windup_velocity[ids]
                aim = self._windup_aim[ids]
                from airhockey.neural_possession import goal_shot_velocity
                self._windup_velocity[ids] = goal_shot_velocity(
                    np.column_stack((e.puck_x[ids], e.puck_y[ids])), aim,
                    np.linalg.norm(v, axis=1), self._windup_bank_side[ids], self.cfg,
                    e.wall_restitution[ids], e.wall_tangential[ids])
            e.puck_vx[launch], e.puck_vy[launch] = self._windup_velocity[launch].T
            self._windup_release[launch] = np.inf
        low = 2 * (target - b._action_low) / (b._action_high - b._action_low) - 1
        accel = (
            2 * np.sqrt(np.clip((cap / b._agent_dyn["max_accel"] - 0.05) / 0.95, 0, 1))
            - 1
        )
        previous_action = self.last_action.copy()
        self.last_action[:] = action
        self.reward_events[:] = 0
        self.route_events[:] = 0
        self.load_cost[:] = 0
        self.peak_accel[:] = 0
        self._step_free_fast_aimed[:] = False
        scores, conceded = e.score_agent.copy(), e.score_opponent.copy()
        previous_aimed = self.aimed_count[0].copy()
        previous_edge_recoveries = self.edge_recovery_count[0].copy()
        previous_turnovers = self.turnovers[0].copy()
        old_own = e.puck_y < 1
        b.referee_active_mask = self.kind == 3
        if self.people is not None:
            self._command_people()
        old_velocity = np.column_stack((b._agent_dyn["vx"], b._agent_dyn["vy"]))
        raw, _, _, _, info = b.step(np.column_stack((low, accel)))
        self.elapsed += b.action_dt
        gf, ga = e.score_agent - scores, e.score_opponent - conceded
        credited = np.flatnonzero((gf > 0) & (self._scoring_shot[:, 0] >= 0))
        self.route_events[credited, self._scoring_shot[credited, 0], self._scoring_shot[credited, 1], 2] += 1
        self._scoring_shot[(gf + ga) > 0] = -1
        route_events = self.route_events.copy()
        if self.people is not None:
            self._far_view_cache = None
            # After a goal a serving tier's person puts the puck down at rest
            # on their half (human_proxy.serve_env), as on the table.
            rows = self._people_rows
            served, x, y = self.people.serve(((gf + ga) > 0)[rows] & self._people_game[rows]
                                             & (b._opp_policy_id[rows] == _OPP_POLICY_MAP["human_proxy"]))
            e.puck_x[rows[served]], e.puck_y[rows[served]] = x, y
            e.puck_vx[rows[served]] = e.puck_vy[rows[served]] = 0
        if self.recovery_get_ahead_bonus:
            self.reward_events[0] += self.recovery_get_ahead_bonus * self._recovery_approach_event()
        speed = np.hypot(e.puck_vx, e.puck_vy)
        for side in (0, 1):
            prefix = "paddle_opp" if side else "paddle_agent"
            gap = (
                np.hypot(
                    e.puck_x - getattr(e, prefix + "_x"),
                    e.puck_y - getattr(e, prefix + "_y"),
                )
                - 0.0911
            )
            local_puck = np.column_stack(
                (e.puck_x, self.cfg.height - e.puck_y if side else e.puck_y)
            )
            closest = np.clip(local_puck, self.decoder.low, self.decoder.high)
            reachable = np.linalg.norm(local_puck - closest, axis=1) <= (
                self.cfg.puck_radius + self.cfg.paddle_radius
            )
            controlled = (
                (speed < self.capture_max_speed)
                & (gap < 0.07)
                & (gap > -0.02)
                & (self.elapsed - self.contact_clock[side] < 0.6)
                & reachable
                & ((self.capture_depth_margin == 0) |
                   (local_puck[:, 1] <= self.decoder.high[1] - self.capture_depth_margin))
            )
            own_half = e.puck_y > 1 if side else e.puck_y < 1
            if side == 0:
                within_reach = own_half & reachable
            self.captured[side] &= (gap < 0.30) & own_half & reachable
            self.capture_paid[side, ~own_half] = False
            self._slow_cushion_touched[side, ~own_half] = False
            self.control_time[side] = np.where(
                controlled, self.control_time[side] + 0.02, 0
            )
            newly = (self.control_time[side] >= self.capture_duration) & ~self.captured[side]
            self.capture_count[side] += newly
            self.entry_flags[side, newly, 1] = True
            self.captured[side] |= newly
            self.reward_events[side] += self.capture_weight * (
                newly & ~self.capture_paid[side]
            )
            if side == 0:
                self.reward_events[side] += self.recovery_capture_bonus * (
                    newly & ~self.capture_paid[side] & self.recovery_drill
                )
            self.capture_paid[side] |= newly
            if self.edge_recovery_weight:
                self.reward_events[side] += self.edge_recovery_weight * self._edge_recovery_event(side, excluded=(gf + ga) > 0)
            levels = self.loads[side].levels.max(axis=(1, 2))
            self.peak_load[side] = np.maximum(self.peak_load[side], levels)
            self.overload_seconds[side] += 0.02 * (levels >= 1)
            ended = self.entry_active[side] & ~own_half
            self.reward_events[side] -= self.slow_exit_penalty * self._slow_possession_loss(side, (gf+ga)>0)
            self._slow_loss_paid[side, ended | ((gf+ga)>0)] = False
            self._edge_contact[side, ended | ((gf + ga) > 0)] = False
            self._edge_paid[side, ended | ((gf + ga) > 0)] = False
            unproductive = (
                ended & (self.entry_reachable_time[side] >= 0.1)
                & ~self.entry_flags[side, :, 1] & ~self.entry_flags[side, :, 3]
                & ((gf + ga) == 0)
            )
            self.unproductive_returns[side] += unproductive
            self.reward_events[side] -= self.unproductive_return_penalty * unproductive
            self.entry_outcomes[side, ended, 0] += 1
            self.entry_outcomes[side, ended, 1:5] += self.entry_flags[side, ended]
            self.entry_outcomes[side, ended, 5] += (
                self.entry_reachable_time[side, ended] >= 0.1
            ) & ~self.entry_flags[side, ended, 0]
            ended_ids = np.flatnonzero(ended)
            speed_bins = np.digitize(self.entry_speed[side, ended], [2, 5, 8])
            outcomes = np.column_stack((
                np.ones(len(ended_ids), int), self.entry_flags[side, ended],
                (self.entry_reachable_time[side, ended] >= 0.1) & ~self.entry_flags[side, ended, 0],
            ))
            self.entry_outcomes_by_speed[side, ended_ids, speed_bins] += outcomes
            productive = self.entry_flags[side, ended, 1] | self.entry_flags[side, ended, 3]
            opportunity = self.entry_reachable_time[side, ended] >= .1
            self.productive_entries_by_speed[side, ended_ids, speed_bins] += productive
            self.opportunity_entries_by_speed[side, ended_ids, speed_bins] += opportunity
            self.productive_opportunities_by_speed[side, ended_ids, speed_bins] += productive & opportunity
            entered = ~self.entry_active[side] & own_half
            self.entry_speed[side, entered] = speed[entered]
            self.entry_flags[side, entered] = False
            self.entry_reachable_time[side, entered] = 0
            self.entry_reachable_time[side] += 0.02 * (own_half & reachable)
            self.entry_active[side] = own_half
        returned = old_own & (e.puck_y >= 1) & (gf + ga == 0)
        passive = returned & ~self.own_touched
        self.passive_returns += passive
        self.own_touched[~old_own & (e.puck_y < 1)] = False
        game = self.kind == 3
        # Self-play must not reward mutually farming gentle exchanges. Skill
        # outcomes are competitive in games; real goals remain the main prize.
        reward = np.where(game, self.game_goal_weight, self.skill_goal_weight) * gf
        reward -= np.where(game, self.game_goal_weight, self.skill_concede_weight) * ga
        far_income = game * self.reward_events[1]
        if self.people is not None:
            # The far side's shaping income is a robot's: shot requests, the
            # robot's reach, its captures. A person has none of them, and
            # their strikes judged against a request they never saw moved
            # the learner's reward by 16 a second either way. Goals stand.
            far_income[self._people_game & (b._opp_policy_id == _OPP_POLICY_MAP["human_proxy"])] = 0
        shaping = np.where(game, self.game_shaping_scale, 1.0)
        reward = reward + shaping * (self.reward_events[0] - far_income) - 0.005
        reward += game * self.prepared_events
        self.prepared_events[:] = 0
        reward -= 0.5 * passive * shaping
        reward += 0.5 * info["penalty"]
        reward += (25 - self.turnover_weight) * (self.turnovers[0] - previous_turnovers)
        reward -= self.load_weight * self.load_cost
        # Bounded per-second cost near the two side rails and back rail.
        # A brief interception costs little; there is no edge exclusion or
        # action override. Opponent-side dwell cannot earn positive reward.
        edge_cost = self.edge_dwell_cost()
        reward -= self.edge_dwell_weight * b.action_dt * edge_cost
        reward -= (game | self.defense_windup) * self.readiness_cost_weight * b.action_dt * self._readiness_running_cost
        # Training-only preference while the opponent can prepare a shot.
        # Stops charging once a fast shot is incoming; never clips an action.
        reward -= self.defensive_depth_weight * b.action_dt * self.defensive_depth_cost()
        if self.roam_weight:
            reward += self.roam_weight * b.action_dt * self.roam_reward(roam_target_y)
        # Accel cap asked for while nothing on the table needs it. The sim's
        # paddle follows any cap exactly; the table's tips its mallet past
        # ~1.5 g, rings its cables and sags the motor supply, so a guard
        # pose held at 57 m/s^2 shook the mallet off the surface and tripped
        # BusVoltageLow (2026-10-18). Calm fades out as the puck or the
        # opponent's mallet speeds up, so blocks and strikes keep the cap.
        fraction = cap / b._agent_dyn["max_accel"]
        activity = np.maximum(np.hypot(e.puck_vx, e.puck_vy), np.hypot(e.paddle_opp_vx, e.paddle_opp_vy))
        calm = np.clip(1 - activity / self.calm_speed, 0, 1) * np.where(e.puck_y < self.cfg.height / 2, self.calm_own_half_scale, 1)
        if self.calm_reachable_scale is not None:
            # A slow puck within reach is waiting to be struck: the table is
            # not quiet, and the cap that strikes it is not an idle cap.
            calm = np.where(within_reach, np.clip(1 - activity / self.calm_speed, 0, 1) * self.calm_reachable_scale, calm)
        self.calm_seconds += b.action_dt * calm
        self.calm_cap_seconds += b.action_dt * calm * fraction
        self.calm_high_cap_seconds += b.action_dt * calm * (fraction > 0.2)
        # Squared (2) is nearly free at small caps; linear above the 5% floor
        # (1) keeps pulling an idle 13-17 m/s^2 guard down to production's 5.
        excess = fraction ** 2 if self.calm_accel_power == 2 else np.maximum(fraction - 0.05, 0)
        reward -= self.calm_accel_weight * b.action_dt * calm * excess
        # What the table's mallet and drives pay for and the sim's do not
        # (v4, 2026-10/11: cap > 80 m/s^2 on 13% of ticks, 32 reversals a
        # minute, pucks under a mallet braking from a sprint). Counted every
        # step; charged at a nonzero weight. Per tick, as the table logs and
        # airhockey.playability measure them.
        limit = b._agent_dyn["max_accel"]
        velocity = np.column_stack((b._agent_dyn["vx"], b._agent_dyn["vy"]))
        realized_vec = (velocity - old_velocity) / b.action_dt
        realized = np.linalg.norm(realized_vec, axis=1)
        jerk_mag = np.where(
            self._has_prev_accel,
            np.linalg.norm(realized_vec - self._prev_realized_accel, axis=1) / b.action_dt,
            0.0,
        )
        self._prev_realized_accel[:] = realized_vec
        self._has_prev_accel[:] = True
        over = realized > self.accel_duty_threshold
        far = e.puck_y > self.cfg.height / 2
        cap_excess = np.clip((cap - self.far_cap_threshold) / np.maximum(limit - self.far_cap_threshold, 1e-9), 0, 1)
        # The cap asked for while still flying forward after a strike is the
        # brake: charged, v5a asked for 42 instead of 58 m/s^2 there and left
        # the stop to the motion guard at 70-100.
        idle_cap = far if self.far_cap_max_speed is None else far & (
            np.linalg.norm(old_velocity, axis=1) < self.far_cap_max_speed)
        if self.far_cap_brake_seconds is not None:
            # Round 2 freed every fast tick, and with it a fast walk back to
            # guard at a raised cap (a3: cap > 40 on 55% of ticks 0.2-0.5 s
            # after its own shot, v4 16%). Only the stop is the brake.
            idle_cap = far & (idle_cap | (self.elapsed - self.contact_clock[0] > self.far_cap_brake_seconds))
        # Dead puck: see DEAD_PUCK_SPEED. A goal moves the puck; start again.
        # Once it has lain, the clock (and past the grace, the cost) runs on
        # through a tap: a puck sent drifting at 0.4 m/s is no more in play
        # than one at rest, and pausing there made the tap the cheapest way
        # out of the cost.
        lying = within_reach & (speed < DEAD_PUCK_SPEED)
        self.dead_puck_clock[~within_reach | (speed >= DEAD_PUCK_RELEASE) | ((gf + ga) > 0)] = 0
        waiting = within_reach & (speed < DEAD_PUCK_RELEASE) & ((gf + ga) == 0) & (lying | (self.dead_puck_clock > 0))
        self.dead_puck_clock[waiting] += b.action_dt
        dead = waiting & (self.dead_puck_clock > self.dead_puck_grace)
        side_strip = (e.puck_x < self.decoder.low[0] + RAIL_ZONE_MARGIN) | (e.puck_x > self.decoder.high[0] - RAIL_ZONE_MARGIN)
        fringe = side_strip | (e.puck_y < self.decoder.low[1] + RAIL_ZONE_MARGIN)
        anchor_zone = np.where(self.edge_drill | (waiting & fringe), ANCHOR_RAIL,
                               np.where(waiting, ANCHOR_OPEN, ANCHOR_NONE)).astype(np.int8)
        if self.anchor_side_rail_open_y is not None:
            anchor_zone[waiting & side_strip & (e.puck_y > self.anchor_side_rail_open_y)] = ANCHOR_OPEN
        if self.anchor_front_margin is not None:
            anchor_zone[waiting & (e.puck_y > self.decoder.high[1] + self.anchor_front_margin)] = ANCHOR_NONE
        # A raised cap kept up beside a puck that has lain past the strike's
        # own time (p50 0.3 s, p99 ~1 s after the anchor's start).
        dithering = waiting & (self.dead_puck_clock > self.dead_puck_cap_grace)
        # A slow puck the learner sent into a back-corner pocket: counted once,
        # when it comes to lie there. A puck a reset put there is nobody's.
        pocket = self._in_corner_pocket()
        entered = pocket & ~self._pocket_inside
        self._pocket_owned[entered] = (self.own_touched & (speed < CORNER_POCKET_ENTRY_SPEED))[entered]
        self._pocket_owned[~pocket | ((gf + ga) > 0)] = False
        self._pocket_counted[~pocket | ((gf + ga) > 0)] = False
        # Not in a corner / edge drill slot: its puck starts in or beside the
        # pocket, and one nudged out that rolls back must not cost more than
        # one never touched.
        wedged = pocket & self._pocket_owned & ~self._pocket_counted & (speed < DEAD_PUCK_SPEED) & ~self.edge_drill
        self._pocket_counted |= wedged
        self._pocket_inside = pocket
        effort = np.maximum(realized ** 2 - self.accel_effort_threshold ** 2, 0) / limit ** 2
        substep_effort = np.maximum(self.peak_accel ** 2 - self.substep_accel_effort_threshold ** 2, 0) / limit ** 2
        jerk_effort = (np.maximum(jerk_mag - self.jerk_threshold, 0) / 1000.0) ** 2
        approaching = (e.puck_vy <= -2.0) & (self.elapsed - self.contact_clock[0] >= DEFENSE_MOTION_STRIKE_SECONDS)
        inc_cap_excess = np.clip((cap - self.incoming_cap_threshold) / np.maximum(limit - self.incoming_cap_threshold, 1e-9), 0, 1) ** 2
        motion = np.column_stack((
            b.action_dt * over, b.action_dt * over * np.minimum(realized / limit, 1),
            self._reversal_events(velocity), b.action_dt * far,
            b.action_dt * (idle_cap & (cap > self.far_cap_threshold)), b.action_dt * idle_cap * cap_excess,
            guarded[0], guarded[1], b.action_dt * effort,
            b.action_dt * calm * np.linalg.norm(velocity, axis=1), b.action_dt * dead,
            b.action_dt * dithering * np.maximum(fraction - 0.05, 0), wedged,
            b.action_dt * substep_effort, b.action_dt * jerk_effort, b.action_dt * approaching * inc_cap_excess))
        self.motion_totals += motion
        # Hard acceleration costs more outside the learner's own possession
        # (2026-11-19, from the table: half the goals v4.1.2 / v4.3.12
        # conceded went in off or under their own moving mallet, none of the
        # 15 m/s^2 beginner's; the request was calmer defending WITHOUT
        # softer shots). Its possession: a puck on its half slower than
        # DEFENSE_MOTION_PUCK_SPEED, and the quarter second after its own
        # contact (the strike's follow-through and brake). Everything else
        # -- an incoming shot, the puck away, a volley at a moving puck --
        # pays the duty, reversal and effort charges times the scale.
        harder = 1.0
        own = None
        if self.defense_motion_scale != 1 or self.own_motion_scale != 1 or self.own_reversal_scale is not None:
            own = ((e.puck_y < self.cfg.height / 2) & (speed < DEFENSE_MOTION_PUCK_SPEED)) | (
                self.elapsed - self.contact_clock[0] < DEFENSE_MOTION_STRIKE_SECONDS)
            harder = np.where(own, self.own_motion_scale, self.defense_motion_scale)
        if self.incoming_motion_scale != 1:
            # The phase the bounce-ins happen in, charged on its own scale:
            # a shot on the learner's half travelling at its goal. On the
            # table (v4.3.12, 2026-11-19) that is 2% of the time and 30% of
            # all acceleration effort above 40 m/s^2, the mallet at 45 m/s^2
            # rms and up to 3 m/s; the 15 m/s^2 beginner meets the same shots
            # at 11 m/s^2 rms and lets no more of them in. The general scale
            # at 4 makes a lunge cost ~15 against a goal's 600 and moved
            # nothing in 100M steps (v4.4.9).
            incoming = ((e.puck_y < self.cfg.height / 2) & (e.puck_vy <= -INCOMING_SHOT_SPEED)
                        & (self.elapsed - self.contact_clock[0] >= DEFENSE_MOTION_STRIKE_SECONDS))
            harder = np.where(incoming, self.incoming_motion_scale, harder)
        own_open = own & (anchor_zone != ANCHOR_RAIL) & (self.kind != 0) if own is not None else None
        reversal_harder = (np.where(own_open, self.own_reversal_scale, harder)
                           if self.own_reversal_scale is not None and own_open is not None else harder)
        if self.accel_duty_weight or self.reversal_weight or self.far_cap_weight:
            reward -= (harder * self.accel_duty_weight * motion[:, 1]
                       + reversal_harder * self.reversal_weight * motion[:, 2]
                       + self.far_cap_weight * motion[:, 5])
        if (self.guard_weight or self.guard_unresolved_weight or self.accel_effort_weight
                or self.idle_speed_weight or self.dead_puck_weight):
            reward -= (self.guard_weight * motion[:, 6] + self.guard_unresolved_weight * motion[:, 7]
                       + harder * self.accel_effort_weight * motion[:, 8] + self.dead_puck_weight * motion[:, 10]
                       # Games only: a drill starts the mallet anywhere, and
                       # walking to a guard post before the launch is its point.
                       + self.idle_speed_weight * game * motion[:, 9])
        if self.dead_puck_cap_weight or self.own_corner_weight:
            reward -= self.dead_puck_cap_weight * motion[:, 11] + self.own_corner_weight * motion[:, 12]
        if self.substep_accel_effort_weight or self.jerk_weight or self.incoming_cap_weight:
            reward -= (harder * (self.substep_accel_effort_weight * motion[:, 13]
                                 + self.jerk_weight * motion[:, 14])
                       + self.incoming_cap_weight * motion[:, 15])
        # Small action-change cost, not a cap on learned rapid responses.
        reward -= 0.002 * ((action - previous_action) ** 2).sum(axis=1)
        skill = self.kind != 3
        skill_seconds = np.where(self.edge_drill, 12, 6 if self.possession_followthrough else 4)
        if self.people is not None:
            skill_seconds = np.where(self.strike_drill, STRIKE_DRILL_SECONDS, skill_seconds)
        timeout = self.elapsed >= skill_seconds
        if self.defense_followthrough_fraction:
            # After its block a follow-through drill runs on its own clock.
            timeout = np.where(self._defense_blocked, self.elapsed >= self._defense_deadline, timeout)
        terminal = skill & (((gf + ga) > 0) | timeout)
        reward[terminal & (gf == 0)] -= 2
        # Expiring without attempting an aimed shot must not be cheaper than
        # playing. A conceded goal already has its own penalty; do not charge
        # both, which would restore an incentive to wait out the exercise.
        stationary_timeout = (self.elapsed >= skill_seconds) & ((gf + ga) == 0)
        reward -= self.stationary_failure_penalty * (stationary_timeout & (self.kind == 0) & (self.aimed_count[0] == 0))
        if self.defense_clear_reward:
            # Training-only isolated defense: a touched puck cleared into the
            # opponent half, or measured control, is a successful defense.
            # A miss that merely times out cannot earn this reward. Full games
            # keep their competitive scoring and ordinary termination rules.
            defended = (self.kind == 2) & (ga == 0) & (
                (self.capture_count[0] > 0)
                | ((self.touch_count[0] > 0) & (e.puck_y >= 1) & ((e.puck_vy > 0) | (gf > 0)))
            )
            if self.defense_block_only:
                # Resolve the first attack without demanding possession or a
                # counterattack. A contact that still travels goalward is not
                # a block; follow it until it reverses, stops, or concedes.
                defended = (self.kind == 2) & (ga == 0) & (self.touch_count[0] > 0) & (
                    (e.puck_vy > .05) | (np.hypot(e.puck_vx, e.puck_vy) < .3))
                if self.defense_followthrough_fraction:
                    first = defended & self.defense_follow & ~self._defense_blocked
                    reward[first] += self.defense_clear_reward
                    self._defense_blocked |= first
                    self._defense_deadline[first] = self.elapsed[first] + DEFENSE_FOLLOW_SECONDS
                    # The rest of the possession: ends when the puck leaves
                    # the half (struck, or lost), at a goal, or on the clock.
                    blocked = self.defense_follow & self._defense_blocked
                    left = blocked & (e.puck_y >= self.cfg.height / 2)
                    converted = self.convert_count[0] > 0
                    reward[left & converted] += 60
                    reward[left & ~converted & (self.fast_aimed_count[0] > 0)] += 35
                    # Holding the recovered puck until the clock runs out is
                    # not a recovery.
                    reward[blocked & ~first & timeout & ~left & ((gf + ga) == 0)] -= 60
                    terminal |= left
                    defended &= ~self.defense_follow
            terminal |= defended
            reward[defended] += self.defense_clear_reward
        if self.possession_followthrough:
            receive = self.kind == 1
            reward[receive] -= self.skill_goal_weight * gf[receive]
            converted = self.convert_count[0] > 0
            fallback = ((self.fast_aimed_count[0] > 0) & ~self.recovery_drill) | self._recovery_fast_fallback
            success = converted | fallback
            finish = receive & (success | terminal | (e.puck_y >= self.cfg.height / 2))
            terminal |= finish
            reward[finish & converted] += 60
            fallback_finish = finish & ~converted & fallback
            fallback_credit = 35 * np.where(self.recovery_drill, self.recovery_fallback_scale, 1)
            reward[fallback_finish] += fallback_credit[fallback_finish]
            reward[finish & ~success] -= 60
        elif self.receive_drill or self.productive_receive_drill:
            receive = self.kind == 1
            # Curriculum episodes end at a successful receive, not a volley.
            # The same network learns stationary shots in neighboring slots;
            # no task label is exposed and deployment has no such episode rule.
            reward[receive] -= self.skill_goal_weight * gf[receive]
            # Scoring an early volley also ends a skill episode. It must count
            # as a failed reception, rather than escape the uncaught-puck cost
            # simply by reaching the goal before the drill's time limit.
            captured = self.capture_count[0] > 0
            fallback = self.fast_aimed_count[0] > 0
            success = captured | (self.productive_receive_drill & fallback)
            finish = receive & (success | (self.elapsed >= 1.2) | terminal)
            terminal |= finish
            failed = finish & ~success
            gap = np.hypot(e.puck_x - e.paddle_agent_x, e.puck_y - e.paddle_agent_y)
            reward[failed] -= (2 * np.minimum(speed, 5) + 3 * np.minimum(gap, 1))[
                failed
            ]
            if self.productive_receive_drill:
                # A short curriculum exercise: control is preferred, but an
                # accurate >=4 m/s return is a useful alternative. Avoid paying
                # the full requested-shot bonus while ending immediately at
                # control, which would unfairly favor volleys in this exercise.
                # Full games and ordinary strike exercises keep their rewards.
                reward[receive] -= np.maximum(self.reward_events[0, receive], 0)
                reward[finish & captured] += 60
                reward[finish & ~captured & fallback] += 35
                reward[failed] -= 30
        if self.possession_delay_weight:
            waiting = np.clip(self.base._t_side - 4, 0, 10)
            reward -= game * self.possession_delay_weight * b.action_dt * waiting * np.where(e.puck_y < self.cfg.height / 2, 1, -1)
        truncate = ~skill & (self.elapsed >= self.game_episode_seconds)
        shutdown = np.zeros(self.n_envs, bool)
        if self.terminate_overload:
            shutdown = self.loads[0].levels.max(axis=(1, 2)) >= self.shutdown_level
            terminal |= shutdown
            reward[shutdown] -= self.shutdown_penalty
            self._shutdown_reset |= shutdown
        after = self.potential()
        reward += shaping * (self.discount * np.where(terminal, 0, after) - self._potential)
        self._potential = after
        if self.goals_only:
            # Deliberately bypass ALL shaping, including hard-coded time,
            # passive-return, effort and potential-difference terms. Keep
            # event counters for evaluation, but give PPO only real goals.
            reward = gf.astype(np.float32) - ga.astype(np.float32)
        self.captured[:, (gf + ga) > 0] = False
        self.capture_paid[:, (gf + ga) > 0] = False
        self._slow_cushion_touched[:, (gf + ga) > 0] = False
        self.own_touched[(gf + ga) > 0] = False
        self.control_time[:, (gf + ga) > 0] = 0
        obs = self._features(raw)
        self._last_observation = obs.copy()
        info.update(
            shutdown=shutdown,
            critic_context=self.critic_context(),
            goals=gf,
            conceded=ga,
            kind=self.kind.copy(),
            contacts=self.touch_count[0].copy(),
            captures=self.capture_count[0].copy(),
            edge_recoveries=self.edge_recovery_count[0].copy(),
            conversions=self.convert_count[0].copy(),
            shots=self.shot_count[0].copy(),
            aimed=self.aimed_count[0].copy(),
            shot_speed_sum=self.shot_speed_sum[0].copy(),
            passive_returns=self.passive_returns.copy(),
            unproductive_returns=self.unproductive_returns[0].copy(),
            slow_possession_losses=self.slow_possession_losses[0].copy(),
            request_matches=np.trace(self.aimed_route_counts[0, :, 1:, 1:], axis1=1, axis2=2),
            route_events=route_events,
            load_peak=self.peak_load[0].copy(),
            overload_seconds=self.overload_seconds[0].copy(),
            peak_accel=self.peak_accel.copy(),
            edge_dwell_cost=edge_cost.copy(),
            motion=motion.astype(np.float32),
            dead_puck_clock=self.dead_puck_clock.astype(np.float32),
            anchor_zone=anchor_zone,
            step_success=((self.aimed_count[0] > previous_aimed)
                          | (self.edge_recovery_count[0] > previous_edge_recoveries)),
            free_shot_success=self._step_free_fast_aimed.copy(),
        )
        return (
            obs,
            (reward if self.goals_only else self.reward_scale * reward).astype(np.float32),
            terminal,
            truncate,
            info,
        )

    def edge_dwell_cost(self):
        e=self.engine
        margin=np.column_stack((e.paddle_agent_x-self.decoder.low[0],
            self.decoder.high[0]-e.paddle_agent_x,e.paddle_agent_y-self.decoder.low[1]))
        return np.square(np.clip(1-margin/self.edge_dwell_band,0,1)).sum(axis=1)
