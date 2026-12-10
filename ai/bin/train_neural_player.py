#!/usr/bin/env python3
"""PPO for a single neural player; simulation only, no tactical controller."""

import argparse
import copy
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import signal
from airhockey.dynamics import workspace_in_sim
import time

import numpy as np
import torch

from airhockey.neural_player import NeuralPlayer, PhysicalHistory, RecoveryExplorationBias, log_probability, defensive_request_consistency, recovery_exploration_scale, recovery_exploration_window, thermal_effort_exploration_scale, backtrack_actor_step
from airhockey.neural_finetune import (ANCHOR_DIMS, ANCHOR_SPACES, GUARD, MODE_NAMES, TEACHER_MASKS, adapt_learning_rate, anchor_error,
                                       anchor_mean, complete_initialization,
                                       diagnostic_subset, initialization_model, load_teacher, masked_mean,
                                       rail_reference_mask, reference_slots, resting_teacher_mask, std_floor, dead_puck_exploration_scale, teacher_mask, teacher_opponent_slots,
                                       teacher_error, teacher_regression, teacher_weight)
from airhockey.neural_training import MOTION_COLUMNS, NeuralTrainingEnv, route_report
from airhockey.on_policy import advantages
from airhockey.thermal import DEFAULT_MODEL

ROOT = Path(__file__).resolve().parents[2]
ACTIVE_RUN = None
ACTIVE_SAVE = None
ACTIVE_ENV = None
# Slot classes of the per-slot reports: the environment's kinds 0-3, people-driven games apart.
SLOT_NAMES = ("stationary", "receiving", "defense", "games", "people")


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def make_optimizer(net, actor_lr, value_lr, saved=None):
    groups = [
        {"params": net.actor_parameters(), "lr": actor_lr},
        {"params": net.value_parameters(), "lr": value_lr},
    ]
    optimizer = torch.optim.Adam(groups, eps=1e-5)
    if saved is not None:
        if len(saved["param_groups"]) == 1:
            # Older files used module parameter order in one group. Load that
            # order first, then retain moments keyed by the actual Parameters.
            previous = torch.optim.Adam(net.parameters(), lr=actor_lr, eps=1e-5)
            previous.load_state_dict(saved)
            optimizer.state = previous.state
        else:
            optimizer.load_state_dict(saved)
        optimizer.param_groups[0]["lr"] = actor_lr
        optimizer.param_groups[1]["lr"] = value_lr
    return optimizer


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", required=True)
    p.add_argument("--evaluation-dir", type=Path, help="Local evaluation artifacts for the training dashboard")
    p.add_argument("--steps", type=int, default=20_000_000)
    p.add_argument("--n-envs", type=int, default=256)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--rollout", type=int, default=128)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch", type=int, default=2048)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--value-lr", type=float)
    p.add_argument("--std-scale", type=float, default=1)
    p.add_argument("--entropy", type=float, default=0.003)
    p.add_argument("--target-kl", type=float, default=0.025,
                   help="Stop actor updates within a rollout once sampled policy KL exceeds this value")
    p.add_argument("--backtrack-kl", action="store_true",
                   help="Shorten each actor optimizer proposal if its post-step minibatch KL exceeds target-kl")
    p.add_argument("--stage", type=int, default=0)
    p.add_argument('--accel',type=float,default=60)
    p.add_argument('--body-accel',type=float,help='Limit the learner\'s body below --accel, m/s^2: inputs and outputs stay in --accel units (a checkpoint continues unchanged), its commanded cap and guard braking are held to this. Recorded as body_accel in run.json; the far side keeps --accel')
    p.add_argument('--workspace',choices=['legacy','rail30'],default='legacy')
    p.add_argument('--thermal-model',type=Path,default=DEFAULT_MODEL)
    p.add_argument('--edge-dwell-weight',type=float,default=0,help='Maximum cost per second per nearby rail')
    p.add_argument('--edge-dwell-band',type=float,default=.06,help='Soft penalty band inside workspace boundary, meters')
    p.add_argument('--project-rail-contacts',action='store_true',help='Resolve rail penetration introduced by paddle contact')
    p.add_argument('--edge-clearance-weight',type=float,default=0,help='Bounded potential for recovering a puck from rail corners')
    p.add_argument("--seed", type=int, default=20261801)
    p.add_argument("--save-every", type=int, default=500_000)
    p.add_argument("--width", type=int, help="Hidden width; inherit on resume, otherwise 256")
    p.add_argument("--history", type=int, help="Physical frames; inherit on resume, otherwise one")
    p.add_argument("--history-deltas", action="store_true",
                   help="Learn from past-minus-current physical frames; checkpoint migration preserves initial behavior")
    p.add_argument("--freeze-base-width", type=int,
                   help="Keep this existing actor prefix fixed after widening; inherit on resume, otherwise zero")
    p.add_argument("--shot-conditioned", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--shot-request", choices=["random", "left", "right", "straight"], default="random")
    p.add_argument("--shot-request-weight", type=float, default=0)
    p.add_argument("--wrong-shot-penalty", type=float, default=0)
    p.add_argument("--fallback-shot-scale", type=float, default=0)
    p.add_argument("--unproductive-return-penalty", type=float, default=0)
    p.add_argument("--setup-weight", type=float, default=3)
    p.add_argument("--setup-avoid-puck", action="store_true")
    p.add_argument("--control-potential-weight", type=float, default=0,
                   help="Bounded potential for slowing a recently touched, nearby puck")
    p.add_argument("--shot-setup-fraction", type=float, default=0,
                   help="Fraction of stationary training resets starting near a requested strike")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--torch-threads", type=int, default=2)
    p.add_argument("--resume", type=Path)
    p.add_argument("--initialize-from", type=Path,
                   help="Initialize actor from checkpoint; fresh optimizer, critic, opponent pool and run step count")
    p.add_argument("--goals-only", action="store_true",
                   help="Full-game neural self-play; reward exactly +1 scored/-1 conceded, no shaping")
    p.add_argument("--minutes", type=float, default=90)
    p.add_argument("--load-weight", type=float, default=0.15)
    p.add_argument("--load-energy-weight", type=float, default=2.,
        help="Ordinary I-squared energy cost inside the load penalty; near-overload cost remains separate")
    p.add_argument("--load-holding-weight", type=float, default=0.,
        help="Predictive penalty for continued holding at the current position")
    p.add_argument("--load-holding-horizon", type=float, default=15.)
    p.add_argument("--capture-weight", type=float, default=2)
    p.add_argument("--capture-max-speed", type=float, default=.65)
    p.add_argument("--capture-duration", type=float, default=.12)
    p.add_argument("--capture-depth-margin", type=float, default=0)
    p.add_argument("--slow-cushion-weight", type=float, default=0)
    p.add_argument("--slow-receiving-fraction", type=float, default=0)
    p.add_argument("--control-speed-scale", type=float, default=2)
    p.add_argument("--conversion-weight", type=float, default=4)
    p.add_argument("--capture-first", action="store_true")
    p.add_argument("--receive-drill", action="store_true")
    p.add_argument("--productive-receive-drill", action="store_true",
                   help="Short receiving curriculum: prefer control, accept fast aimed fallback shots")
    p.add_argument("--shot-power-weight", type=float, default=2)
    p.add_argument("--shot-power-exponent", type=float, default=1,
                   help="Speed credit exponent for aimed shots and requested routes")
    p.add_argument("--off-target-penalty", type=float, default=1)
    p.add_argument("--conversion-speed-weight", type=float, default=0)
    p.add_argument("--opponent-checkpoint", type=Path)
    p.add_argument("--opponent-reference", action="append", default=[])
    p.add_argument("--opponent-pool-size", type=int, default=4)
    p.add_argument("--gamma", type=float, default=0.995)
    p.add_argument("--warm-start-max", type=float, default=0.8)
    p.add_argument("--terminate-overload", action="store_true")
    p.add_argument("--fixed-practice-roles", action="store_true")
    p.add_argument("--random-practice-opponent", action="store_true")
    p.add_argument("--shutdown-penalty", type=float, default=100)
    p.add_argument("--game-goal-weight", type=float, default=25)
    p.add_argument("--skill-goal-weight", type=float, default=10)
    p.add_argument("--skill-concede-weight", type=float, default=12)
    p.add_argument("--turnover-weight", type=float, default=25)
    p.add_argument("--practice-selfplay-fraction", type=float, default=0)
    p.add_argument("--reward-scale", type=float, default=1)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--shutdown-level", type=float, default=1)
    p.add_argument("--practice-defense-fraction", type=float, default=0.25)
    p.add_argument("--defense-min-speed", type=float, default=2)
    p.add_argument('--defense-max-speed',type=float,default=12)
    p.add_argument("--wide-defense", action="store_true",
                   help="Practice direct and bank attacks across the scoring mouth and configured speeds")
    p.add_argument("--random-defense-start-fraction", type=float, default=0)
    p.add_argument("--defense-clear-reward", type=float, default=0)
    p.add_argument("--defense-block-only", action="store_true", help="End isolated defense at a block, without requiring control or an opponent-half clearance")
    p.add_argument("--defense-followthrough-fraction", type=float, default=0,
                   help="Share of block-only defense drills that continue after the block: the rebound must be recovered "
                        "(controlled and shot, or struck fast on target) before it leaves the half")
    p.add_argument("--defense-windup-fraction", type=float, default=0, help="Fraction of defensive practice with a hidden delay before a fast direct launch")
    p.add_argument("--shot-speed-scale", type=float, default=6)
    p.add_argument("--conversion-speed-scale", type=float, default=5)
    p.add_argument("--stochastic-opponents", action="store_true")
    p.add_argument("--receiving-min-speed", type=float, default=0.6)
    p.add_argument("--receiving-max-speed", type=float)
    p.add_argument("--rushed-shot-penalty", type=float, default=0)
    p.add_argument("--thermal-gain", type=float)
    p.add_argument("--ideal-sensing", action="store_true")
    p.add_argument("--report-sensing", action="store_true", help="Match live bounce-aware velocity fitting and real-fix dropout handling")
    p.add_argument("--continuous-rallies", action="store_true", help="No shot-clock resets; only re-serve dead pucks outside both robots' reach")
    p.add_argument("--possession-followthrough", action="store_true", help="Receiving drills continue through control to a shot")
    p.add_argument("--recovery-fraction", type=float, default=0, help="Fraction of receiving starts with a slow outgoing puck")
    p.add_argument("--recovery-min-speed", type=float, default=.15)
    p.add_argument("--recovery-max-speed", type=float, default=1.2)
    p.add_argument("--recovery-easy-fraction", type=float, default=0, help="Recovery curriculum starts already ahead of the departing puck")
    p.add_argument("--recovery-easy-arc", type=float, default=0, help="Radians of angular variation around easy recovery starts, bridging leading and trailing positions")
    p.add_argument("--recovery-capture-bonus", type=float, default=0, help="Once-per-possession control bonus in slow outgoing training drills only")
    p.add_argument("--recovery-fallback-scale", type=float, default=0, help="Later recovery curriculum credit [0,1] for an accurate requested >=6m/s shot without prior control")
    p.add_argument("--recovery-cushion-bonus", type=float, default=0, help="First leading-side contact credit proportional to actual slowing, in recovery drills only")
    p.add_argument("--recovery-cushion-signed", action="store_true", help="Smooth first-contact cushioning feedback, including a bounded cost for overpowered contacts")
    p.add_argument("--recovery-get-ahead-bonus", type=float, default=0, help="Once-only progress credit for going from behind to ahead without touching the outgoing puck")
    p.add_argument("--fixed-opponent-style-fraction", type=float, default=0, help="Fraction of full games whose neural opponent keeps one shot route for the entire game")
    p.add_argument("--recovery-approach-weight", type=float, default=0, help="Potential for meeting a slow outgoing puck on its leading side before control")
    p.add_argument("--readiness-weight", type=float, default=0, help="Training-only potential for coverage of direct goal threats")
    p.add_argument("--readiness-cost-weight", type=float, default=0, help="Per-second cost of exposed defense while the opponent can prepare a shot")
    p.add_argument("--defensive-depth-weight", type=float, default=0, help="Per-second cost of forward positioning while the opponent prepares; training only")
    p.add_argument("--defensive-depth-target", type=float, default=.30, help="No depth cost behind this distance from own goal, meters")
    p.add_argument("--game-shaping-scale", type=float, default=1.0,
                   help="Scale of the guidance rewards (shot, capture, request, potentials) in full-game slots; "
                        "0 = a game pays goals, the physical costs and the anti-stall rules only. Drills unchanged")
    p.add_argument("--game-prepared-shot-weight", type=float, default=0.0,
                   help="Full games only, the learner only, not scaled by --game-shaping-scale: this much for an on-target "
                        "shot struck from a captured puck, times a speed ramp from 0 at 2 m/s to 1 at 6 m/s. 0 = off")
    p.add_argument("--selfplay-lift", action=argparse.BooleanOptionalAction, default=True,
                   help="--no-selfplay-lift: the learner's mallet does not lift in full games against a neural far side "
                        "(it still does against people and in drills); with mallet_lift far_body=false that makes "
                        "robot-against-robot games the same at both ends")
    p.add_argument("--roam-weight", type=float, default=0,
                   help="Difficulty models: reward per second for standing forward of --defensive-depth-target while the opponent prepares")
    p.add_argument("--readiness-lateral-uncertainty", type=float, default=0, help="Opponent release-position uncertainty in meters for preparation rewards")
    p.add_argument("--defense-windup-bank-fraction", type=float, default=0,
                   help="Fraction of hidden delayed defensive releases aimed via a randomly chosen side rail")
    p.add_argument("--defense-windup-lateral-speed", type=float, default=0, help="Maximum lateral puck drift before a hidden delayed practice shot")
    p.add_argument("--slow-exit-penalty", type=float, default=0, help="Penalty for slow loss of reachable possession without a useful shot, even after capture")
    p.add_argument("--calm-accel-weight", type=float, default=0, help="Per-second cost of the squared accel-cap fraction while the puck and the opponent's mallet are slow (the table's mallet tips and its supply sags under needless caps)")
    p.add_argument("--calm-speed", type=float, default=1.5, help="Puck / opponent-mallet speed in m/s at which the calm-accel cost has faded to zero")
    p.add_argument("--calm-accel-power", type=float, default=2.0, choices=[1.0, 2.0], help="Calm-accel cost shape: 2 = squared fraction, 1 = linear above the 5%% floor")
    p.add_argument("--calm-own-half-scale", type=float, default=0.25, help="Calm-accel cost multiplier while the puck is on our half (strikes need the cap)")
    p.add_argument("--possession-delay-weight", type=float, default=0, help="Per-second cost for prolonged own-half possession, without teleporting the puck")
    p.add_argument("--game-episode-seconds", type=float, default=30)
    p.add_argument("--stationary-failure-penalty", type=float, default=0)
    p.add_argument("--stationary-rest-fraction", type=float, default=0)
    p.add_argument("--stationary-replay", type=Path)
    p.add_argument("--stationary-replay-fraction", type=float, default=0)
    p.add_argument("--edge-drill-fraction", type=float, default=0,
                   help="Fraction of stationary practice starting in reachable side fringes")
    p.add_argument('--corner-drill-fraction',type=float,default=0)
    p.add_argument("--edge-recovery-weight", type=float, default=0,
                   help="Once-per-possession credit for returning a touched fringe puck to the interior")
    p.add_argument("--edge-approach-weight", type=float, default=0,
                   help="Potential for approaching feasible contact with a slow side-fringe puck")
    p.add_argument("--edge-persistent-bias", type=float, default=0,
                   help="Training-only coherent random offsets in quiet side-fringe practice")
    p.add_argument("--correlated-warm-fraction", type=float, default=0)
    p.add_argument("--cold-practice-fraction", type=float, default=0, help="Fraction of short drills initialized below 40 percent load; full games retain their hot-start curriculum")
    p.add_argument("--cold-game-start-fraction", type=float, default=0, help="Fraction of initial full games starting cool; later ordinary resets preserve heat")
    p.add_argument("--warm-game-start", action="store_true", help="Randomize initial game heat too; never clear heat at subsequent game resets")
    p.add_argument("--game-fraction", type=float, default=None, help="Override full-game allocation for focused curricula")
    p.add_argument("--recovery-exploration", type=float, default=0, help="Training-only action std floor for slow departing or distant stationary pucks")
    p.add_argument("--recovery-exploration-seconds", type=float, default=0, help="Limit extra recovery noise to the beginning of receiving drills; 0 retains the unrestricted window")
    p.add_argument("--recovery-exploration-load-aware", action="store_true")
    p.add_argument("--recovery-persistent-bias", type=float, default=0,
                   help="Training-only persistent recovery perturbation strength; 0 disables")
    p.add_argument("--recovery-bias-block-steps", type=int, default=8,
                   help="Hold each recovery perturbation for this many 20ms decisions before first contact")
    p.add_argument("--recovery-explore-timing", action="store_true", help="Also explore arrival time and acceleration allowance in recovery states")
    p.add_argument("--quiet-exploration", action="store_true", help="Also explore near stationary pucks at half the recovery std floor; training only")
    p.add_argument("--hot-effort-exploration", type=float, default=0, help="Training-only raw effort std floor at high motor load, including saturated actions")
    p.add_argument("--practice-only-exploration", action="store_true", help="Restrict extra exploration floors to short drills; full games use the learned Gaussian variance")
    p.add_argument("--defense-request-consistency", type=float, default=0,
                   help="Auxiliary actor loss ignoring expired shot requests while the puck is in the opponent half")
    p.add_argument("--skill-reference", type=Path, help="Training-only learned reference for established stationary/fast receiving skills")
    p.add_argument("--skill-reference-weight", type=float, default=0)
    p.add_argument("--skill-reference-max-load", type=float, default=None, help="Preserve learned reference only below this observed load; let hot behavior change")
    p.add_argument("--skill-reference-incoming-only", action="store_true", help="Preserve only fast incoming responses, leaving quiet-state failures free to change")
    p.add_argument("--skill-replay", type=Path, help="Previously successful neural observations/actions for training-only preservation")
    p.add_argument("--skill-replay-weight", type=float, default=0)
    # RL fine-tuning of a distilled student. The teacher is training-only:
    # regression targets and a sparring partner, never a runtime controller.
    p.add_argument("--teacher", help="Training-only teacher spec, 'expert' or 'expert:key=value,...' (expert_player.py)")
    p.add_argument("--teacher-weight", type=float, default=0,
                   help="Actor loss weight on mean squared error of tanh(actor mean) to the teacher's action")
    p.add_argument("--teacher-weight-final", type=float,
                   help="Weight after --teacher-anneal-steps environment steps; default keeps --teacher-weight")
    p.add_argument("--teacher-anneal-steps", type=int, default=0,
                   help="Environment steps of linear annealing from --teacher-weight to --teacher-weight-final")
    p.add_argument("--teacher-mask", choices=TEACHER_MASKS, default="all",
                   help="Regress only where the teacher is: defense = blocking or guarding, threat = blocking, attack = attacking")
    p.add_argument("--teacher-free-guard-accel", action="store_true",
                   help="Leave the accel slot out of the teacher regression where the teacher is guarding; the reward (--calm-accel-weight) sets the idle cap")
    # Imitation anchors on resting pucks (round 3, 2026-11-10). Training-only
    # label sources; the one network is still all that runs.
    p.add_argument("--teacher-resting-weight", type=float, default=0,
                   help="Actor loss weight on the teacher's action where a puck has lain within reach on the open table "
                        "(not a corner / rail zone or drill) and the teacher attacks it; on top of --teacher-weight, "
                        "whatever --teacher-mask, and not annealed")
    p.add_argument("--teacher-resting-start", type=float, default=1.0,
                   help="s the puck has lain (the dead-puck clock) before that anchor applies")
    p.add_argument("--teacher-resting-dims", choices=sorted(ANCHOR_DIMS), default="all",
                   help="Outputs that anchor copies from the teacher: all six, the arrival time and accel cap, or the "
                        "cap alone (the rest stays the learner's own aim and shot)")
    p.add_argument("--skill-reference-rail-weight", type=float, default=0,
                   help="Actor loss weight on --skill-reference's action in corner / edge drill slots and where a puck "
                        "lies in the rail strip; independent of --skill-reference-weight")
    p.add_argument("--anchor-space", choices=ANCHOR_SPACES, default="squashed",
                   help="Where those two errors are taken: tanh(actor mean) against the action, or the mean against "
                        "atanh(action), which keeps a gradient where the output is saturated")
    p.add_argument("--anchor-kl-exempt", action="store_true",
                   help="Leave anchored samples out of the KL that stops, backtracks and adapts the actor step: the "
                        "trust region then guards every state except the ones the anchors are there to change")
    p.add_argument("--teacher-opponent-fraction", type=float, default=0,
                   help="Fraction of full-game slots whose far side is the deterministic teacher, never a fixed-reference slot (id %% 4 == 0)")
    p.add_argument("--actor-steps-min", type=int, default=0,
                   help="Actor minibatch steps per update before the KL early stop (or --backtrack-kl) may veto a step; KL is still logged")
    p.add_argument("--adaptive-lr", action="store_true",
                   help="Scale the actor learning rate by 1.5 per update toward --target-kl, within [--lr-min, --lr-max]")
    p.add_argument("--lr-min", type=float, default=1e-6)
    p.add_argument("--lr-max", type=float, default=3e-4)
    p.add_argument("--value-warmup-updates", type=int, default=0,
                   help="Fit only the critic for this many first updates, actor frozen (a fresh critic after --initialize-from)")
    p.add_argument("--std-floor", type=float, default=0,
                   help="Training-only minimum pre-tanh exploration std per dimension, in rollouts and PPO likelihoods alike")
    # Opt-in measured paddle contact (batch_physics); omitted = historical draws.
    p.add_argument("--paddle-restitution-range", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="Per-episode paddle normal restitution range, e.g. 0.40 0.65 (table contacts: 0.47-0.59)")
    p.add_argument("--paddle-tangential-range", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="Per-episode paddle tangential retention range, e.g. 0.76 0.84; omitted = frictionless")
    # Opt-in table-faithful fine-tuning (ai/recipes/table-faithful-20261110).
    # Every default below is the trainer as it was.
    p.add_argument("--sim-profile",
                   help="Train in a named table profile (airhockey/table_fidelity.py): 'table-20261029', or "
                        "'table-20261029:contact,lift,sensing' for some of its parts; per-env draws every episode")
    p.add_argument("--sim-option", action="append", default=[], metavar="KEY=JSON",
                   help="Replace one keyword of the profile, e.g. mallet_lift='{\"off_probability\": 0.1}' or "
                        "command_delay_range='[0.009, 0.019]'; null removes it. Repeatable")
    p.add_argument("--sim-profile-share", type=float, default=1.0,
                   help="Fraction of --workers whose environments use --sim-profile; the rest keep the historical sim")
    p.add_argument("--human-proxy-share", type=float, default=0,
                   help="Fraction of each worker's full-game slots whose far side is a person (airhockey/human_proxy.py), "
                        "taken from the snapshot pool's share, never a fixed-reference slot (id %% 4 == 0)")
    p.add_argument("--human-proxy-tiers", default="table",
                   help="Comma-separated tiers, e.g. table,table_plus,club,elite; one drawn per game with a new person")
    p.add_argument("--defense-strike-fraction", type=float, default=0,
                   help="Fraction of defense-drill slots where a person (--human-proxy-tiers) strikes a puck on the far half")
    p.add_argument("--defense-strike-speed", type=float, nargs=2, default=[4.0, 9.0], metavar=("LOW", "HIGH"),
                   help="Planned release speed band of those strikes, m/s")
    p.add_argument("--defense-strike-moving-fraction", type=float, default=0,
                   help="Fraction of those drills whose puck is still rolling to the person from the centre line")
    p.add_argument("--free-request-share", type=float, default=0.0,
                   help="Share of the learner's possessions with NO shot request (all-zero input): any aimed "
                        "route earns the request bonus and none is penalised. The rest keep explicit requests. "
                        "Routes chosen are logged as status['routes']")
    p.add_argument("--left-bank-request-weight", type=float, default=1.0,
                   help="Relative weight of left-bank requests under --shot-request random (right and straight are 1)")
    p.add_argument("--accel-duty-weight", type=float, default=0,
                   help="Cost per second with the realised tick-to-tick |dv/dt| above --accel-duty-threshold, scaled by |dv/dt| / --accel")
    p.add_argument("--accel-duty-threshold", type=float, default=60.0, help="m/s^2")
    p.add_argument("--reversal-weight", type=float, default=0,
                   help="Cost per velocity reversal within 100 ms with --reversal-speed on both sides")
    p.add_argument("--reversal-speed", type=float, default=1.5, help="m/s")
    p.add_argument("--far-cap-weight", type=float, default=0,
                   help="Cost per second of commanded accel cap above --far-cap-threshold while the puck is on the far half, "
                        "scaled by the excess as a fraction of the room up to --accel")
    p.add_argument("--far-cap-threshold", type=float, default=40.0, help="m/s^2")
    p.add_argument("--stagger-games", action="store_true",
                   help="Start each full-game slot at its own point of the --game-episode-seconds clock")
    # Round 2 of the same recipe (after v5a). Every default is the trainer as it was.
    p.add_argument("--dead-puck-weight", type=float, default=0,
                   help="Cost per second a slow puck has lain within reach on the own half longer than --dead-puck-grace, every slot")
    p.add_argument("--dead-puck-grace", type=float, default=1.0, help="s")
    p.add_argument("--dead-puck-exploration", type=float, nargs=2, default=[0.0, 0.0], metavar=("TIME", "EFFORT"),
                   help="Training-only pre-tanh std floors of the arrival-time and accel-cap dimensions where such a puck "
                        "has lain longer than --dead-puck-exploration-start; rollout and PPO likelihood alike")
    p.add_argument("--dead-puck-exploration-start", type=float, default=0.5, help="s")
    p.add_argument("--dead-puck-exploration-hold", type=float, default=0.0,
                   help="Tick-to-tick correlation of that noise (0 = independent): a strike is ten ticks of a short "
                        "time and a raised cap, which independent draws do not produce")
    p.add_argument("--calm-reachable-scale", type=float,
                   help="Calm-accel scale while a slow puck is within reach on the own half; omitted = --calm-own-half-scale")
    p.add_argument("--guard-weight", type=float, default=0,
                   help="Cost per tick the motion guard replaced the learner's command")
    p.add_argument("--guard-unresolved-weight", type=float, default=0,
                   help="Cost per tick the guard predicted the workspace clamp even under a full brake")
    p.add_argument("--far-cap-max-speed", type=float,
                   help="Charge --far-cap-weight only while the mallet is slower than this, m/s (the brake after a strike is free)")
    p.add_argument("--accel-effort-weight", type=float, default=0,
                   help="Cost per second of (|dv/dt|^2 - --accel-effort-threshold^2) / --accel^2, realised tick to tick")
    p.add_argument("--accel-effort-threshold", type=float, default=40.0, help="m/s^2")
    p.add_argument("--idle-speed-weight", type=float, default=0,
                   help="Cost per metre the mallet moves in full games, times the calm factor of --calm-accel-weight")
    p.add_argument("--cross-bank-drill-fraction", type=float, default=0,
                   help="Fraction of stationary drills: a resting puck in the forward strip, the opposite rail's bank "
                        "requested, the mallet hovering behind it")
    p.add_argument("--corner-far-start-fraction", type=float, default=0,
                   help="Fraction of corner drills whose mallet starts anywhere in the workspace")
    # Round 4 (2026-11-10, after a3). All opt-in; absent = the trainer as it was.
    p.add_argument("--far-cap-brake-seconds", type=float,
                   help="With --far-cap-max-speed: a fast mallet is free of the far-cap cost only within this many seconds "
                        "of its own last puck contact (the stop after a strike); the walk back to guard is charged")
    p.add_argument("--dead-puck-cap-weight", type=float, default=0,
                   help="Cost per second of the accel-cap fraction above the 5%% floor while a puck has lain within reach "
                        "longer than --dead-puck-cap-grace: a raised cap beside a puck that is not being struck")
    p.add_argument("--dead-puck-cap-grace", type=float, default=2.5, help="s on the dead-puck clock")
    p.add_argument("--reach-edge-drill-fraction", type=float, default=0,
                   help="Fraction of stationary drills with the puck at rest in the last 50 mm of forward reach "
                        "(whole width) or against a side rail forward of y 0.58")
    p.add_argument("--defense-motion-scale", type=float, default=1.0,
                   help="Multiplies the accel-duty, reversal and accel-effort charges on every tick that is not the "
                        "learner's own possession (a puck on its half under 2 m/s, or within 0.25 s of its own contact): "
                        "hard acceleration costs more when defending or idle and the same in a strike")
    p.add_argument("--edge-drill-max-load", type=float, default=None,
                   help="Start side-rail (edge) drills with every motor's load at or below this share of its limit, "
                        "so that the visit a strike takes cannot trip a drive in the drill")
    p.add_argument("--fringe-drill-max-load", type=float, default=None,
                   help="The same for every stationary drill whose puck starts at rest at the edge of the mallet's reach "
                        "(front edge, side rails, back rail, corners), whichever drill placed it")
    p.add_argument("--mirror-success-weight", type=float, default=0,
                   help="Actor loss weight on the policy's own positive-advantage actions in rail-zone states, reflected "
                        "left-right and imitated in the reflected state: carries a rail skill from the side that has it "
                        "to the side that does not, with no reference network (training only). At weight 1 it made v4.4.16 much "
                        "worse on both rails within 50M steps; do not use as built")
    p.add_argument("--mirror-success-cap", type=float, default=3.0,
                   help="Clip of the normalised advantage that weights a mirrored sample")
    p.add_argument("--incoming-motion-scale", type=float, default=1.0,
                   help="Multiplies the same three charges while a shot is incoming (the puck on the learner's half "
                        "travelling at its goal at 3 m/s or more), in place of --defense-motion-scale there: the phase "
                        "in which a moving mallet bounces pucks into its own goal on the table")
    p.add_argument("--rail-rest-drill-fraction", type=float, default=0,
                   help="Fraction of stationary drills with the puck at rest on or within 45 mm of a side rail, anywhere up "
                        "the rail, and the mallet mostly level with it just short of contact (the state v4.4.7 creeps in). "
                        "v4.4.8 trained with 0.35 and stalled MORE; do not use as built")
    p.add_argument("--back-rail-drill-fraction", type=float, default=0,
                   help="Fraction of stationary drills with a slow puck on the back rail between the corners")
    p.add_argument("--own-corner-weight", type=float, default=0,
                   help="Cost, once per entry, when a puck the learner touched goes into a back-corner pocket under 2 m/s "
                        "and comes to lie there")
    p.add_argument("--anchor-side-rail-open-y", type=float,
                   help="A puck lying in a side-rail strip forward of this y gets the teacher anchor "
                        "(--teacher-resting-weight), not the reference's (--skill-reference-rail-weight)")
    p.add_argument("--anchor-front-margin", type=float,
                   help="A puck lying further than this (m) past the mallet's forward limit gets no anchor")
    p.add_argument("--teacher-resting-end", type=float,
                   help="s on the dead-puck clock after which the teacher anchor no longer applies (default: no end)")
    # Round 7 (2026-11-26, sim2real smoothness & verified symmetry study). All opt-in.
    p.add_argument("--substep-accel-effort-weight", type=float, default=0.0,
                   help="Cost per second of max(substep_peak_accel^2 - threshold^2, 0) / --accel^2, scaled by defense/incoming scale")
    p.add_argument("--substep-accel-effort-threshold", type=float, default=40.0, help="m/s^2")
    p.add_argument("--jerk-weight", type=float, default=0.0,
                   help="Cost per second of (max(|da/dt| - threshold, 0) / 1000)^2, scaled by defense/incoming scale")
    p.add_argument("--jerk-threshold", type=float, default=200.0, help="m/s^3")
    p.add_argument("--incoming-cap-weight", type=float, default=0.0,
                   help="Cost per second of squared excess accel cap above threshold while a puck approaches (vy <= -2 m/s)")
    p.add_argument("--incoming-cap-threshold", type=float, default=35.0, help="m/s^2")
    p.add_argument("--caps-temporal-weight", type=float, default=0.0,
                   help="CAPS temporal smoothness actor loss weight on consecutive same-episode transitions (training only)")
    p.add_argument("--caps-temporal-dv-gate", type=float, default=0.6,
                   help="Skip temporal CAPS smoothing on steps where observed puck velocity jumps more than this (m/s)")
    p.add_argument("--caps-spatial-weight", type=float, default=0.0,
                   help="CAPS spatial smoothness actor loss weight under realistic camera/mallet jitter (training only)")
    p.add_argument("--caps-spatial-noise-mm", type=float, default=2.0,
                   help="Position noise std (mm) for spatial CAPS smoothing")
    p.add_argument("--mirror-verified-weight", type=float, default=0.0,
                   help="Outcome-verified mirrored self-imitation weight on cold rail-zone steps from episodes that achieved an aimed shot or edge recovery")
    p.add_argument("--mirror-verified-max-load", type=float, default=0.6,
                   help="Only apply verified mirrored self-imitation when max observed motor load is at or below this")
    # Round 8 (2026-12-10, offense hillclimb & surgical smoothness). All opt-in.
    p.add_argument("--own-motion-scale", type=float, default=1.0,
                   help="Multiplier in [0,1] on motion/substep/jerk costs during own-possession strikes (default 1.0)")
    p.add_argument("--own-reversal-scale", type=float, default=None,
                   help="Optional separate multiplier on reversal cost during own possession (default: --own-motion-scale)")
    p.add_argument("--prepared-shot-speed-max", type=float, default=6.0,
                   help="Speed (m/s) where --game-prepared-shot-weight reaches 1.0 (default 6.0)")
    p.add_argument("--prepared-shot-speed-exponent", type=float, default=1.0,
                   help="Exponent on the prepared-shot speed ramp (default 1.0)")
    p.add_argument("--prepared-shot-open-weight", type=float, default=0.0,
                   help="Extra reward on prepared aimed shots in full games scaled by lateral clearance from opponent mallet")
    p.add_argument("--prepared-shot-clean-margin", type=float, default=0.0,
                   help="Inner goal half-width (m) receiving full prepared-shot credit before tapering near the posts (0 = off)")
    p.add_argument("--caps-temporal-own-scale", type=float, default=1.0,
                   help="Relative weight in [0,1] of temporal CAPS smoothing during slow own-half possession (default 1.0)")
    p.add_argument("--mirror-free-weight", type=float, default=0.0,
                   help="Left-right verified mirrored self-imitation weight on fast aimed free-request possessions")
    p.add_argument("--incoming-cap-logit-weight", type=float, default=0.0,
                   help="Direct pre-squash penalty weight on saturated accel-cap logits during incoming shots")
    p.add_argument("--incoming-cap-logit-target", type=float, default=65.0,
                   help="Target accel cap (m/s^2) above which --incoming-cap-logit-weight penalizes incoming cap logits")
    return p


def sim_profile_options(args):
    """NeuralTrainingEnv keyword arguments of --sim-profile and --sim-option."""
    from airhockey.table_fidelity import PROFILES, profile_options
    spec, overrides = getattr(args, "sim_profile", None), getattr(args, "sim_option", None) or []
    if spec is None:
        if overrides:
            raise ValueError("--sim-option needs --sim-profile")
        return {}
    options = profile_options(spec)
    known = {key for part in PROFILES[str(spec).partition(":")[0]].values() for key in part}
    for item in overrides:
        key, separator, value = item.partition("=")
        if not separator or key not in known:
            raise ValueError(f"--sim-option takes KEY=JSON with KEY from {sorted(known)}; got {item!r}")
        value = json.loads(value)
        if value is None:
            options.pop(key, None)
        else:
            options[key] = value
    return options


def profile_workers(workers, share):
    """Which workers train in the table profile: an evenly spread share."""
    count = int(round(share * workers))
    chosen = np.zeros(workers, bool)
    if count:
        chosen[(np.arange(count) * workers) // count] = True
    return chosen


def environment_options(args, *, shot_conditioned):
    """NeuralTrainingEnv keyword arguments for parsed training arguments.

    The one place a training command becomes a curriculum. Distillation and
    any other collector reuse it with a stored command (`stored_arguments`).
    """
    from airhockey.neural_setup import workspace_bounds
    return dict(
        accel=args.accel,body_accel=getattr(args,'body_accel',None),workspace_bounds_mm=workspace_bounds(args.workspace),thermal_path=args.thermal_model,
        edge_dwell_weight=args.edge_dwell_weight,edge_dwell_band=args.edge_dwell_band,
        project_rail_contacts=args.project_rail_contacts,
        paddle_restitution_range=getattr(args, "paddle_restitution_range", None),
        paddle_tangential_range=getattr(args, "paddle_tangential_range", None),
        edge_clearance_weight=args.edge_clearance_weight,
        goals_only=args.goals_only,
        stage=args.stage,
        seed=args.seed,
        realistic=not args.ideal_sensing,
        report_sensing=args.report_sensing,
        load_weight=args.load_weight,
        load_energy_weight=args.load_energy_weight,
        load_holding_weight=args.load_holding_weight,
        load_holding_horizon=args.load_holding_horizon,
        capture_weight=args.capture_weight,
        capture_max_speed=args.capture_max_speed,
        capture_duration=args.capture_duration,
        capture_depth_margin=args.capture_depth_margin,
        slow_cushion_weight=args.slow_cushion_weight,
        slow_receiving_fraction=args.slow_receiving_fraction,
        control_speed_scale=args.control_speed_scale,
        conversion_weight=args.conversion_weight,
        capture_first=args.capture_first,
        receive_drill=args.receive_drill,
        productive_receive_drill=args.productive_receive_drill,
        shot_power_weight=args.shot_power_weight,
        shot_power_exponent=args.shot_power_exponent,
        off_target_penalty=args.off_target_penalty,
        conversion_speed_weight=args.conversion_speed_weight,
        discount=args.gamma,
        warm_start_max=args.warm_start_max,
        warm_game_start=args.warm_game_start,
        terminate_overload=args.terminate_overload,
        fixed_practice_roles=args.fixed_practice_roles,
        random_practice_opponent=args.random_practice_opponent,
        fixed_opponent_style_fraction=args.fixed_opponent_style_fraction,
        shutdown_penalty=args.shutdown_penalty,
        game_goal_weight=args.game_goal_weight,
        skill_goal_weight=args.skill_goal_weight,
        skill_concede_weight=args.skill_concede_weight,
        turnover_weight=args.turnover_weight,
        practice_selfplay_fraction=args.practice_selfplay_fraction,
        reward_scale=args.reward_scale,
        shutdown_level=args.shutdown_level,
        practice_defense_fraction=args.practice_defense_fraction,
        defense_min_speed=args.defense_min_speed,
        defense_max_speed=args.defense_max_speed,
        wide_defense=args.wide_defense,
        random_defense_start_fraction=args.random_defense_start_fraction,
        defense_clear_reward=args.defense_clear_reward,
        defense_block_only=args.defense_block_only,
        defense_followthrough_fraction=args.defense_followthrough_fraction,
        defense_windup_fraction=args.defense_windup_fraction,
        shot_speed_scale=args.shot_speed_scale,
        conversion_speed_scale=args.conversion_speed_scale,
        receiving_min_speed=args.receiving_min_speed,
        receiving_max_speed=args.receiving_max_speed,
        rushed_shot_penalty=args.rushed_shot_penalty,
        thermal_gain=args.thermal_gain,
        shot_conditioned=shot_conditioned,
        shot_request=args.shot_request,
        shot_request_weight=args.shot_request_weight,
        wrong_shot_penalty=args.wrong_shot_penalty,
        fallback_shot_scale=args.fallback_shot_scale,
        unproductive_return_penalty=args.unproductive_return_penalty,
        setup_weight=args.setup_weight,
        setup_avoid_puck=args.setup_avoid_puck,
        control_potential_weight=args.control_potential_weight,
        shot_setup_fraction=args.shot_setup_fraction,
        continuous_rallies=args.continuous_rallies,
        possession_followthrough=args.possession_followthrough,
        recovery_fraction=args.recovery_fraction,
        recovery_min_speed=args.recovery_min_speed,
        recovery_max_speed=args.recovery_max_speed,
        recovery_easy_fraction=args.recovery_easy_fraction,
        recovery_easy_arc=args.recovery_easy_arc,
        recovery_capture_bonus=args.recovery_capture_bonus,
        recovery_fallback_scale=args.recovery_fallback_scale,
        recovery_cushion_bonus=args.recovery_cushion_bonus,
        recovery_cushion_signed=args.recovery_cushion_signed,
        recovery_get_ahead_bonus=args.recovery_get_ahead_bonus,
        recovery_approach_weight=args.recovery_approach_weight,
        readiness_weight=args.readiness_weight,
        readiness_cost_weight=args.readiness_cost_weight,
        defensive_depth_weight=args.defensive_depth_weight,
        defensive_depth_target=args.defensive_depth_target,
        roam_weight=getattr(args, "roam_weight", 0.0),
        game_shaping_scale=getattr(args, "game_shaping_scale", 1.0),
        game_prepared_shot_weight=getattr(args, "game_prepared_shot_weight", 0.0),
        selfplay_lift=getattr(args, "selfplay_lift", True),
        readiness_lateral_uncertainty=args.readiness_lateral_uncertainty,
        defense_windup_lateral_speed=args.defense_windup_lateral_speed,
        defense_windup_bank_fraction=args.defense_windup_bank_fraction,
        slow_exit_penalty=args.slow_exit_penalty,
        possession_delay_weight=args.possession_delay_weight,
        calm_accel_weight=getattr(args, 'calm_accel_weight', 0.0),
        calm_speed=getattr(args, 'calm_speed', 1.5),
        calm_own_half_scale=getattr(args, 'calm_own_half_scale', 0.25),
        calm_accel_power=getattr(args, 'calm_accel_power', 2.0),
        human_proxy_share=getattr(args, 'human_proxy_share', 0.0),
        human_proxy_tiers=tuple(t for t in getattr(args, 'human_proxy_tiers', 'table').split(',') if t),
        defense_strike_fraction=getattr(args, 'defense_strike_fraction', 0.0),
        defense_strike_speed=tuple(getattr(args, 'defense_strike_speed', (4.0, 9.0))),
        defense_strike_moving_fraction=getattr(args, 'defense_strike_moving_fraction', 0.0),
        left_bank_request_weight=getattr(args, 'left_bank_request_weight', 1.0),
        free_request_share=getattr(args, 'free_request_share', 0.0),
        accel_duty_weight=getattr(args, 'accel_duty_weight', 0.0),
        accel_duty_threshold=getattr(args, 'accel_duty_threshold', 60.0),
        reversal_weight=getattr(args, 'reversal_weight', 0.0),
        reversal_speed=getattr(args, 'reversal_speed', 1.5),
        far_cap_weight=getattr(args, 'far_cap_weight', 0.0),
        far_cap_threshold=getattr(args, 'far_cap_threshold', 40.0),
        stagger_games=getattr(args, 'stagger_games', False),
        dead_puck_weight=getattr(args, 'dead_puck_weight', 0.0),
        dead_puck_grace=getattr(args, 'dead_puck_grace', 1.0),
        calm_reachable_scale=getattr(args, 'calm_reachable_scale', None),
        guard_weight=getattr(args, 'guard_weight', 0.0),
        guard_unresolved_weight=getattr(args, 'guard_unresolved_weight', 0.0),
        far_cap_max_speed=getattr(args, 'far_cap_max_speed', None),
        accel_effort_weight=getattr(args, 'accel_effort_weight', 0.0),
        accel_effort_threshold=getattr(args, 'accel_effort_threshold', 40.0),
        idle_speed_weight=getattr(args, 'idle_speed_weight', 0.0),
        cross_bank_drill_fraction=getattr(args, 'cross_bank_drill_fraction', 0.0),
        corner_far_start_fraction=getattr(args, 'corner_far_start_fraction', 0.0),
        far_cap_brake_seconds=getattr(args, 'far_cap_brake_seconds', None),
        dead_puck_cap_weight=getattr(args, 'dead_puck_cap_weight', 0.0),
        dead_puck_cap_grace=getattr(args, 'dead_puck_cap_grace', 2.5),
        reach_edge_drill_fraction=getattr(args, 'reach_edge_drill_fraction', 0.0),
        rail_rest_drill_fraction=getattr(args, 'rail_rest_drill_fraction', 0.0),
        defense_motion_scale=getattr(args, 'defense_motion_scale', 1.0),
        own_motion_scale=getattr(args, 'own_motion_scale', 1.0),
        own_reversal_scale=getattr(args, 'own_reversal_scale', None),
        incoming_motion_scale=getattr(args, 'incoming_motion_scale', 1.0),
        prepared_shot_speed_max=getattr(args, 'prepared_shot_speed_max', 6.0),
        prepared_shot_speed_exponent=getattr(args, 'prepared_shot_speed_exponent', 1.0),
        prepared_shot_open_weight=getattr(args, 'prepared_shot_open_weight', 0.0),
        prepared_shot_clean_margin=getattr(args, 'prepared_shot_clean_margin', 0.0),
        substep_accel_effort_weight=getattr(args, 'substep_accel_effort_weight', 0.0),
        substep_accel_effort_threshold=getattr(args, 'substep_accel_effort_threshold', 40.0),
        jerk_weight=getattr(args, 'jerk_weight', 0.0),
        jerk_threshold=getattr(args, 'jerk_threshold', 200.0),
        incoming_cap_weight=getattr(args, 'incoming_cap_weight', 0.0),
        incoming_cap_threshold=getattr(args, 'incoming_cap_threshold', 35.0),
        edge_drill_max_load=getattr(args, 'edge_drill_max_load', None),
        fringe_drill_max_load=getattr(args, 'fringe_drill_max_load', None),
        back_rail_drill_fraction=getattr(args, 'back_rail_drill_fraction', 0.0),
        own_corner_weight=getattr(args, 'own_corner_weight', 0.0),
        anchor_side_rail_open_y=getattr(args, 'anchor_side_rail_open_y', None),
        anchor_front_margin=getattr(args, 'anchor_front_margin', None),
        game_episode_seconds=args.game_episode_seconds,
        stationary_failure_penalty=args.stationary_failure_penalty,
        stationary_rest_fraction=args.stationary_rest_fraction,
        edge_drill_fraction=args.edge_drill_fraction,
        corner_drill_fraction=args.corner_drill_fraction,
        edge_recovery_weight=args.edge_recovery_weight,
        edge_approach_weight=args.edge_approach_weight,
        stationary_replay=args.stationary_replay,
        stationary_replay_fraction=args.stationary_replay_fraction,
        correlated_warm_fraction=args.correlated_warm_fraction,
        cold_practice_fraction=args.cold_practice_fraction,
        cold_game_start_fraction=args.cold_game_start_fraction,
        game_fraction=args.game_fraction,
    )


def stored_arguments(path):
    """The arguments of a recorded training command, parsed by this program.

    `path` is a run.json (its `args`) or a recipe.json (its `argv`). Flags
    added after that run take their defaults here, which keep the behaviour
    from before they existed. Path-valued flags come back as Paths.
    """
    record = json.loads(Path(path).read_text())
    parser = build_parser()
    if 'argv' in record:
        argv = [str(a) for a in record['argv']]
        script = next(i for i, a in enumerate(argv) if Path(a).name == Path(__file__).name)
        return parser.parse_args(argv[script + 1:])
    stored = record['args']
    args = parser.parse_args(['--run-name', str(stored['run_name'])])
    types = {action.dest: action.type for action in parser._actions}
    for key, value in stored.items():
        if types.get(key) is Path and value is not None:
            value = [Path(v) for v in value] if isinstance(value, list) else Path(value)
        setattr(args, key, value)
    return args


def main():
    global ACTIVE_RUN, ACTIVE_SAVE, ACTIVE_ENV
    p = build_parser()
    args = p.parse_args()
    if not np.isfinite(args.accel) or not 0<args.accel<=120:p.error('accel must be within (0,120] m/s²')
    if args.body_accel is not None and not 5<args.body_accel<=args.accel:p.error('--body-accel must be above 5 m/s² and no higher than --accel')
    from airhockey.neural_setup import workspace_bounds
    run_bounds=workspace_bounds(args.workspace)
    args.thermal_model=args.thermal_model.resolve()
    from airhockey.neural_setup import checkpoint_environment
    from airhockey.neural_coordinates import CoordinateReference,action_coordinates,observation_coordinates
    coordinate_options=dict(accel=args.accel,workspace_bounds_mm=run_bounds)
    if args.resume and args.initialize_from:
        p.error('choose --resume or --initialize-from')
    if args.goals_only:
        if (args.receive_drill or args.productive_receive_drill or args.possession_followthrough or
                args.terminate_overload or args.skill_reference or args.skill_replay or
                args.skill_reference_weight or args.skill_replay_weight or args.defense_request_consistency or
                args.opponent_checkpoint or args.opponent_reference or
                args.teacher_weight or args.teacher_weight_final or args.teacher_opponent_fraction or
                args.human_proxy_share or args.defense_strike_fraction):
            p.error('--goals-only excludes auxiliary drills/losses, overload terminations and fixed external opponents')
        args.stage, args.game_fraction, args.continuous_rallies = 5, 1., True
    if not np.isfinite(args.recovery_persistent_bias) or not 0 <= args.recovery_persistent_bias <= 3:
        p.error("persistent recovery bias must be finite and in [0,3]")
    if not 1 <= args.recovery_bias_block_steps <= 50:
        p.error("recovery bias blocks must contain 1–50 decisions")
    if not np.isfinite(args.recovery_exploration) or not 0 <= args.recovery_exploration <= 1.5:
        p.error("recovery exploration must be finite and in [0,1.5]")
    if not np.isfinite(args.recovery_exploration_seconds) or not 0 <= args.recovery_exploration_seconds <= 4:
        p.error("recovery exploration window must be finite and in [0,4] seconds")
    if not np.isfinite(args.hot_effort_exploration) or not 0 <= args.hot_effort_exploration <= 3:
        p.error("hot effort exploration must be finite and in [0,3]")
    if args.report_sensing and args.ideal_sensing:
        p.error("--report-sensing and --ideal-sensing are mutually exclusive")
    if not np.isfinite(args.target_kl) or args.target_kl <= 0:
        p.error("--target-kl must be positive and finite")
    if not np.isfinite(args.defense_request_consistency) or args.defense_request_consistency < 0:
        p.error("--defense-request-consistency must be finite and nonnegative")
    if not np.isfinite(args.skill_reference_weight) or args.skill_reference_weight < 0 or (args.skill_reference_weight and args.skill_reference is None):
        p.error("skill reference needs a checkpoint and a finite nonnegative weight")
    if args.skill_reference_max_load is not None and (not np.isfinite(args.skill_reference_max_load) or not 0 < args.skill_reference_max_load <= 1):
        p.error("skill reference maximum load must be within (0,1]")
    if not np.isfinite(args.skill_replay_weight) or args.skill_replay_weight < 0 or (args.skill_replay_weight and args.skill_replay is None):
        p.error("skill replay needs a dataset and a finite nonnegative weight")
    if not np.isfinite(args.edge_persistent_bias) or args.edge_persistent_bias < 0:
        p.error("edge persistent bias must be finite and nonnegative")
    if args.edge_persistent_bias and args.recovery_persistent_bias:
        p.error("choose edge or outgoing-recovery persistent exploration for this run")
    if args.teacher_weight_final is None:
        args.teacher_weight_final = args.teacher_weight
    if (not np.isfinite([args.teacher_weight, args.teacher_weight_final]).all()
            or min(args.teacher_weight, args.teacher_weight_final) < 0):
        p.error("teacher weights must be finite and nonnegative")
    if args.teacher_anneal_steps < 0 or (args.teacher_weight_final != args.teacher_weight and not args.teacher_anneal_steps):
        p.error("--teacher-weight-final needs a positive --teacher-anneal-steps")
    if not np.isfinite(args.teacher_opponent_fraction) or not 0 <= args.teacher_opponent_fraction <= 1:
        p.error("--teacher-opponent-fraction must be in [0,1]")
    if args.teacher is None and (args.teacher_weight or args.teacher_weight_final or args.teacher_opponent_fraction
                                 or args.teacher_mask != "all" or args.teacher_anneal_steps):
        p.error("teacher options need --teacher")
    for name in ("teacher_resting_weight", "teacher_resting_start", "skill_reference_rail_weight"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            p.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if not np.isfinite([args.mirror_success_weight, args.mirror_success_cap]).all() or args.mirror_success_weight < 0 \
            or args.mirror_success_cap <= 0:
        p.error("--mirror-success-weight must be finite and nonnegative, --mirror-success-cap positive")
    for name in ("caps_temporal_weight", "caps_temporal_dv_gate", "caps_spatial_weight",
                 "caps_spatial_noise_mm", "mirror_verified_weight"):
        if not np.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            p.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if not np.isfinite(args.mirror_verified_max_load) or not 0 < args.mirror_verified_max_load <= 1:
        p.error("--mirror-verified-max-load must be in (0,1]")
    if args.teacher_resting_weight and args.teacher is None:
        p.error("--teacher-resting-weight needs --teacher")
    if args.skill_reference_rail_weight and args.skill_reference is None:
        p.error("--skill-reference-rail-weight needs --skill-reference")
    if args.teacher_resting_dims != "all" and not args.teacher_resting_weight:
        p.error("--teacher-resting-dims needs --teacher-resting-weight")
    if args.teacher_resting_end is not None and (not args.teacher_resting_weight
                                                 or not args.teacher_resting_end > args.teacher_resting_start):
        p.error("--teacher-resting-end needs --teacher-resting-weight and must be after --teacher-resting-start")
    if args.far_cap_brake_seconds is not None and args.far_cap_max_speed is None:
        p.error("--far-cap-brake-seconds needs --far-cap-max-speed")
    if args.anchor_kl_exempt and not (args.teacher_resting_weight or args.skill_reference_rail_weight):
        p.error("--anchor-kl-exempt needs an anchor weight")
    if args.teacher_opponent_fraction and args.stage < 3:
        p.error("--teacher-opponent-fraction needs full games with external opponents (stage >= 3)")
    if args.actor_steps_min < 0 or args.value_warmup_updates < 0:
        p.error("--actor-steps-min and --value-warmup-updates must be nonnegative")
    if not np.isfinite(args.std_floor) or not 0 <= args.std_floor <= 1.5:
        p.error("--std-floor must be finite and in [0,1.5]")
    if (not np.isfinite(args.dead_puck_exploration).all() or min(args.dead_puck_exploration) < 0
            or max(args.dead_puck_exploration) > 3 or not 0 <= args.dead_puck_exploration_hold < 1
            or not np.isfinite(args.dead_puck_exploration_start) or args.dead_puck_exploration_start < 0):
        p.error("--dead-puck-exploration takes two stds in [0,3], a start in seconds and a hold in [0,1)")
    if args.adaptive_lr and not (np.isfinite([args.lr_min, args.lr_max]).all()
                                 and 0 < args.lr_min <= args.lr <= args.lr_max):
        p.error("--adaptive-lr needs 0 < --lr-min <= --lr <= --lr-max")
    try:
        fidelity = sim_profile_options(args)
    except ValueError as error:
        p.error(str(error))
    if not np.isfinite(args.sim_profile_share) or not 0 < args.sim_profile_share <= 1:
        p.error("--sim-profile-share must be in (0,1]")
    with_profile = profile_workers(args.workers, args.sim_profile_share) if fidelity else np.zeros(args.workers, bool)
    if fidelity and args.sim_profile_share < 1 and (args.workers < 2 or not with_profile.any()):
        p.error("--sim-profile-share below 1 is a share of --workers: it needs at least two, and one with the profile")
    if fidelity and "paddle_tangential_range" in fidelity and args.paddle_tangential_range is not None:
        p.error("--paddle-tangential-range and the profile's contact part both set the tangential retention")
    if not np.isfinite(args.human_proxy_share) or not 0 <= args.human_proxy_share <= 1:
        p.error("--human-proxy-share must be in [0,1]")
    if args.human_proxy_share and (args.stage < 3 or (args.n_envs // args.workers) % 4):
        p.error("--human-proxy-share needs full games (stage >= 3) and a multiple of four environments per worker")
    if args.human_proxy_share or args.defense_strike_fraction:
        from airhockey.human_proxy import TIERS
        tiers = [tier for tier in args.human_proxy_tiers.split(",") if tier]
        if not tiers or set(tiers) - set(TIERS):
            p.error(f"--human-proxy-tiers takes a comma-separated list from {sorted(TIERS)}")
    torch.set_num_threads(args.torch_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run = ROOT / "runs" / args.run_name
    run.mkdir(parents=True, exist_ok=False)
    ACTIVE_RUN = run
    initialization = args.resume or args.initialize_from
    state = torch.load(initialization, map_location=device, weights_only=False) if initialization else None
    # --initialize-from takes actor weights only: production files carry no
    # optimizer, distilled ones may carry another algorithm label and omit
    # training-only heads. Architecture fields fall back to the weights.
    initial_model, architecture = initialization_model(state) if args.initialize_from else (None, state)
    if args.width is None:
        args.width = architecture["width"] if state else 256
    if args.history is None:
        args.history = architecture.get("history", 1) if state else 1
    if args.freeze_base_width is None:
        args.freeze_base_width = state.get("args", {}).get("freeze_base_width", 0) if state and args.resume else 0
    if not 0 <= args.freeze_base_width < args.width:
        raise ValueError("frozen base width must be zero or smaller than model width")
    if args.shot_conditioned is None:
        args.shot_conditioned = architecture.get("shot_conditioned", False) if state else False
    net = NeuralPlayer(args.width, history=args.history, shot_conditioned=args.shot_conditioned,
                       history_deltas=args.history_deltas).to(device)
    if not np.isfinite(args.std_scale) or args.std_scale <= 0:
        raise ValueError("std-scale must be positive and finite")
    total = 0
    upgraded = False
    saved_optimizer = None
    if initialization:
        fresh_value = copy.deepcopy(net.value_trunk.state_dict()) if args.initialize_from else None
        fresh_head = copy.deepcopy(net.critic.state_dict()) if args.initialize_from else None
        upgraded = net.load_weights(complete_initialization(initial_model, net.state_dict())
                                    if args.initialize_from else state["model"])
        if args.initialize_from:
            net.value_trunk.load_state_dict(fresh_value)
            net.critic.load_state_dict(fresh_head)
        elif not upgraded:
            saved_optimizer = state["optimizer"]
        total = state["step"] if args.resume else 0
    args.history_deltas = net.history_deltas
    actor_lr = args.lr
    # Continue an adaptive run at its adapted rate. Every checkpoint saves
    # actor_lr, but a fixed-rate run's value is just its --lr, not controller
    # state: resuming one with --adaptive-lr starts from this run's --lr.
    if (args.adaptive_lr and args.resume and state.get("actor_lr")
            and state.get("args", {}).get("adaptive_lr")):
        actor_lr = min(max(float(state["actor_lr"]), args.lr_min), args.lr_max)
    optimizer = make_optimizer(net, actor_lr, args.value_lr or args.lr, saved_optimizer)
    from airhockey.neural_player import ActorPrefixFreeze
    skill_reference = None
    if args.skill_reference is not None:
        reference_state = torch.load(args.skill_reference, map_location=device, weights_only=False)
        skill_reference = NeuralPlayer(reference_state['width'], history=reference_state.get('history', 1), shot_conditioned=reference_state.get('shot_conditioned', False)).to(device).eval()
        if skill_reference.obs_dim != net.obs_dim:
            raise ValueError("skill reference must use the same observation layout")
        skill_reference.load_weights(reference_state['model'])
        skill_reference.requires_grad_(False)
        skill_reference=CoordinateReference(skill_reference,checkpoint_environment(args.skill_reference,reference_state),coordinate_options)
    skill_replay = None
    if args.skill_replay is not None:
        with np.load(args.skill_replay) as replay:
            rx, ry = replay['observation'], replay['action']
            replay_options=json.loads(str(replay['environment_options'])) if 'environment_options' in replay else dict(accel=60,workspace_bounds_mm=None)
            rx=observation_coordinates(rx,replay_options,coordinate_options,args.history)
            ry=action_coordinates(ry,replay_options,coordinate_options)
            if rx.ndim != 2 or rx.shape[1] != net.obs_dim or ry.shape != (len(rx), 6) or not len(rx) or not np.isfinite(rx).all() or not np.isfinite(ry).all():
                raise ValueError("invalid neural skill replay")
            skill_replay = (torch.as_tensor(rx, dtype=torch.float32, device=device), torch.as_tensor(ry, dtype=torch.float32, device=device))
    with torch.no_grad():
        net.log_std.add_(np.log(args.std_scale))
    actor_prefix = ActorPrefixFreeze(net, args.freeze_base_width) if args.freeze_base_width else None
    opponent = copy.deepcopy(net).eval()
    opponents = deque([opponent], maxlen=args.opponent_pool_size)
    if args.resume and state.get("opponent_pool"):
        opponents.clear()
        for weights in state["opponent_pool"][-args.opponent_pool_size :]:
            saved_rival = NeuralPlayer(args.width, history=args.history, shot_conditioned=args.shot_conditioned).to(device).eval()
            saved_rival.load_weights(weights)
            opponents.append(saved_rival)
        opponent = opponents[-1]
    reference_paths = (
        [str(args.opponent_checkpoint)] if args.opponent_checkpoint else []
    ) + args.opponent_reference
    references = []
    for path in reference_paths:
        reference_state = torch.load(path, map_location=device, weights_only=False)
        rival = NeuralPlayer(reference_state["width"], history=reference_state.get("history", 1), shot_conditioned=reference_state.get("shot_conditioned", False)).to(device).eval()
        rival.load_weights(reference_state["model"])
        rival=CoordinateReference(rival,checkpoint_environment(path,reference_state),coordinate_options)
        references.append(rival)
    reference = references[0] if references else None
    # Separate instances for the learner's regression targets and the far
    # side, so neither call's per-sample modes or state reach the other.
    teacher = load_teacher(args.teacher, coordinate_options, ROOT) if args.teacher else None
    teacher_opponent = (load_teacher(args.teacher, coordinate_options, ROOT)
                        if args.teacher_opponent_fraction else None)
    teacher_anneal_origin = (state.get("teacher_anneal_origin", state["step"])
                             if args.resume and teacher is not None else 0)
    options = environment_options(
        args, shot_conditioned=args.shot_conditioned or any(r.shot_conditioned for r in references)
        or teacher is not None)
    if args.workers > 1:
        from airhockey.neural_vector import ParallelNeuralEnv

        # Workers reset finished environments right after the step that ended
        # them: identical streams, one pipe round trip per step instead of two.
        env = ParallelNeuralEnv(
            args.n_envs, args.workers, auto_reset=True, **options,
            **(dict(worker_options=[fidelity if chosen else {} for chosen in with_profile]) if fidelity else {}))
    else:
        # The profile replaces keywords the options already carry (contact).
        env = NeuralTrainingEnv(args.n_envs, **{**options, **fidelity})
    ACTIVE_ENV = env
    own_history = PhysicalHistory(max(args.history, teacher.history if teacher else 1))
    opponent_history = PhysicalHistory(max([args.history, *[r.history for r in references],
                                            *([teacher_opponent.history] if teacher_opponent else [])]))
    own_history.reset(env.reset(seed=args.seed))
    obs = own_history.for_policy(net)
    opponent_history.reset(env.opponent_obs())
    game_slots = np.asarray(env.critic_context())[:, 3] > .5
    reserved_slots = reference_slots(args.n_envs, references)
    proxy_slots = None
    if args.human_proxy_share:
        from airhockey.training_proxies import human_proxy_slots
        # The rule each worker's environment applied to its own slots.
        count = args.n_envs // args.workers
        proxy_slots = np.concatenate([human_proxy_slots(count, int(games.sum()), args.human_proxy_share)
                                      for games in game_slots.reshape(args.workers, count)])
        if not proxy_slots.any():
            raise ValueError("no full-game slot for a human proxy; check --game-fraction and --human-proxy-share")
    teacher_slots = None
    if teacher_opponent is not None:
        teacher_slots = teacher_opponent_slots(
            game_slots, args.teacher_opponent_fraction,
            reserved_slots if proxy_slots is None else reserved_slots | proxy_slots)
        if not teacher_slots.any():
            raise ValueError("no full-game slot for the teacher opponent; check --game-fraction")
    # Game outcomes by far-side player, cumulative over the run.
    score_classes = dict(pool=game_slots & ~reserved_slots, reference=game_slots & reserved_slots)
    if teacher_slots is not None:
        score_classes["teacher"] = teacher_slots
        score_classes["pool"] = score_classes["pool"] & ~teacher_slots
    if proxy_slots is not None:
        score_classes["human_proxy"] = proxy_slots
        score_classes["pool"] = score_classes["pool"] & ~proxy_slots
    game_scores = {name: dict(goals=0, conceded=0, seconds=0.) for name, rows in score_classes.items() if rows.any()}
    people_rows = proxy_slots if proxy_slots is not None else np.zeros(args.n_envs, bool)
    # The actor's own input equals the teacher's when the layouts agree.
    teacher_shares_obs = (teacher is not None and teacher.history == net.history
                          and teacher.shot_conditioned == net.shot_conditioned)
    meta = dict(
        algorithm="neural_ppo_v1",
        action_mode="arrival",
        obs_dim=net.obs_dim,
        physical_history_frames=args.history,
        shot_conditioned=args.shot_conditioned,
        device=str(device),
        critic_context_dim=net.critic_context_dim,
        critic_inputs="physical observations plus training-only exercise, time and possession flags",
        action_dim=6,
        controller=None,
        deployment_ready=False,
        simulation_only=True,
        initialization="random" if not initialization else str(initialization),
        reward_mode="goals_only: +1 scored, -1 conceded; no other reward" if args.goals_only else "shaped",
        critic_initialization="fresh" if args.initialize_from else "checkpoint" if args.resume else "fresh",
        exploration="learned state-dependent variance with optional training-only recovery/quiet-state floors; deterministic inference",
        optimizer_transfer="fresh for new training heads"
        if upgraded
        else "restored"
        if args.resume
        else "fresh",
        physical_limits=dict(speed_m_s=12, acceleration_m_s2=args.accel,
                             **({'body_acceleration_m_s2': args.body_accel} if args.body_accel and args.body_accel < args.accel else {})),
        workspace_bounds_mm=run_bounds,
        args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        training_opponents="pool of neural policy snapshots"
        if args.stage >= 3
        else "stationary practice paddles",
        fixed_reference_checkpoints=reference_paths,
        policy_inputs="physical state, previous commands, load estimates; no task/phase labels"
        + ("; current possession request [left bank, right bank, straight]" if args.shot_conditioned else "; no shot request"),
        source_hashes={},
        skill_replay_sha256=hashlib.sha256(args.skill_replay.read_bytes()).hexdigest() if args.skill_replay else None,
        stationary_replay_sha256=hashlib.sha256(args.stationary_replay.read_bytes()).hexdigest() if args.stationary_replay else None,
    )
    if args.evaluation_dir is not None:
        meta['evaluation_dir'] = str(args.evaluation_dir)
    if args.initialize_from:
        meta["initialization_algorithm"] = state.get("algorithm")
    if teacher is not None:
        meta["teacher"] = dict(
            teacher.describe(), training_only=True, runtime_controller=False,
            weight=args.teacher_weight, weight_final=args.teacher_weight_final,
            anneal_steps=args.teacher_anneal_steps, anneal_origin_step=teacher_anneal_origin,
            mask=args.teacher_mask,
            targets="every learner observation: tanh(actor mean) regressed toward the deterministic teacher action",
            opponent_fraction=args.teacher_opponent_fraction,
            opponent_slots=int(teacher_slots.sum()) if teacher_slots is not None else 0,
            game_slots=int(game_slots.sum()),
            opponent_slot_rule="evenly spread over full-game slots with id % 4 != 0; id % 4 == 0 stays with fixed references",
        )
    if args.teacher_resting_weight or args.skill_reference_rail_weight:
        meta["anchors"] = dict(
            training_only=True, runtime_controller=False, space=args.anchor_space, kl_exempt=args.anchor_kl_exempt,
            teacher_resting=dict(weight=args.teacher_resting_weight, start_s=args.teacher_resting_start,
                                 dims=args.teacher_resting_dims,
                                 **({} if args.teacher_resting_end is None else dict(end_s=args.teacher_resting_end)),
                                 **({} if args.anchor_side_rail_open_y is None
                                    else dict(side_rail_open_y=args.anchor_side_rail_open_y)),
                                 **({} if args.anchor_front_margin is None else dict(front_margin=args.anchor_front_margin)),
                                 states="dead-puck clock past start, puck outside the rail strip, not a corner/edge "
                                        "drill slot, teacher attacking; labelled on the learner's own rollout states"),
            reference_rail=dict(weight=args.skill_reference_rail_weight,
                                reference=str(args.skill_reference) if args.skill_reference else None,
                                states="corner/edge drill slots and pucks lying in the rail strip"))
    if fidelity:
        meta["sim_profile"] = dict(spec=args.sim_profile, options=fidelity, share=args.sim_profile_share,
                                   workers=with_profile.tolist() if args.workers > 1 else [True])
    if proxy_slots is not None or args.defense_strike_fraction:
        meta["human_proxy"] = dict(
            training_only=True, runtime_controller=False, tiers=args.human_proxy_tiers.split(","),
            game_share=args.human_proxy_share, game_slots=int(proxy_slots.sum()) if proxy_slots is not None else 0,
            slot_rule="evenly spread over each worker's full-game slots with id % 4 != 0; a tier and a new person per game",
            defense_strike_fraction=args.defense_strike_fraction, defense_strike_speed=list(args.defense_strike_speed),
            defense_strike_moving_fraction=args.defense_strike_moving_fraction)
    meta["optimization"] = dict(
        actor_steps_min=args.actor_steps_min, adaptive_lr=args.adaptive_lr,
        lr_bounds=[args.lr_min, args.lr_max] if args.adaptive_lr else None,
        value_warmup_updates=args.value_warmup_updates, std_floor=args.std_floor or None,
        clip=0.2)
    meta["thermal_model"] = json.loads(args.thermal_model.read_text())
    for path in [
        Path(__file__).absolute(),
        ROOT / "ai/airhockey/neural_player.py",
        ROOT / "ai/airhockey/neural_observation.py",
        ROOT / "ai/airhockey/report_sensing.py",
        ROOT / "ai/airhockey/deploy.py",
        ROOT / "ai/airhockey/heuristics.py",
        ROOT / "ai/airhockey/neural_training.py",
        ROOT / "ai/airhockey/neural_possession.py",
        ROOT / "ai/airhockey/arrival.py",
        ROOT / "ai/airhockey/arrival_env.py",
        ROOT / "ai/airhockey/motion_guard.py",
        ROOT / "ai/airhockey/batch_env.py",
        ROOT / "ai/airhockey/batch_physics.py",
        ROOT / "ai/airhockey/neural_vector.py",
        ROOT / "ai/airhockey/neural_finetune.py",
        ROOT / "ai/airhockey/neural_smoothness.py",
        ROOT / "ai/airhockey/neural_symmetry.py",
        *([ROOT / "ai/airhockey/table_fidelity.py"] if fidelity else []),
        *([ROOT / "ai/airhockey/training_proxies.py", ROOT / "ai/airhockey/human_proxy.py"]
          if proxy_slots is not None or args.defense_strike_fraction else []),
        *([ROOT / "ai/airhockey/expert_player.py", ROOT / "ai/airhockey/puck_prediction.py"]
          if teacher is not None else []),
        ROOT / "ai/airhockey/on_policy.py",
        ROOT / "ai/airhockey/policy_benchmark.py",
        ROOT / "ai/airhockey/shot_flight.py",
        ROOT / "ai/airhockey/rewards.py",
        ROOT / "ai/airhockey/thermal.py",
        ROOT / "ai/airhockey/dynamics.py",
        ROOT / "ai/airhockey/motion.py",
        ROOT / "ai/airhockey/physics.py",
        ROOT / "ai/airhockey/perception.py",
        args.thermal_model,
        ROOT / 'ai/airhockey/neural_setup.py',
        ROOT / 'ai/airhockey/neural_coordinates.py',
        ROOT / "shared/cdpr_geometry.py",
        ROOT / "fw/include/motion_profile.h",
        ROOT / "fw/host/motion_batch.cpp",
        ROOT / "fw/host/motion_limits.cpp",
        ROOT / "fw/host/Makefile",
    ]:
        dst = run / "source" / path.name
        dst.parent.mkdir(exist_ok=True)
        dst.write_bytes(path.read_bytes())
        meta["source_hashes"][str(path.relative_to(ROOT))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    write_json(run / "run.json", meta)
    stopped = False

    def stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    history = deque(maxlen=2000)
    kind_history = [deque(maxlen=500) for _ in range(4)]
    ep_reward = np.zeros(args.n_envs)
    ep_goals = np.zeros(args.n_envs)
    ep_conceded = np.zeros(args.n_envs)
    ep_seconds = np.zeros(args.n_envs)
    started = time.monotonic()
    initial = total
    next_save = total + args.save_every
    update = 0
    shape = (args.rollout, args.n_envs)
    observations = torch.empty((*shape, net.obs_dim), device=device)
    critic_contexts = torch.empty((*shape, net.critic_context_dim), device=device)
    raw_actions = torch.empty((*shape, 6), device=device)
    persistent_bias = (RecoveryExplorationBias(
        args.n_envs, args.edge_persistent_bias or args.recovery_persistent_bias, args.recovery_bias_block_steps,
        device=device, load_aware=args.recovery_exploration_load_aware,
        mode="edge" if args.edge_persistent_bias else "recovery",
        workspace=workspace_in_sim(bounds_mm=run_bounds))
        if (args.recovery_persistent_bias or args.edge_persistent_bias) else None)
    exploration_biases = torch.empty_like(raw_actions) if persistent_bias else None
    contacted = np.zeros(args.n_envs, dtype=bool)
    # Where a puck has lain within reach (the env's clock): stored with the
    # rollout so PPO scores each action under the std it was drawn with.
    dead_explore = any(args.dead_puck_exploration)
    dwelling = torch.zeros(args.n_envs, dtype=torch.bool, device=device)
    dwell_masks = torch.zeros(shape, dtype=torch.bool, device=device) if dead_explore else None
    held_noise = torch.zeros((args.n_envs, 2), device=device)
    # Imitation anchors: the environment's zone and dead-puck clock for the
    # state each action was chosen in (reported with the step before it).
    anchored = bool(args.teacher_resting_weight or args.skill_reference_rail_weight
                    or getattr(args, "mirror_success_weight", 0)
                    or getattr(args, "mirror_verified_weight", 0))
    anchor_zone = torch.zeros(args.n_envs, dtype=torch.int8, device=device)
    anchor_clock = torch.zeros(args.n_envs, device=device)
    anchor_zones = torch.zeros(shape, dtype=torch.int8, device=device) if anchored else None
    anchor_clocks = torch.zeros(shape, device=device) if anchored else None
    anchor_slots = torch.zeros(shape, dtype=torch.int8, device=device) if anchored else None
    step_successes = (torch.zeros(shape, dtype=torch.bool, device=device)
                      if getattr(args, "mirror_verified_weight", 0) else None)
    free_shot_successes = (torch.zeros(shape, dtype=torch.bool, device=device)
                           if getattr(args, "mirror_free_weight", 0) else None)
    old_logp, values, rewards, next_values = [
        torch.empty(shape, device=device) for _ in range(4)
    ]
    terminals, dones = [
        torch.empty(shape, device=device, dtype=torch.bool) for _ in range(2)
    ]
    if teacher is not None:
        teacher_actions = torch.empty((*shape, 6), device=device)
        teacher_modes = torch.full(shape, -1, device=device, dtype=torch.int8)
        rollout_means = torch.empty((*shape, 6), device=device)  # tanh(actor mean) as collected
    # Own stream for the per-update diagnostic sample (final KL, teacher MSE).
    diagnostic_generator = torch.Generator().manual_seed(args.seed)

    def save(name):
        state = dict(
            model=net.state_dict(),
            optimizer=optimizer.state_dict(),
            opponent=opponent.state_dict(),
            opponent_pool=[r.state_dict() for r in opponents],
            reference=reference.state_dict() if reference is not None else None,
            references=[r.state_dict() for r in references],
            step=total,
            width=args.width,
            history=args.history,
            shot_conditioned=args.shot_conditioned,
            stage=args.stage,
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if device.type == "cuda" else None,
            args=meta["args"],
            actor_lr=optimizer.param_groups[0]["lr"],
        )
        if teacher is not None:
            state["teacher_anneal_origin"] = teacher_anneal_origin
        temp = run / (name + ".tmp")
        torch.save(state, temp)
        temp.replace(run / name)

    ACTIVE_SAVE = save
    save("agent_initial.pt")
    while (
        total - initial < args.steps
        and not stopped
        and not (run / "STOP").exists()
        and time.monotonic() - started < args.minutes * 60
    ):
        rollout_start = time.monotonic()
        motion = np.zeros(len(MOTION_COLUMNS))
        route_events = np.zeros((2, 4, 3))
        motion_by_kind = np.zeros((5, len(MOTION_COLUMNS)))
        slot_steps = np.zeros(5)
        lifts = np.zeros(2)
        for t in range(args.rollout):
            if not np.isfinite(obs).all():
                np.savez_compressed(run / "nonfinite_observation.npz", observation=obs)
                raise FloatingPointError(
                    "Non-finite simulator observation; diagnostic saved"
                )
            x = torch.as_tensor(obs, device=device)
            context = torch.as_tensor(env.critic_context(), device=device)
            with torch.no_grad():
                mu, val, scale = net.distribution(x, context)
                practice = context[:, 3] < .5 if args.practice_only_exploration else None
                recovery_mask = recovery_exploration_window(context, args.recovery_exploration_seconds, practice)
                scale = recovery_exploration_scale(x, scale, args.recovery_exploration, args.recovery_exploration_load_aware, args.quiet_exploration, mean=mu, timing=args.recovery_explore_timing, practice_mask=recovery_mask)
                scale = thermal_effort_exploration_scale(x, scale, args.hot_effort_exploration, practice_mask=practice)
                if dead_explore:
                    dwell_masks[t] = dwelling
                    scale = dead_puck_exploration_scale(scale, dwelling, *args.dead_puck_exploration)
                if anchored:
                    anchor_zones[t], anchor_clocks[t] = anchor_zone, anchor_clock
                scale = std_floor(scale, args.std_floor)
                sampling_mean = mu
                if persistent_bias is not None:
                    bias = persistent_bias.sample(x, context, torch.as_tensor(contacted, device=device))
                    exploration_biases[t] = bias
                    sampling_mean = mu + bias
                noise = torch.randn_like(mu)
                if dead_explore and args.dead_puck_exploration_hold:
                    # Unit-variance AR(1) on the time and cap dimensions while
                    # the puck lies there; each draw's marginal is the
                    # Gaussian PPO scores it under.
                    hold = args.dead_puck_exploration_hold
                    held_noise = torch.where(dwelling[:, None], hold * held_noise + (1 - hold ** 2) ** .5 * noise[:, 4:],
                                             noise[:, 4:])
                    noise = torch.cat((noise[:, :4], held_noise), dim=-1)
                raw = sampling_mean + scale.exp() * noise
                lp = log_probability(raw, sampling_mean, scale)
            if (
                not torch.isfinite(raw).all()
                or not torch.isfinite(val).all()
                or not torch.isfinite(lp).all()
            ):
                np.savez_compressed(
                    run / "nonfinite_policy.npz",
                    observation=obs,
                    mean=mu.cpu().numpy(),
                    log_std=scale.cpu().numpy(),
                )
                raise FloatingPointError(
                    "Non-finite policy/value output; diagnostic saved"
                )
            observations[t], raw_actions[t], values[t], old_logp[t] = x, raw, val, lp
            critic_contexts[t] = context
            if teacher is not None:
                rollout_means[t] = mu.tanh()
            if args.stage >= 3:
                opponent_obs = opponent_history.get()
                if not np.isfinite(opponent_obs).all():
                    np.savez_compressed(
                        run / "nonfinite_opponent_observation.npz",
                        own_observation=obs,
                        opponent_observation=opponent_obs,
                    )
                    raise FloatingPointError(
                        "Non-finite opponent observation; diagnostic saved"
                    )
                # One history view per (frames, request) layout, not per rival:
                # at thousands of environments each view is megabytes.
                views = {(opponent_history.frames, opponent_history.request is not None): opponent_obs}

                def view(rival):
                    key = (rival.history, bool(rival.shot_conditioned))
                    if key not in views:
                        views[key] = opponent_history.for_policy(rival)
                    return views[key]

                opponent_action = np.empty((args.n_envs, 6), np.float32)
                groups = np.arange(args.n_envs) % len(opponents)
                for j, rival in enumerate(opponents):
                    mask = groups == j
                    if teacher_slots is not None:
                        mask &= ~teacher_slots
                        if not mask.any():
                            continue
                    opponent_action[mask] = rival.act(
                        view(rival)[mask], stochastic=args.stochastic_opponents
                    )
                for j, fixed_rival in enumerate(references):
                    ids = np.arange(args.n_envs)
                    mask = (ids % 4 == 0) & ((ids // 4) % len(references) == j)
                    if mask.any():
                        opponent_action[mask] = fixed_rival.act(view(fixed_rival)[mask])
                if teacher_slots is not None:
                    # Deterministic, from the same far-side history view.
                    opponent_action[teacher_slots] = teacher_opponent.act(view(teacher_opponent)[teacher_slots])
                if not np.isfinite(opponent_action).all():
                    np.savez_compressed(
                        run / "nonfinite_opponent_action.npz",
                        opponent_observation=opponent_obs,
                        opponent_action=opponent_action,
                    )
                    raise FloatingPointError(
                        "Non-finite opponent action; diagnostic saved"
                    )
                env.set_opponent_action(opponent_action)
            if teacher is None:
                obs, rew, term, trunc, info = env.step(raw.tanh().cpu().numpy())
            else:
                # The teacher labels exactly what the actor saw, while the
                # workers simulate this step.
                teacher_obs = obs if teacher_shares_obs else own_history.for_policy(teacher)
                if hasattr(env, "step_async"):
                    env.step_async(raw.tanh().cpu().numpy())
                    label = teacher.act(teacher_obs)
                    obs, rew, term, trunc, info = env.step_wait()
                else:
                    label = teacher.act(teacher_obs)
                    obs, rew, term, trunc, info = env.step(raw.tanh().cpu().numpy())
                if not np.isfinite(label).all() or np.abs(label).max() > 1:
                    np.savez_compressed(run / "invalid_teacher_action.npz", observation=teacher_obs, action=label)
                    raise FloatingPointError("Teacher action outside [-1,1]; diagnostic saved")
                teacher_actions[t] = torch.as_tensor(label, device=device)
                if teacher.last_mode is not None:
                    teacher_modes[t] = torch.as_tensor(teacher.last_mode, device=device)
                elif args.teacher_mask != "all":
                    raise ValueError("--teacher-mask needs a teacher that reports last_mode")
            if score_classes:
                for name, rows in score_classes.items():
                    if name in game_scores:
                        game_scores[name]["goals"] += int(info["goals"][rows].sum())
                        game_scores[name]["conceded"] += int(info["conceded"][rows].sum())
                        game_scores[name]["seconds"] += 0.02 * int(rows.sum())
            if persistent_bias is not None:
                contacted = np.asarray(info["contacts"]) > 0
            motion += info["motion"].sum(axis=0)
            route_events += info["route_events"].sum(axis=0)
            slots = np.where(people_rows, 4, info["kind"])
            np.add.at(motion_by_kind, slots, info["motion"])
            slot_steps += np.bincount(slots, minlength=5)
            if anchored:
                anchor_slots[t] = torch.as_tensor(slots, device=device, dtype=torch.int8)
            if step_successes is not None:
                step_successes[t] = torch.as_tensor(info["step_success"], device=device, dtype=torch.bool)
            if free_shot_successes is not None:
                free_shot_successes[t] = torch.as_tensor(info["free_shot_success"], device=device, dtype=torch.bool)
            if "lift_events" in info:
                lifts += info["lift_events"].sum(), info["opponent_lift_events"].sum()
            own_history.append(obs)
            obs = own_history.for_policy(net)
            opponent_history.append(env.opponent_obs())
            done = term | trunc
            with torch.no_grad():
                nv = net.value(
                    torch.as_tensor(obs, device=device),
                    torch.as_tensor(info["critic_context"], device=device),
                )
            rewards[t] = torch.as_tensor(rew, device=device)
            next_values[t] = nv
            terminals[t] = torch.as_tensor(term, device=device)
            dones[t] = torch.as_tensor(done, device=device)
            ep_reward += rew
            ep_goals += info["goals"]
            ep_conceded += info["conceded"]
            ep_seconds += 0.02
            for i in np.flatnonzero(done):
                row = {
                    key: float(info[key][i])
                    for key in [
                        "kind",
                        "contacts",
                        "captures",
                        "edge_recoveries",
                        "conversions",
                        "shots",
                        "aimed",
                        "shot_speed_sum",
                        "passive_returns",
                        "unproductive_returns",
                        "slow_possession_losses",
                        "request_matches",
                        "load_peak",
                        "overload_seconds",
                        "shutdown",
                    ]
                }
                row.update(
                    reward=float(ep_reward[i]),
                    goals=float(ep_goals[i]),
                    conceded=float(ep_conceded[i]),
                    episode_seconds=float(ep_seconds[i]),
                )
                history.append(row)
                kind_history[int(row["kind"])].append(row)
            if dead_explore:
                dwelling = torch.as_tensor((info["dead_puck_clock"] > args.dead_puck_exploration_start) & ~done, device=device)
            if anchored:
                # A finished slot's next state is a reset: no zone until its first step reports one.
                anchor_zone = torch.as_tensor(np.where(done, 0, info["anchor_zone"]), device=device, dtype=torch.int8)
                anchor_clock = torch.as_tensor(np.where(done, 0, info["dead_puck_clock"]), device=device, dtype=torch.float32)
            if done.any():
                if persistent_bias is not None:
                    persistent_bias.reset(done)
                    contacted[done] = False
                own_history.reset(env.reset(mask=done), mask=done)
                obs = own_history.for_policy(net)
                opponent_history.reset(env.opponent_obs(), mask=done)
                ep_reward[done] = ep_goals[done] = ep_conceded[done] = 0
                ep_seconds[done] = 0
            total += args.n_envs
        rollout_seconds = time.monotonic() - rollout_start
        adv, returns = advantages(
            rewards,
            values,
            next_values,
            terminals,
            dones,
            gamma=args.gamma,
            lam=args.gae_lambda,
        )
        x = observations.flatten(0, 1)
        context = critic_contexts.flatten(0, 1)
        ra = raw_actions.flatten(0, 1)
        offsets = exploration_biases.flatten(0, 1) if exploration_biases is not None else None
        dwelt = dwell_masks.flatten() if dead_explore else None
        lp = old_logp.flatten()
        advantage = adv.flatten()
        advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
        target = returns.flatten()
        explained_variance = 1 - (
            target - values.flatten()
        ).var() / target.var().clamp_min(1e-8)
        kl = 0
        kl_max = 0.0
        rollout_initial_kl = None
        actor_stopped = False
        actor_updates = 0
        actor_step_scales = []
        consistency_losses = []
        preservation_losses = []
        used_lr = optimizer.param_groups[0]["lr"]
        # A fresh critic (--initialize-from) first learns the initial policy's
        # values; PPO on its random advantages would move the actor at random.
        warming = update < args.value_warmup_updates
        planned_steps = args.epochs * -(-len(x) // args.minibatch)
        if teacher is not None:
            current_teacher_weight = teacher_weight(
                total - teacher_anneal_origin, args.teacher_weight,
                args.teacher_weight_final, args.teacher_anneal_steps)
            teacher_targets = teacher_actions.flatten(0, 1)
            teacher_selected = (teacher_mask(teacher_modes.flatten(), args.teacher_mask)
                                if args.teacher_mask != "all" else None)
            teacher_free = (teacher_modes.flatten() == GUARD) if args.teacher_free_guard_accel else None
            teacher_losses = []
        anchors = {}
        if args.teacher_resting_weight:
            anchors["teacher_resting"] = dict(
                weight=args.teacher_resting_weight, target=teacher_targets, dims=ANCHOR_DIMS[args.teacher_resting_dims],
                mask=resting_teacher_mask(anchor_zones.flatten(), anchor_clocks.flatten(), teacher_modes.flatten(),
                                          args.teacher_resting_start, args.teacher_resting_end))
        if args.skill_reference_rail_weight:
            anchors["reference_rail"] = dict(weight=args.skill_reference_rail_weight, target=None, dims=None,
                                             mask=rail_reference_mask(anchor_zones.flatten()))

        def anchor_target(anchor, rows):
            if anchor["target"] is not None:
                return anchor["target"][rows]
            with torch.no_grad():
                return skill_reference.action_mean(x[rows])

        mirror_rows = (rail_reference_mask(anchor_zones.flatten()) if getattr(args, "mirror_success_weight", 0) else None)
        mirror_losses, mirror_counts = [], []
        caps_temporal_valid = None
        caps_temporal_step_weights = None
        caps_temporal_losses, caps_spatial_losses = [], []
        if getattr(args, "caps_temporal_weight", 0):
            from airhockey.neural_smoothness import temporal_smoothness_mask, temporal_smoothness_weights
            caps_temporal_valid = temporal_smoothness_mask(
                observations, dones, puck_dv_gate=args.caps_temporal_dv_gate).flatten()
            if getattr(args, "caps_temporal_own_scale", 1.0) < 1.0:
                caps_temporal_step_weights = temporal_smoothness_weights(
                    observations, own_scale=args.caps_temporal_own_scale).flatten()
        verified_mirror_rows = None
        verified_mirror_losses, verified_mirror_counts = [], []
        if getattr(args, "mirror_verified_weight", 0):
            from airhockey.neural_smoothness import propagate_episode_success
            ep_ok = propagate_episode_success(step_successes, dones).flatten()
            cold = x[:, 21:29].amax(-1) <= args.mirror_verified_max_load
            verified_mirror_rows = rail_reference_mask(anchor_zones.flatten()) & ep_ok & cold
        free_mirror_rows = None
        free_mirror_losses, free_mirror_counts = [], []
        if getattr(args, "mirror_free_weight", 0) and net.shot_conditioned:
            from airhockey.neural_smoothness import propagate_possession_success
            break_mask = dones | (observations[:, :, 1] >= 1.0)
            poss_ok = propagate_possession_success(free_shot_successes, break_mask, max_horizon=50).flatten()
            is_free = x[:, -3:].abs().sum(dim=-1) < 0.5
            cold = x[:, 21:29].amax(-1) <= args.mirror_verified_max_load
            free_mirror_rows = poss_ok & is_free & (x[:, 1] < 1.0) & cold
        incoming_cap_logit_losses, incoming_cap_logit_counts = [], []
        for name, anchor in anchors.items():
            # The same anchored samples before and after the update (at most 8192 of them).
            rows = anchor["mask"].nonzero().flatten()
            rows = rows[torch.linspace(0, len(rows) - 1, min(len(rows), 8192), device=device).round().long()] if len(rows) else rows
            anchor.update(rows=rows, losses=[], counts=[])
            if len(rows):
                with torch.no_grad():
                    anchor["goal"] = anchor_target(anchor, rows)
                    anchor["before"] = net.actor(net.trunk(x[rows]))
        # Samples the KL controls look at: all of them, or all but the anchored ones.
        kl_rows = None
        if args.anchor_kl_exempt:
            kl_rows = ~torch.stack([anchor["mask"] for anchor in anchors.values()]).any(0)

        def sampled_kl(log_ratio, rows):
            terms = log_ratio.clamp(-20, 20).exp() - 1 - log_ratio
            if kl_rows is None:
                return terms.mean()
            keep = kl_rows[rows].to(terms.dtype)
            return (terms * keep).sum() / keep.sum().clamp_min(1)
        for epoch in range(args.epochs):
            for ids in torch.randperm(len(x), device=device).split(args.minibatch):
                mu, value, scale = net.distribution(x[ids], context[ids])
                practice = context[ids, 3] < .5 if args.practice_only_exploration else None
                recovery_mask = recovery_exploration_window(context[ids], args.recovery_exploration_seconds, practice)
                scale = recovery_exploration_scale(x[ids], scale, args.recovery_exploration, args.recovery_exploration_load_aware, args.quiet_exploration, mean=mu, timing=args.recovery_explore_timing, practice_mask=recovery_mask)
                scale = thermal_effort_exploration_scale(x[ids], scale, args.hot_effort_exploration, practice_mask=practice)
                if dead_explore:
                    scale = dead_puck_exploration_scale(scale, dwelt[ids], *args.dead_puck_exploration)
                scale = std_floor(scale, args.std_floor)
                # Condition both PPO likelihoods on the same realized,
                # parameter-independent exploration state. Do not resample it
                # here or incorrectly score biased actions under an unbiased mean.
                sampling_mean = mu if offsets is None else mu + offsets[ids]
                logp = log_probability(ra[ids], sampling_mean, scale)
                log_ratio = logp - lp[ids]
                ratio = log_ratio.clamp(-20, 20).exp()
                # Check each minibatch, before taking another actor step. With
                # large rollouts an epoch contains dozens of updates; waiting
                # until its end can erase a precise warm-started contact policy.
                kl = float(((ratio - 1) - log_ratio).mean().detach()) if kl_rows is None else float(
                    sampled_kl(log_ratio.detach(), ids))
                kl_max = max(kl_max, kl)
                if rollout_initial_kl is None:
                    rollout_initial_kl = kl
                # The first --actor-steps-min actor steps are taken whatever
                # the KL; the early stop (and backtracking) apply after them.
                forced = actor_updates < args.actor_steps_min
                if not forced:
                    actor_stopped |= kl > args.target_kl
                actor_active = not actor_stopped and not warming
                policy_loss = -torch.minimum(
                    ratio * advantage[ids], ratio.clamp(0.8, 1.2) * advantage[ids]
                ).mean()
                value_loss = 0.5 * (value - target[ids]).square().mean()
                entropy = scale.sum(-1).mean()
                loss = 0.5 * value_loss
                if teacher is not None:
                    teacher_loss = teacher_regression(
                        mu, teacher_targets[ids], None if teacher_selected is None else teacher_selected[ids],
                        None if teacher_free is None else teacher_free[ids])
                    teacher_losses.append(teacher_loss.detach())
                if actor_active:
                    loss = loss + policy_loss - args.entropy * entropy
                    if teacher is not None and current_teacher_weight:
                        loss = loss + current_teacher_weight * teacher_loss
                    for anchor in anchors.values():
                        chosen = anchor["mask"][ids]
                        anchor["counts"].append(int(chosen.sum()))
                        if not anchor["counts"][-1]:
                            continue
                        rows = ids[chosen]
                        errors = mu.new_zeros(len(ids))
                        errors[chosen] = anchor_error(mu[chosen], anchor_target(anchor, rows), args.anchor_space, dims=anchor["dims"])
                        anchor_loss = anchor_mean(errors, chosen)
                        loss = loss + anchor["weight"] * anchor_loss
                        anchor["losses"].append(float(anchor_loss.detach()))
                    if mirror_rows is not None:
                        rows = ids[mirror_rows[ids]]
                        if len(rows):
                            from airhockey.neural_symmetry import mirror_success_loss
                            mirror_loss, counted = mirror_success_loss(
                                net, x[rows], ra[rows], advantage[rows], cap=args.mirror_success_cap, space=args.anchor_space)
                            loss = loss + args.mirror_success_weight * mirror_loss
                            mirror_losses.append(float(mirror_loss.detach()))
                            mirror_counts.append(counted)
                    if verified_mirror_rows is not None:
                        rows = ids[verified_mirror_rows[ids]]
                        if len(rows):
                            from airhockey.neural_smoothness import verified_mirror_loss
                            vmir_loss, counted = verified_mirror_loss(
                                net, x[rows], ra[rows], space=args.anchor_space)
                            loss = loss + args.mirror_verified_weight * vmir_loss
                            verified_mirror_losses.append(float(vmir_loss.detach()))
                            verified_mirror_counts.append(counted)
                    if free_mirror_rows is not None:
                        rows = ids[free_mirror_rows[ids]]
                        if len(rows):
                            from airhockey.neural_smoothness import verified_mirror_loss
                            fmir_loss, counted = verified_mirror_loss(
                                net, x[rows], ra[rows], space=args.anchor_space)
                            loss = loss + args.mirror_free_weight * fmir_loss
                            free_mirror_losses.append(float(fmir_loss.detach()))
                            free_mirror_counts.append(counted)
                    if caps_temporal_valid is not None:
                        valid = caps_temporal_valid[ids]
                        if valid.any():
                            from airhockey.neural_smoothness import temporal_smoothness_loss
                            rows = ids[valid]
                            tw = caps_temporal_step_weights[rows] if caps_temporal_step_weights is not None else None
                            t_loss = temporal_smoothness_loss(net, x[rows], x[rows - args.n_envs], mu_curr=mu[valid], weights=tw)
                            loss = loss + args.caps_temporal_weight * t_loss
                            caps_temporal_losses.append(float(t_loss.detach()))
                    if getattr(args, "incoming_cap_logit_weight", 0):
                        from airhockey.neural_smoothness import incoming_cap_logit_loss
                        ic_loss, ic_count = incoming_cap_logit_loss(
                            mu, x[ids], target_cap=args.incoming_cap_logit_target, max_accel=args.accel)
                        if ic_count:
                            loss = loss + args.incoming_cap_logit_weight * ic_loss
                            incoming_cap_logit_losses.append(float(ic_loss.detach()))
                            incoming_cap_logit_counts.append(ic_count)
                    if getattr(args, "caps_spatial_weight", 0):
                        from airhockey.neural_smoothness import spatial_smoothness_loss
                        nm = args.caps_spatial_noise_mm / 1000.0
                        s_loss = spatial_smoothness_loss(net, x[ids], mu=mu, pos_noise_m=nm, mallet_noise_m=nm)
                        loss = loss + args.caps_spatial_weight * s_loss
                        caps_spatial_losses.append(float(s_loss.detach()))
                    if args.defense_request_consistency:
                        consistency = defensive_request_consistency(net, x[ids], mu)
                        loss += args.defense_request_consistency * consistency
                        consistency_losses.append(float(consistency.detach()))
                    if args.skill_reference_weight:
                        from airhockey.neural_player import established_skill_preservation
                        preservation = established_skill_preservation(net, skill_reference, x[ids], mu, controlled=context[ids, 5] > .5, max_load=args.skill_reference_max_load, incoming_only=args.skill_reference_incoming_only)
                        loss += args.skill_reference_weight * preservation
                        preservation_losses.append(float(preservation.detach()))
                    if args.skill_replay_weight:
                        rx, ry = skill_replay
                        samples = torch.randint(len(rx), (512,), device=device)
                        prediction = net.actor(net.trunk(rx[samples])).tanh()
                        preservation = (prediction - ry[samples]).square().mean()
                        loss += args.skill_replay_weight * preservation
                        preservation_losses.append(float(preservation.detach()))
                    actor_updates += 1
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite PPO loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.actor_parameters(), 1, error_if_nonfinite=True
                )
                torch.nn.utils.clip_grad_norm_(
                    net.value_parameters(), 1, error_if_nonfinite=True
                )
                actor_parameters = net.actor_parameters()
                before = ([p.detach().clone() for p in actor_parameters]
                          if args.backtrack_kl and actor_active and not forced else None)
                optimizer.step()
                if actor_prefix is not None:
                    actor_prefix.restore()
                if before is not None:
                    def measure_actor_kl():
                        features = net.trunk(x[ids])
                        new_mean = net.actor(features)
                        new_scale = (net.log_std + net.noise(features)).clamp(-4, 0.5)
                        new_scale = recovery_exploration_scale(x[ids], new_scale, args.recovery_exploration, args.recovery_exploration_load_aware, args.quiet_exploration, mean=new_mean, timing=args.recovery_explore_timing, practice_mask=recovery_mask)
                        new_scale = thermal_effort_exploration_scale(x[ids], new_scale, args.hot_effort_exploration, practice_mask=practice)
                        if dead_explore:
                            new_scale = dead_puck_exploration_scale(new_scale, dwelt[ids], *args.dead_puck_exploration)
                        new_scale = std_floor(new_scale, args.std_floor)
                        new_mean = new_mean if offsets is None else new_mean + offsets[ids]
                        difference = log_probability(ra[ids], new_mean, new_scale) - lp[ids]
                        if kl_rows is not None:
                            return sampled_kl(difference, ids)
                        return (difference.clamp(-20, 20).exp() - 1 - difference).mean()

                    step_scale, _ = backtrack_actor_step(
                        actor_parameters, before, measure_actor_kl, args.target_kl)
                    actor_step_scales.append(step_scale)
                # The value network is independent: continue fitting it after
                # actor early stopping without changing actor parameters.
        with torch.no_grad():
            # Rollout policy -> updated policy, on a uniform sample drawn from
            # its own generator, so default runs keep their random streams.
            subset = diagnostic_subset(len(x), diagnostic_generator).to(device)
            features = net.trunk(x[subset])
            final_mean = net.actor(features)
            final_scale = (net.log_std + net.noise(features)).clamp(-4, 0.5)
            final_practice = context[subset, 3] < .5 if args.practice_only_exploration else None
            final_window = recovery_exploration_window(context[subset], args.recovery_exploration_seconds, final_practice)
            final_scale = recovery_exploration_scale(x[subset], final_scale, args.recovery_exploration, args.recovery_exploration_load_aware, args.quiet_exploration, mean=final_mean, timing=args.recovery_explore_timing, practice_mask=final_window)
            final_scale = thermal_effort_exploration_scale(x[subset], final_scale, args.hot_effort_exploration, practice_mask=final_practice)
            if dead_explore:
                final_scale = dead_puck_exploration_scale(final_scale, dwelt[subset], *args.dead_puck_exploration)
            final_scale = std_floor(final_scale, args.std_floor)
            final_sampling = final_mean if offsets is None else final_mean + offsets[subset]
            difference = log_probability(ra[subset], final_sampling, final_scale) - lp[subset]
            final_kl = float((difference.clamp(-20, 20).exp() - 1 - difference).mean())
            final_kl_all = final_kl
            if anchors:
                # The policy change on the samples no anchor covers: what the anchors cost everywhere else.
                outside = ~torch.stack([anchor["mask"] for anchor in anchors.values()]).any(0)[subset]
                kl_terms = difference.clamp(-20, 20).exp() - 1 - difference
                final_kl_outside = float(kl_terms[outside].mean()) if outside.any() else 0.0
                subset_slots = anchor_slots.flatten()[subset]
                final_kl_outside_by_slot = {
                    slot: float(kl_terms[outside & (subset_slots == code)].mean())
                    for code, slot in enumerate(SLOT_NAMES) if (outside & (subset_slots == code)).any()}
            if kl_rows is not None:
                final_kl = float(sampled_kl(difference, subset))
            if teacher is not None:
                subset_mask = None if teacher_selected is None else teacher_selected[subset]
                subset_free = None if teacher_free is None else teacher_free[subset]
                teacher_final = float(teacher_regression(final_mean, teacher_targets[subset], subset_mask, subset_free))
                # The same samples under the rollout policy: the update's effect.
                teacher_initial = float(masked_mean(
                    teacher_error(rollout_means.flatten(0, 1)[subset], teacher_targets[subset], subset_free), subset_mask))
                error = (rollout_means - teacher_actions).square()
                rollout_teacher = dict(all=float(error.mean()))
                mode_fraction = {}
                for code, name in enumerate(MODE_NAMES):
                    selected = teacher_modes == code
                    mode_fraction[name] = float(selected.float().mean())
                    if mode_fraction[name]:
                        rollout_teacher[name] = float(error[selected].mean())
                teacher_status = dict(
                    weight=current_teacher_weight, mask=args.teacher_mask,
                    mask_fraction=1.0 if teacher_selected is None else float(teacher_selected.float().mean()),
                    mse=float(torch.stack(teacher_losses).mean()), mse_first=float(teacher_losses[0]),
                    mse_last=float(teacher_losses[-1]), mse_initial=teacher_initial, mse_final=teacher_final,
                    rollout_mse=rollout_teacher, rollout_mse_by_dimension=error.mean((0, 1)).tolist(),
                    mode_fraction=mode_fraction)
            anchor_status = {}
            for name, anchor in anchors.items():
                rows = anchor["rows"]
                entry = dict(weight=anchor["weight"], space=args.anchor_space,
                             dims="all" if anchor["dims"] is None else list(anchor["dims"]),
                             share=float(anchor["mask"].float().mean()), samples=int(anchor["mask"].sum()),
                             minibatches_with_samples=int(np.count_nonzero(anchor["counts"])),
                             actor_minibatches=len(anchor["counts"]))
                # Where the anchor's samples are: it must stay out of game play.
                per_slot = torch.bincount(anchor_slots.flatten()[anchor["mask"]].long(), minlength=5).tolist()
                entry["samples_by_slot"] = dict(zip(SLOT_NAMES, per_slot))
                entry["share_by_slot"] = {slot: count / steps for slot, count, steps in zip(SLOT_NAMES, per_slot, slot_steps)
                                          if steps}
                inside = anchor["mask"][subset]
                if inside.any():
                    # This update's policy change on the anchor's own samples (of the diagnostic subset).
                    entry["final_kl"] = float(kl_terms[inside].mean())
                if anchor["losses"]:
                    entry.update(loss=float(np.mean(anchor["losses"])), loss_first=anchor["losses"][0],
                                 loss_last=anchor["losses"][-1])
                if len(rows):
                    after = net.actor(net.trunk(x[rows]))
                    for space in ANCHOR_SPACES:
                        key = space.replace("-", "_")
                        entry[key + "_initial"] = float(anchor_error(anchor["before"], anchor["goal"], space, dims=anchor["dims"]).mean())
                        entry[key + "_final"] = float(anchor_error(after, anchor["goal"], space, dims=anchor["dims"]).mean())
                    row_slots = anchor_slots.flatten()[rows]
                    row_errors = anchor_error(anchor["before"], anchor["goal"], args.anchor_space, dims=anchor["dims"])
                    entry["initial_by_slot"] = {slot: float(row_errors[row_slots == code].mean())
                                                for code, slot in enumerate(SLOT_NAMES) if (row_slots == code).any()}
                    entry["squashed_initial_by_dimension"] = (anchor["before"].tanh() - anchor["goal"]).square().mean(0).tolist()
                    entry["squashed_final_by_dimension"] = (after.tanh() - anchor["goal"]).square().mean(0).tolist()
                    entry["target_mean"] = anchor["goal"].mean(0).tolist()
                    entry["actor_mean_initial"] = anchor["before"].tanh().mean(0).tolist()
                    entry["actor_mean_final"] = after.tanh().mean(0).tolist()
                anchor_status[name] = entry
        if args.adaptive_lr and not warming:
            optimizer.param_groups[0]["lr"] = adapt_learning_rate(
                used_lr, final_kl, args.target_kl, args.lr_min, args.lr_max,
                stopped_early=actor_stopped and actor_updates < planned_steps / 2)
        update += 1
        if update % 50 == 0:
            opponent = copy.deepcopy(net).eval()
            opponents.append(opponent)
        elapsed = time.monotonic() - started
        means = (
            {key: float(np.mean([row[key] for row in history])) for key in history[0]}
            if history
            else {}
        )
        by_kind = {}
        for kind in range(4):
            rows = kind_history[kind]
            if rows:
                by_kind[kind] = {
                    key: float(np.mean([r[key] for r in rows]))
                    for key in [
                        "goals",
                        "conceded",
                        "captures",
                        "edge_recoveries",
                        "conversions",
                        "aimed",
                        "slow_possession_losses",
                        "overload_seconds",
                        "load_peak",
                        "shutdown",
                    ]
                }
                by_kind[kind]["episodes"] = len(rows)
                minutes = sum(r["episode_seconds"] for r in rows) / 60
                by_kind[kind]["goals_per_minute"] = sum(r["goals"] for r in rows) / max(
                    minutes, 1e-9
                )
                by_kind[kind]["conceded_per_minute"] = sum(
                    r["conceded"] for r in rows
                ) / max(minutes, 1e-9)
                by_kind[kind]["episode_seconds"] = 60 * minutes / len(rows)
        status = dict(
            pid=os.getpid(),
            updated_at=time.time(),
            initial_step=initial,
            target_steps=args.steps,
            step=total,
            update=update,
            stage=args.stage,
            elapsed_s=elapsed,
            transitions_per_s=(total - initial) / elapsed,
            rollout_s=rollout_seconds,
            update_s=time.monotonic() - rollout_start - rollout_seconds,
            kl=kl,
            rollout_initial_kl=rollout_initial_kl,
            persistent_bias_fraction=(float((exploration_biases.abs().sum(-1) > 0).float().mean())
                                      if exploration_biases is not None else 0.0),
            actor_updates=actor_updates,
            actor_min_step_scale=min(actor_step_scales) if actor_step_scales else 1.0,
            actor_backtracked_steps=sum(s < 1 for s in actor_step_scales),
            defensive_request_consistency_loss=float(np.mean(consistency_losses)) if consistency_losses else 0.0,
            skill_preservation_loss=float(np.mean(preservation_losses)) if preservation_losses else 0.0,
            actor_early_stopped=actor_stopped,
            explained_variance=float(explained_variance),
            std=scale.detach().exp().mean(0).tolist(),
            means=means,
            by_kind=by_kind,
            running=True,
            kl_max=kl_max,
            final_kl=final_kl,
            actor_lr=used_lr,
            planned_actor_steps=planned_steps,
            value_warmup=warming,
        )
        # Physical-motion rates of this rollout over every slot, and what the
        # costs took from the reward per environment-second.
        seconds = 0.02 * args.rollout * args.n_envs
        measured = dict(zip(MOTION_COLUMNS, motion.tolist()))
        status["motion"] = dict(
            accel_duty_share=measured["accel_duty_s"] / seconds,
            reversals_per_minute=60 * measured["reversals"] / seconds,
            far_half_share=measured["far_half_s"] / seconds,
            far_cap_share=measured["far_cap_s"] / max(measured["far_half_s"], 1e-9),
            accel_duty_cost_per_s=args.accel_duty_weight * measured["accel_duty"] / seconds,
            reversal_cost_per_s=args.reversal_weight * measured["reversals"] / seconds,
            far_cap_cost_per_s=args.far_cap_weight * measured["far_cap"] / seconds,
            guard_changed_per_minute=60 * measured["guard_changed"] / seconds,
            guard_unresolved_per_minute=60 * measured["guard_unresolved"] / seconds,
            guard_cost_per_s=(args.guard_weight * measured["guard_changed"]
                              + args.guard_unresolved_weight * measured["guard_unresolved"]) / seconds,
            accel_effort_cost_per_s=args.accel_effort_weight * measured["accel_effort"] / seconds,
            idle_speed_cost_per_s=args.idle_speed_weight * float(motion_by_kind[3:, 9].sum()) / seconds,
            dead_puck_share=measured["dead_puck_s"] / seconds,
            dead_puck_cost_per_s=args.dead_puck_weight * measured["dead_puck_s"] / seconds)
        # Round 4: keys only when one of its options is on, so an earlier
        # arm's status is the one it always wrote.
        round4 = bool(args.dead_puck_cap_weight or args.own_corner_weight or args.far_cap_brake_seconds is not None
                      or args.reach_edge_drill_fraction or args.back_rail_drill_fraction)
        if round4:
            status["motion"].update(
                dead_puck_cap_cost_per_s=args.dead_puck_cap_weight * measured["dead_puck_cap"] / seconds,
                own_corner_per_minute=60 * measured["own_corner"] / seconds,
                own_corner_cost_per_s=args.own_corner_weight * measured["own_corner"] / seconds)
        round7 = bool(getattr(args, "substep_accel_effort_weight", 0) or getattr(args, "jerk_weight", 0)
                      or getattr(args, "incoming_cap_weight", 0))
        if round7:
            status["motion"].update(
                substep_accel_effort_per_s=measured["substep_accel_effort"] / seconds,
                substep_accel_effort_cost_per_s=args.substep_accel_effort_weight * measured["substep_accel_effort"] / seconds,
                jerk_effort_per_s=measured["jerk_effort"] / seconds,
                jerk_cost_per_s=args.jerk_weight * measured["jerk_effort"] / seconds,
                incoming_cap_effort_per_s=measured["incoming_cap"] / seconds,
                incoming_cap_cost_per_s=args.incoming_cap_weight * measured["incoming_cap"] / seconds)
        # The same rates per slot class: the all-slot average stayed flat
        # through v5a while its games against people got rougher.
        status["motion_by_slot"] = {
            name: dict(
                seconds=0.02 * float(steps),
                accel_duty_share=float(row[0]) / (0.02 * steps),
                reversals_per_minute=60 * float(row[2]) / (0.02 * steps),
                far_cap_share=float(row[4]) / max(float(row[3]), 1e-9),
                guard_changed_per_minute=60 * float(row[6]) / (0.02 * steps),
                guard_unresolved_per_minute=60 * float(row[7]) / (0.02 * steps),
                accel_effort_per_s=float(row[8]) / (0.02 * steps),
                idle_path_per_s=float(row[9]) / (0.02 * steps),
                dead_puck_share=float(row[10]) / (0.02 * steps),
                **(dict(far_cap_cost_per_s=args.far_cap_weight * float(row[5]) / (0.02 * steps),
                        dead_puck_cost_per_s=args.dead_puck_weight * float(row[10]) / (0.02 * steps),
                        dead_puck_cap_cost_per_s=args.dead_puck_cap_weight * float(row[11]) / (0.02 * steps),
                        own_corner_per_minute=60 * float(row[12]) / (0.02 * steps),
                        own_corner_cost_per_s=args.own_corner_weight * float(row[12]) / (0.02 * steps))
                   if round4 else {}))
            for name, row, steps in zip(SLOT_NAMES,
                                        motion_by_kind, slot_steps) if steps}
        if args.free_request_share:
            # Keys only with the option on, as for round 4 above.
            status["routes"] = route_report(route_events)
        if dead_explore:
            status["dead_puck_exploration_share"] = float(dwell_masks.float().mean())
        if fidelity:
            status["lift_events_per_minute"] = dict(zip(("own", "opponent"), (60 * lifts / seconds).tolist()))
        if args.adaptive_lr:
            status["next_actor_lr"] = optimizer.param_groups[0]["lr"]
        if mirror_rows is not None:
            status["mirror_success"] = dict(
                weight=args.mirror_success_weight, cap=args.mirror_success_cap, space=args.anchor_space,
                rail_zone_share=float(mirror_rows.float().mean()), rail_zone_samples=int(mirror_rows.sum()),
                samples_imitated=int(np.sum(mirror_counts)), minibatches=len(mirror_counts),
                loss=float(np.mean(mirror_losses)) if mirror_losses else None)
        if verified_mirror_rows is not None:
            status["mirror_verified"] = dict(
                weight=args.mirror_verified_weight, max_load=args.mirror_verified_max_load, space=args.anchor_space,
                verified_share=float(verified_mirror_rows.float().mean()), verified_samples=int(verified_mirror_rows.sum()),
                samples_imitated=int(np.sum(verified_mirror_counts)), minibatches=len(verified_mirror_counts),
                loss=float(np.mean(verified_mirror_losses)) if verified_mirror_losses else None)
        if free_mirror_rows is not None:
            status["mirror_free"] = dict(
                weight=args.mirror_free_weight, space=args.anchor_space,
                verified_share=float(free_mirror_rows.float().mean()), verified_samples=int(free_mirror_rows.sum()),
                samples_imitated=int(np.sum(free_mirror_counts)), minibatches=len(free_mirror_counts),
                loss=float(np.mean(free_mirror_losses)) if free_mirror_losses else None)
        if getattr(args, "incoming_cap_logit_weight", 0):
            status["incoming_cap_logit"] = dict(
                weight=args.incoming_cap_logit_weight, target_cap=args.incoming_cap_logit_target,
                samples=int(np.sum(incoming_cap_logit_counts)),
                loss=float(np.mean(incoming_cap_logit_losses)) if incoming_cap_logit_losses else None)
        if caps_temporal_valid is not None or getattr(args, "caps_spatial_weight", 0):
            status["caps"] = dict(
                temporal_weight=args.caps_temporal_weight,
                temporal_valid_share=float(caps_temporal_valid.float().mean()) if caps_temporal_valid is not None else 0.0,
                temporal_loss=float(np.mean(caps_temporal_losses)) if caps_temporal_losses else None,
                spatial_weight=args.caps_spatial_weight,
                spatial_noise_mm=args.caps_spatial_noise_mm,
                spatial_loss=float(np.mean(caps_spatial_losses)) if caps_spatial_losses else None)
        if anchor_status:
            status["anchors"] = anchor_status
            if kl_rows is not None:
                # kl / final_kl above are of the samples no anchor covers.
                status["anchor_kl_exempt"] = dict(share=float((~kl_rows).float().mean()), final_kl_all=final_kl_all)
            status["anchors_final_kl_outside"] = final_kl_outside
            status["anchors_final_kl_outside_by_slot"] = final_kl_outside_by_slot
        if teacher is not None:
            status["teacher_mse"] = teacher_status["mse"]
            status["teacher_weight"] = teacher_status["weight"]
            status["teacher"] = teacher_status
        if game_scores:
            status["game_scores"] = {
                name: dict(score, minutes=score["seconds"] / 60,
                           goals_per_minute=score["goals"] / max(score["seconds"] / 60, 1e-9),
                           conceded_per_minute=score["conceded"] / max(score["seconds"] / 60, 1e-9))
                for name, score in game_scores.items()}
        write_json(run / "status.json", status)
        with (run / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(status) + "\n")
        if update % 5 == 0 or update == 1:
            print(json.dumps(status), flush=True)
        if total >= next_save:
            save(f"agent_step_{total:09d}.pt")
            save("agent.pt")
            next_save = total + args.save_every
    save(f"agent_step_{total:09d}.pt")
    save("agent.pt")
    status["running"] = False
    write_json(run / "status.json", status)
    if args.workers > 1:
        env.close()
    print(f"finished {run} at {total}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if ACTIVE_RUN is not None:
            path = ACTIVE_RUN / "status.json"
            status = json.loads(path.read_text()) if path.exists() else {}
            status.update(
                running=False, failed=True, error=f"{type(error).__name__}: {error}"
            )
            write_json(path, status)
            if ACTIVE_SAVE is not None:
                ACTIVE_SAVE("agent_failure_debug.pt")
        if ACTIVE_ENV is not None and hasattr(ACTIVE_ENV, "close"):
            ACTIVE_ENV.close()
        raise
