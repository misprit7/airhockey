# Air Hockey RL Project

## Overview
Robotic air hockey table that uses reinforcement learning trained in simulation, then transferred to physical hardware. The robot is a built and running cable-driven parallel robot (CDPR): four ClearPath servos driven step/dir by a Teensy, a FLIR camera tracking the puck at 200 Hz, and TD-MPC2 policies trained in the sim and run through `ai/bin/play.sh`. The table runs a NEURAL PLAYER; its models are versioned `v<major>.<study>.<model>` in `ai/MODELS.md` / `ai/models.json`, and the latest is `v4.1.2` (formerly "a3"; `v4.0.0` is the former `teacher-calm-20261018-v4`, 13 table sessions 2026-10-19 to 11-08). `bash ai/bin/play.sh` runs the latest; `--difficulty max|hard|medium|easy|beginner` picks a model plus an acceleration limit. `ai/RETRAIN.md` is the TD-MPC2 record up to 2026-09-19. The sim-to-real and hardware status is in `SIM2REAL.md`.

## Approach
1. **System identification**: Learn physical dynamics from real hardware (motor response, cable compliance, friction, latency)
2. **Sim training**: Train RL policy in a fast custom simulator with domain randomization
3. **Sim-to-real transfer**: Deploy trained policy on physical robot, optionally fine-tune

## Project Structure
- `ai/` - RL training, simulation, and visualization
  - `airhockey/` - Python package
    - `physics.py` - Core 2D physics engine (puck, paddles, walls, collisions)
    - `batch_physics.py` - Vectorized NumPy physics for N parallel environments
    - `batch_env.py` - Batch environment wrapper (same interface, batched arrays)
    - `dynamics.py` - Pluggable motor dynamics models (ideal, delayed, learned)
    - `env.py` - Gymnasium environment wrapping the physics
    - `rewards.py` - Curriculum reward shaping (4 stages)
    - `curriculum.py` - Per-stage cosine LR scheduler
    - `recorder.py` - Game recording and replay
    - `server.py` - FastAPI WebSocket server for real-time visualization
    - `heuristics.py` - Non-learned bots (wall/goalie/striker/intercept) as
      pure functions of tracker reports in table mm -> (x, y, speed, accel).
      No sim dependency: the same objects run off `vision/bin/puck_stream.py`.
      Wall bounces use the MEASURED rail coefficients rather than specular
      reflection, so a one-bounce prediction lands where the puck does.
    - `deploy.py` - The OTHER direction: a tracker report in table mm -> the
      22-dim observation a checkpoint trained on (same estimators as the
      sim's tracker model; shot request and time on side tracked from the
      reports) -> the action back to a target in mm plus the accel cap.
      `ReportEncoder` is checkpoint-free and tested against the env's own
      observation; `TDMPC2Policy` adds the agent, planning under CUDA
      graphs at training's iterations and the run's horizon (~6-8 ms
      against the 20 ms tick). The prior alone (`--plan 0`) is a
      DEVIATION from training and is reported as one.
    - `heuristic_bridge.py` - SimBridge: BatchAirHockeyEnv history obs <-> the
      mm interface above. Reads observations only, never engine state — a bot
      scored against ground truth is scored on a table that does not exist.
    - `follow_test.py` - The TRACKING TEST (2026-09-06): a fixed move
      sequence (holds, single-axis moves, corners, then 300 ms full-height
      flips and 100 ms twitches in the policy's own style) run at whatever
      caps are applied, sampling three accounts of the paddle at 100 Hz:
      Teensy step counts, the drives' encoders, and the camera. Verdict
      CLOSE / LAGGING (drives fall behind at speed, catch up at rest) /
      LOST (disagree even at rest: model or slipped cable). The camera's
      latency is fitted out but the search is bounded at 30 ms, because a
      wider fit absorbed a 50 ms drive lag and called it close. Also fits
      encoder-mm per step-mm per motor, which is the direct check on the
      unverified 800 counts/rev step input. Run from the web UI's Motion
      limits panel ("Run tracking test", Hardware ON; camera optional);
      samples + summary land in `logs/follow_test/<stamp>.{csv,json}`.
      Since 2026-11-08 the drives' encoders are also read fast through the
      master's `SAMPLE <seconds>` command (~72-105 Hz per motor). It yields
      to the fault watchdog and pauses telemetry and health reads meanwhile.
      While it runs it OWNS the master socket — the UI's mouse path,
      limits and peak reset are gated until it finishes. Unit-tested
      against the firmware's profile body in virtual time.
    - `policy_loader.py` - Resolves a run name to a checkpoint (`latest`,
      pinned `-<step>k` snapshots, pre-scheme symlinks), remaps older
      15/17/20-wide observation layouts (`OBS_LAYOUTS`), and builds the
      agent at TRAINING's planner settings: `PLAN_ITERATIONS` 6,
      `PLAN_EVAL_MEAN`, and the horizon the run trained at
      (`trained_horizon`: `runs/<run>/run.json`, else the lineage -- 3.x
      is 8). Eval and the table both go through it.
    - `cushion_bot.py` - Scripted stop / hold / wind-up / strike controller:
      the demonstrator for `train_selfplay --demo-envs` and the "bot"
      style in `bin/income_breakdown.py`. Physics: a paddle retreating at
      0.47x the puck's speed stops it dead (restitution 0.9).
    - `eval_play.py` - The shared play loop for the checkpoint diagnostics
      in `bin/` (env vs one named opponent, planner or prior, the far side
      driven by the same checkpoint when "external").
    - `expert_player.py` - TRAINING/BENCHMARK-ONLY physics teacher
      (2026-10-18): same 16-frame observation and 6-D arrival action as the
      neural player, through the same decoder/guard/thermal model. Blocks on
      the line with the most time margin (minimum-time bang-bang reach, banks
      forecast under the rail-restitution spread), strikes along the contact
      normal, guards deep with a load-scheduled depth and leaves rail pucks
      alone when hot. Evaluators accept `expert[:key=value,...]` wherever
      they take a checkpoint. Never a runtime controller: the robot runs one
      network, distilled from it.
    - `distillation.py` + `bin/distill_expert.py` - DAgger from the teacher
      into a NeuralPlayer (labels both seats, float16 buffer, per-round evals);
      `--attack-labels production` keeps production's own action on slow
      attack states. Output runs have algorithm `expert_dagger_v1`, which the
      deploy loader accepts.
    - `neural_finetune.py` - teacher regularisation, teacher opponents and
      the adaptive-lr / std-floor / critic warm-up options of
      `train_neural_player.py` (`--teacher*`, `--actor-steps-min`,
      `--adaptive-lr`, `--value-warmup-updates`, `--std-floor`); also
      `--paddle-restitution-range/--paddle-tangential-range` (measured table
      contact, opt-in). Record: `ai/recipes/expert-distill-20261018/`.
    - `human_proxy.py` - BENCHMARK OPPONENT standing in for a person
      (2026-10-18): drives the free far-side body (`BatchAirHockeyEnv` kind
      "human_proxy", commanded once per tick via
      `set_human_proxy_command`) from the far side's own camera view only.
      Reaches the centre line; per-game speed/accel caps, lag and a
      0.15-0.25 s reaction delay when defending; strikes slow pucks (half
      single side-rail banks, release speed calibrated to the people's
      attacks), feints, soft blocks, reads the robot's mallet. Tiers
      `club` and `elite` (8-14 m/s shots). Never a runtime controller.
      Tiers `table` and `table_plus` (2026-11-10) are the two people who
      played teacher-calm v4 on 10-29 and 10-19: set shots at the line p50
      7.0 / 7.7 m/s, banks mostly off the robot's LEFT rail, and three
      things the older tiers do not do, each behind a tier field that is
      None for them (their draws are unchanged): a planned rail
      (`bank_x0_rail_fraction`), a VOLLEY -- a timed counter-swing at a
      moving puck (`volley_probability`), and a serve from rest after a
      goal (`serve_x_m`, `serve_env`). Known gap: it stops a moving puck
      about half as often as the people did, so it takes ~6 set shots a
      minute against their 11-14 and returns more off a block
      (`calibration.table.robot_shot_outcomes`, `moving_strike_share`
      reported outside its range).
    - `table_fidelity.py` - OPT-IN table-faithful sim for the neural player
      (2026-11-10), from the 13 table sessions of teacher-calm v4:
      `table_fidelity("table-20261029")` returns the `NeuralTrainingEnv`
      kwargs every trainer/evaluator should share. Four parts, each
      droppable (`contact=`, `lift=`, `sensing=`, `actuator=`): robot-mallet
      restitution 0.50 -> 0.33 with closing speed plus tangential 0.70-0.90
      (`batch_physics.SpeedRestitution`); the MALLET LIFT, a 6-8 m/s puck
      passing under a hard-braking mallet (`batch_physics.MalletLift`,
      counted in `info["lift_events"]` and `engine.lift_events`); camera
      dropouts as per-frame hazards -- larger glare hole, blind end bands,
      flicker, hidden opponent mallet (`perception.TableSensing`; the old
      `fuzz_p` windows never open in a NeuralTrainingEnv); and command
      latency 9-19 ms with late ticks (`enable_command_jitter`). A
      robot-bodied far side gets all of it; the human proxy keeps its
      mallet, never lifts and keeps its own puck view. All off by default.
      Tests: `tests/test_table_fidelity.py`. Evaluators take it as
      `--sim-profile table-20261029` (`profile_options`; `name:contact,lift`
      for some parts; absent = the historical sim and report) and report
      `LiftTally`: lift events and goals conceded within 1 s of one.
      COMPLIANT MALLET (2026-11-18/19, part `compliance`, profiles
      `table-20261118` and `table-20261119`; `table-20261029` is unchanged):
      the robot's mallet is a damped mass on elastic cables driven by the
      profile's acceleration (`BatchAirHockeyEnv.enable_mallet_compliance`:
      per episode and axis a frequency, damping and gain; the puck meets the
      TRUE mallet, the policy still sees the profile position, as on the
      table where that input is step counts; agent seat only). Why: on the
      table the camera's mallet is 5-9 mm rms from the controller's, and
      v4.1.2's possessions end in a shot 50% of the time there against 83%
      in the rigid sim. `table-20261119` is the gain CALIBRATED on what
      happens after v4.1.2 blocks a >= 4 m/s shot (table: rebound p50
      1.74 m/s, 34% of slow rebounds recovered; rigid sim 0.90 and 70%;
      `-20261118` 1.36 and 56%; `-20261119` in between the two nearest
      trials). Those table sessions predate the camera recalibration of
      2026-11-18, so part of that gain stands in for a mis-seen puck.
      GOAL POSTS (2026-11-19, part `posts`, profile `table-20261119-posts` =
      `-20261119` plus it; `engine.goal_posts`, off everywhere else): the sim
      scores a goal whenever the puck's CENTRE is inside the 379 mm mouth,
      so its goal is a puck diameter wider than the slot a puck fits through
      (298 mm). With posts the mouth's ends are corners of the end rail: a
      straight shot arriving within 159 mm of the centre is turned in, beyond
      that it comes back. On the table a puck arriving 149-170 mm out goes in
      0.55 times as often as a clean one and at 170-190 mm 0.26 times (34
      sessions, either end). Goals per shot in older reports are about a
      fifth too high; goal share hardly changes. USE THE POSTS PROFILE for
      any run whose reward is mostly goals.
    - `playability.py` - The PHYSICAL-PLAYABILITY GATES (2026-11-10), one
      function for a simulated game and for a table session's
      `ticks.csv` + `replay.jsonl`: idle accel cap, share of ticks asking
      > 40 / > 80 m/s^2, realised accel duty and rms, velocity reversals
      within 100 ms, forward lunge and mallet speed on incoming shots
      >= 5 m/s, back-edge dwell, the load model replayed at tick rate,
      idle command change. Definitions and the known sim/table
      differences are in its docstring.
    - `training_proxies.py` - TRAINING-ONLY people at the far end
      (2026-11-10): `ProxyPanel` runs `HumanProxy` in a share of a
      `NeuralTrainingEnv`'s full-game slots (`human_proxy_share`, a tier
      from `human_proxy_tiers` and a new person per game) and in a share of
      its defense drills (`defense_strike_fraction`: a person strikes a
      puck on the far half at 4-9 m/s). With the trainer's other opt-in
      v5 flags -- `--sim-profile` (+ `--sim-option`, `--sim-profile-share`
      per worker), the physical-motion costs (`--accel-duty-weight`,
      `--reversal-weight`, `--far-cap-weight`; rates always logged in
      `status["motion"]`), `--stagger-games`, `--left-bank-request-weight`
      -- the record and the recommended command are in
      `ai/recipes/table-faithful-20261110/`. Round 3 (arm `a3`) adds two
      IMITATION ANCHORS on resting pucks, training-only label sources: the
      teacher's accel cap where a puck has lain on the open table
      (`--teacher-resting-weight`, `--teacher-resting-dims cap`: all six
      outputs copied its aim into game play and cost a fifth of the goals
      in tiny runs) and a reference checkpoint's (v4) in
      corner / edge drills and the rail strip
      (`--skill-reference-rail-weight`), taken before the tanh
      (`--anchor-space pre-squash`) because the hover is saturated there;
      `info["anchor_zone"]` selects the states. Tests:
      `tests/test_table_training.py`. Continue a run with `--resume` under
      a new run name: critic, optimiser, pool and teacher anneal carry over.
      ROUND 2 (same day, after arm A = "v5a" was evaluated; opt-in too, arm
      `--arm a2` of that recipe's launcher, not yet trained): a dead-puck
      clock with a cost and wide time/cap exploration where a puck has lain
      within reach (`--dead-puck-weight`, `--dead-puck-exploration`: v4 and
      v5a hover behind some resting pucks for ever), a drill in that state
      (`--cross-bank-drill-fraction`), corner drills from anywhere
      (`--corner-far-start-fraction`), costs on motion-guard interventions
      and on acceleration squared (`--guard-weight`, `--accel-effort-weight`),
      the far cap charged only at rest (`--far-cap-max-speed`), and a
      `MalletLift` whose mechanism is drawn per episode (braking / flat /
      closing speed; `far_body`). Rates per slot class are logged as
      `status["motion_by_slot"]`.
      ROUND 4 (same day, after a3 was evaluated; arm `--arm a4`, opt-in,
      not yet trained): the far cap's speed gate ends 0.25 s after the
      learner's own contact (`--far-cap-brake-seconds`: a3 walked back from
      its shots at a raised cap), the cap is charged once a puck has lain
      2.5 s (`--dead-puck-cap-weight`; `--teacher-resting-end` stops the
      teacher's cap label there), drills at the front edge of reach and on
      the forward side rails (`--reach-edge-drill-fraction`) and on the back
      rail (`--back-rail-drill-fraction`), a cost per slow puck the learner
      sends to lie in a back-corner pocket (`--own-corner-weight`), and two
      anchor-zone limits (`--anchor-side-rail-open-y`: v4 leaves forward
      left-rail pucks, the teacher's cap strikes them;
      `--anchor-front-margin`: the teacher itself hovers behind front-edge
      pucks at 90 m/s^2 and stalled on 67% of them).
    - `shot_selector.py` - WHO PICKS THE SHOT ROUTE (2026-11-10). NumPy
      only, shared by the sim evaluator and the table runner.
      `ShotSelector` gives the request for each possession: `random`
      (training's uniform explicit draw, the table's `mix`), `free`
      (all-zero input, the network's own choice), a fixed route, or `auto`:
      free unless a route is under 15% or over 60% of the last 30 completed
      robot shots (then an explicit request; free until 9 shots; a uniform
      explicit request 15% of the time anyway). `RouteClassifier` reads
      each robot shot's realised route from the policy's own observation
      (puck fix, 30 ms slope, own mallet) with the reward's definitions: a
      side-rail bounce seen before the centre line, else the state at the
      line traced on through `rewards.predict_shot`; lost / stopped pucks
      are not counted. Training side: `train_neural_player.py
      --free-request-share P` (opt-in; in that share of the LEARNER's
      possessions there is no request, any aimed route earns the request
      bonus and none is penalised; the far seat stays explicit; routes
      chosen are logged as `status["routes"]`). Evaluator:
      `eval_human_proxy.py --shot-request random|free|auto` (+
      `candidate_routes` in every report). Table: `run_policy.py
      --shot-type free|auto` with `--shot-window/-floor/-ceiling/-min-shots/
      -explore`, `shot_request` / `shot_route` columns in ticks.csv, and
      `ai/bin/shot_route_replay.py <stamp>` to read a session back.
      MEASURED ZERO-SHOT: a3 and v4 were never trained with a free request
      and are NOT usable with one (about 90% right banks at 1% on target,
      a sixth of the goals); `auto` halves their goals. Keep `mix` for
      them; `free` / `auto` are for a checkpoint trained with the share
      (arm a4 has 0.5, not yet trained). Record: "Free shot requests" in
      `ai/recipes/table-faithful-20261110/README.md`. Tests:
      `tests/test_shot_selector.py`.
    - `run_names.py` - The `<major>.<minor>-<description>-<stage>` scheme,
      enforced by both trainers (see "Run names").
    - `perception.py` - The sim's tracker model: 6-frame slope estimator,
      back-projection noise, the IR blind spot and puck dropouts as a coast
      of up to 150 ms and then a frozen zero-velocity report.
    - `web/` - Browser-based visualization UI
  - `bin/` - Training, evaluation, diagnostics, the table
    - `train.py` - SAC curriculum training (legacy)
    - `train_tdmpc2.py` - TD-MPC2 pretrain stages (`--curriculum-stage`),
      vectorized envs; writes `runs/<run>/run.json`
    - `train_tdmpc2_fast.py` - Optimized TD-MPC2 (batched MPPI, all speedups, self-play)
    - `train_selfplay.py` - Self-play with TD-MPC2: TF32, 256 planner
      samples, CUDA graphs on both planners, the opponent mix, optional
      CushionBot demonstrations (`--demo-envs N --demo-until S`) with a
      behaviour-cloning term (`--bc-coef`), per-opponent W/L/D and the
      shaper's counters every 10k steps. `--run-name` is required and
      must follow the run-name scheme.
    - `run_full_pipeline.sh <major>.<minor>-<description>` - Pretrain
      (4 stages, 750k steps) then self-play (3M)
    - `hold_eval.py` - What a checkpoint does with a puck it has stopped:
      hold time, shot after the hold and its speed, possessions ended by
      the sim's relaunch. The number behind every 2.x/3.x decision.
    - `income_breakdown.py` - Reward per term (`stats["pay_*"]`) for the
      bot, the prior alone and the planner on the same table. Run it
      BEFORE changing a reward.
    - `jitter_eval.py` - Planner target change per tick with the puck at a
      standstill / away / in play (the smoothness-tax number).
    - `run_stats.py` - Trend of the shaper's counters over a
      `train_selfplay` log (first / middle / last windows).
    - `bench_planner.py`, `profile_selfplay.py` - Planner cost per config;
      where a self-play iteration spends its time.
    - `profile_loop.py` - Training loop profiler (per-component timing)
    - `eval_heuristics.py` - Tournament harness for the heuristic bots:
      each vs the scripted opponents, realistic sensing + DR, shared fixtures
    - `eval_policy.py` - A trained policy on the SAME terms (90 s games, same
      seed, same opponents) so its rows compare line-for-line with the bots'
    - `eval_human_proxy.py` - The "against people" headline: a candidate
      (checkpoint or `expert...`) on the robot body vs the human-proxy panel,
      64 x 60 s paired games per tier, live-like sensing/rules/heat. Goal
      share with a bootstrap CI, GF/GA per minute, concessions by route, and
      the panel's own play checked against the table sessions with people
      (`calibration.checks`). `--record <dir>/<name>` writes web replays.
      `--tier tables` plays the `table` / `table_plus` people (checked
      against `TABLE_TARGETS`); `--sim-profile table-20261029` plays in the
      table-faithful sim and adds `lift` to the report. The same flag is on
      `eval_fast_defense.py`, `eval_neural_player.py`,
      `eval_slow_control.py`, `eval_neural_fringe.py` and the suite
      `ai/recipes/expert-distill-20261018/suite.py`.
    - `eval_playability.py` - A candidate vs a proxy tier under a profile,
      scored by `airhockey/playability.py`; `--reference` puts a second
      candidate beside it, `--from-table-log <stamp>...` (and
      `--reference-table-log`) scores real sessions with the same function.
      Read-only on logs. A tick is the same thing in both: the table the
      policy decided on, then the command it sent. On v4 the sim under the
      profile reproduces the table's cap > 80 share (0.17 vs 0.13),
      reversals (39 vs 30 /min) and rms accel (27 vs 25 m/s^2); back-edge
      dwell does not transfer.
    - `eval_resting_puck.py` - The RESTING-PUCK GATES (2026-11-10; the
      table has no referee, so run them before any table session), library
      part `airhockey/resting_puck.py`. Three parts (`--parts`): `stall`, a
      puck placed at rest on a grid of the own half x mallet start (home /
      beside) x shot request for 10 s, stalled = never struck above 1.5
      and never left the half (no referee in these trials: a puck left out
      of reach is stalled), rates by zone / request / cell with Wilson
      CIs; `corner`, corner pucks touched per side x request (8 x 48);
      `games`, rest spells >= 1 s / >= 4 s on a reachable own-half puck
      against the `table` / `table_plus` people. PASS/FAIL lines against
      `--max-cell-stall` 5%, `--min-corner-touched` 46, `--max-long-rest` 0
      (`--strict` exits 1); `--reference`, `--sim-profile`, `--record` as
      elsewhere. Neither v4 nor v5a passes `stall`: both hover beside a
      puck in the forward strip (y 0.65-0.85) when the bank off the
      opposite rail is requested (right side + left bank: v5a 87-91%, v4
      27-40%). Tests: `tests/test_resting_puck.py`.
    - `eval_fast_defense.py` - First-attack defense benchmark; `--speed-min/
      --speed-max/--bank-fraction/--release-y-min/--release-y-max` re-tier
      it (defaults reproduce the original fixtures exactly)
    - `ring_test.py`, `geometry_sweep.py` (in `airhockey/`, 2026-11-18) -
      two more sequences for the tracking-test runner, started from the web
      UI's Motion limits panel (Hardware ON). The RING TEST holds and makes
      30 mm steps at five places and scans camera position and drive current
      (`SAMPLE <s> torque`) for a tone: it is what showed the servo loop
      oscillating at 18-21 Hz near the goal. The CALIBRATION SWEEP visits a
      6 x 6 grid and fits anchors, spool radius and cable stretch to the
      camera; its 2026-11-18 result was that the geometry is right to
      ~0.9 mm (spool radius 48.43 confirmed, stretch 0-0.3 mm/A, mallet
      angle 133.7-137.0 degrees across the table) and does NOT explain the
      slack in the far cables. Reports in `logs/follow_test/`.
    - `tension_sweep.py` (2026-12-06) - the TENSIONED calibration sweep,
      now behind the UI's "Run calibration sweep" (it replaced
      `geometry_sweep.py` there). Why: motor 3 is slack in front of the goal
      in every play session since 11-19, and the old sweep dropped slack
      points and read current as tension. At each of 7 x 7 points: record the
      currents and camera pose on arrival, wind in / pay out single cables a
      count at a time through the firmware's per-cable `TRIM` (reading the
      master's `AMPS` between steps) until all four pull 0.4-3 A, record,
      shorten along the STATIC TENSION PATTERN at that pose
      (`shared/cable_model.tension_ratios`: four cables, three DOF, so the
      tensions are a fixed pattern times a size -- in front of the goal
      cables 0 and 3 carry under half of 1 and 2, swinging ~0.25 per degree
      the mallet turns), record again, release. Plus slow vs play-speed
      (3 m/s, 30 m/s^2) arrivals in front of the goal and the first point
      repeated (spool slip). Fit: motor positions, per-spool radius,
      per-cable constants, one camera-angle offset, per-pose angle (held to
      the camera) and tension size; held-out folds as before; reports
      stretch per amp per cable. Changes nothing on the robot. Needs the
      firmware and master with `TRIM` / `AMPS`. Tests (simulated spring rig):
      `tests/test_tension_sweep.py`. Logs `logs/tension_sweep/`. NOT yet run
      on the table. Later (agreed with the user): firmware pretension per
      cable in proportion to that pattern.
    - `follow_test_rescore.py` - Re-judge a tracking-test CSV with the
      current scoring
    - `run_policy.py` - Drives the table from a policy: heuristic bots or a
      TD-MPC2 checkpoint (`--policy tdmpc2:<run>|latest`, via
      `airhockey/deploy.py`). Dry-run by default; `--live` moves the robot.
      DEFAULTS REPRODUCE TRAINING (planner iterations, the run's horizon,
      shot requests drawn per possession, the sim body's caps, 50 Hz, the
      policy paused 0.5 s after the puck is lost) and it prints a sim/real
      alignment block before the first live command, marking every
      DEVIATION (`--gentle`, `--plan 0`, `--accel-floor`, `--cmd-hz`...)
      and the two inherent ones (the opponent; no referee). Sheds stale
      camera frames with a warning; trusts the camera's own-mallet fix only
      when the loop is <=30 ms behind and the fix is within 300 mm of the
      controller's. Every session logs to `logs/run_policy/<stamp>.log`
      (all output) and `<stamp>.ticks.csv` (per tick: what the policy saw,
      the encoded obs, what it asked, what was sent, caps, lag, cost). The
      master keeps `logs/cdpr_master.log`; `play.sh` stamps a copy on exit.
    - `play.sh` - Turn it on and it plays: starts `cdpr_master`, the camera
      and `run_policy.py --live` in one command; Ctrl-C brakes and stops all.
      Its own flags: `--policy <spec>` (default `neural:latest`),
      `--difficulty <mode>` (`ai/models.json`), `--tension <mm>` (master pretension
      at ENABLE; default 0 = slack, the setting the tracking test
      validated), `--dry`, `--use-running-master` (do not start or stop a
      master; use the one listening); everything else passes to
      `run_policy.py`. Flags only, never environment variables. The live
      start takes up cable slack first (the master's `TAKEUP`;
      `run_policy.py --no-takeup` skips it), THEN measures the mallet,
      because winding in slack can slide it. The web UI's Start AI button
      runs this script.
  - `tests/` - Test suite. Run it with the SYSTEM python:
    `PYTHONPATH=ai:vision/bin:shared python3 -m pytest ai` (the venv's tensordict
    0.11 fails 5 TD-MPC2 tests; the system 0.13 passes).
    - `test_batch_physics.py` - Vectorized physics correctness tests
    - `test_validation.py` - Reward shaping equivalence and env consistency tests
    - `test_heuristics.py` - Bot prediction maths, the mm<->sim/action round
      trips, workspace and cap containment, and end-to-end play
    - `test_retrain_changes.py`, `test_run2_changes.py` - every reward term
      and env rule of the 2.x/3.x retrain pinned on scripted state
      sequences: the shot predictor, held gate, speed ramp, drive pay, shot
      clock, turnover, stuck relaunch, layout remap, deploy encoder
    - `test_cushion_bot.py`, `test_run_names.py`, `test_deploy.py`,
      `test_run_policy.py`, `test_follow_test.py`, `test_pi_smooth.py` -
      the demonstrator; the naming scheme and `trained_horizon`; encoder vs
      env parity; the runner's shedder, lag gate, caps and watchdog; the
      tracking test in virtual time; the planner smoothness flags
    - `test_human_proxy.py` - the benchmark person: reach to the centre line
      and drawn caps, camera-only input, reaction delay when defending but
      not for a planned strike, paired panels, untouched old kinds, the
      fast-defense defaults
    - `test_table_evaluation.py` - the table tiers (older tiers' draws
      pinned, planned rail, volley timing, serve), `--sim-profile`
      defaults and reporting, the lift tally, and the playability gates on
      scripted traces, including sim-trace vs table-log parity
    - `test_resting_puck.py` - the resting-puck gates on two scripted
      policies (one drives through the puck, one hovers beside it): zones
      and cells, rest spells, corner mirror pairs, the evaluator's
      pass/fail lines, JSON and replays
- `shared/` - Geometry shared by every control path. **Canonical.**
  - `cdpr_geometry.h` - Table frame, motor anchors, spool, paddle attachment,
    and the cable-length model (tangency + wrap). Included by `fw/` and
    `sw/bin/cdpr_master.cpp`. Physical facts go here; how a given controller
    drives a motor does not.
  - `cdpr_geometry.py` - Python mirror of the header (Python can't include
    a C header). Every Python consumer imports from here — never hardcode
    a geometry constant elsewhere.
    `PADDLES` / `ACTIVE_PADDLE` name each robot paddle's mass and marker
    heights; swapping paddles is that one word plus a web server restart.
  - `check_geometry.py` - Verifies the mirror matches the header constant
    for constant, AND that the C++ and NumPy cable models agree numerically
- `fw/` - Teensy 4.1 step/dir firmware. **All motion runs here.**
  - `include/cdpr_config.h` - Stepper specifics only (DIR levels, counts/rev,
    limits); geometry comes from `shared/`
  - `include/motion_profile.h` - The trajectory law: ONE velocity profile
    along the direction of travel, capping the MAGNITUDE of velocity and of
    its change. Deliberately free of `Arduino.h` so it can be compiled and
    exercised on the host. Replaced two independent per-axis trapezoids,
    which ran 41% over both caps on a diagonal and bent the path badly when
    the axes were unequal (80 mm off a 500x150 move).
    Also JERK-LIMITED: acceleration slews over `RAMP` ms rather than
    stepping on in one tick. The paddle is pulled 32.7 mm above the surface
    over a 50.4 mm radius, so it tips at about g*r/h ~ 1.5 g, and an
    instantaneous accel step both applies that moment impulsively and
    overshoots an elastic cable by up to 2x. Parameterised as a ramp TIME
    (jerk = aMax/ramp) so move shape survives a change of accel cap. Set at
    runtime: `RAMP <ms>` over serial. Cost at the 3 ms default is +7% on a
    500 mm move and +39% on a 25 mm one -- tune against the cable's measured
    ringing period, not from the bench.
    Also PATH-CONTAINED (2026-09-03): `motionProfileContain` clamps the
    cart's position to the box every tick and drops the outward velocity
    and acceleration on a clamped axis. Before, only the TARGET was clamped;
    a vector profile turning at speed has radius v²/a and swung 105 mm past
    the end rail at 12 m/s / 60 m/s² on the first live run of a learned
    policy. The simulator's profile body runs the same bounded law
    (`motion.advance(..., bounds=)`), so sim and firmware agree.
  - `test/` - Host tests for the pure-math parts. `make -C fw/test` builds
    and runs them; no Teensy involved. The one that matters is the step
    synchronisation check — it drives the real profile through the real
    cable kinematics and asserts no motor is ever owed more than the one
    step a tick can emit.
- `sw/` - Host-side support for the physical robot
  - `bin/cdpr_master.cpp` - Bridge: energizes the ClearPath servos, forwards
    commands to the Teensy over serial, serves TCP. Runs a DRIVE FAULT
    WATCHDOG (2026-09-02): a thread polls every drive's enabled/alert bits
    every 20 ms and, the moment one has shut down (overload, tracking, bus),
    disables all four and STOPs the Teensy, then answers every CMD with
    `ERR fault ...` until the next ENABLE. Before this, one overloaded
    motor stopped while the other three kept pulling. The Teensy has no
    feedback wire from the drives, so this is the only place it can live.
    `TAKEUP [taut_amps [max_mm]]` (2026-11-18) is the SLACK TAKE-UP: the
    first enable after the drives are powered jerks the shafts and leaves
    the cables slack, which used to be fixed by hand (enable, disable, turn
    the spools taut, enable). It energizes the drives, has the Teensy wind
    in one step pulse (0.38 mm) at a time (`SLACK <mask> <steps>`, firmware; same step/dir path
    and direction as TENSION) every cable whose drive current is still under
    0.3 A in magnitude (slack reads 0.0-0.16 A, 1.5 mm pretension ~1.3 A),
    and de-energizes them, so it ends where the manual procedure did and
    ENABLE is unchanged. Stops, drives disabled, on a drive alert, a current
    over 2.5 A, 150 mm without resistance, 120 s, or ANY byte from the
    client (closing the socket is the stop button). Only while disabled.
    `TRIM [c0 c1 c2 c3]` (2026-12-06) sets per-cable length trims in step
    counts (+-40, positive = longer; firmware `fw/include/cable_trim.h`,
    applied at 4 mm/s, one count only when that motor is caught up, cleared
    by CAL; host test `make -C fw/test`); `AMPS [n]` averages n current
    reads per drive. Both for the tensioned sweep.
    Host tests against a simulated rig: `make -C sw test`. NOT yet run on
    the table.
  - `bin/` - Standalone diagnostics: `test_motor`, `scan_motors`, `activate`,
    `retract_test`, `check_limits`, `calibrate` (passive encoder capture)
  - `bin/drive_gains.cpp` - Back up every drive's tuning (read-only, to a new
    directory), then `scale` one of KV/KP/KI/KFA or `restore` a backup. Writes
    need `--apply`, are computed from the backup so they cannot compound, are
    refused on an enabled drive or a serial mismatch, and are read back.
  - `drive_config/` - Those backups. `baseline-20261108/` is the original
    auto-tune; `ki-x0.5-20261108/` is an intermediate step;
    `ki-x0.35-20261118/` is the state the user called a good default.
  - `lib/clearpath.{h,cpp}` - Minimal ClearPath connect/enable/disable, plus
    drive parameter read/write and config save
  - `third_party/sFoundation/` - Teknic sFoundation SDK (patched for Linux, .gitignored)
  - NOTE: the host-side CDPR *motion* controller (`lib/cdpr.*`, `cdpr_server`,
    `cdpr_test`) was removed 2026-08-01. Motion is step/dir via the Teensy;
    that code duplicated it and had drifted out of sync.
- `hw/` - Physical design files: `stepper_breakout/` and `puck_led/` (KiCad),
  `mallet/` (printable mallet, see Hardware)
- `vision/` - Camera calibration and tracking (FLIR Blackfly S via Spinnaker)
  - `bin/` - `camera.py` (frame stream + back-projection helpers),
    `capture_intrinsics.py` (continuous, self-selecting ChArUco capture),
    `calibrate_intrinsics.py`, `check_intrinsics.py` (coverage +
    distortion-extrapolation audit), `calibrate_extrinsics.py`,
    `measure_anchors.py` (motor anchors from retroreflectors on the spool
    axes — supersedes `measure_motors.py`, which fitted ellipses to the
    spool top faces at an assumed height), `measure_motors.py`,
    `track_mallet.py` (mallet pose from its three markers, at the active paddle's heights),
    `calib_report.py`, `table_grid.py`, `gen_targets.py`, `snap.cpp`,
    `blobtrack.cpp` + `puck_stream.py` (200 Hz puck tracking — see below),
    `puck_markers.py` (the puck's four-corner marker square; pure geometry,
    no camera, `--selftest`), `mallet_stream.py`, `record_puck.py` +
    `fit_puck.py` + `plot_puck_fit.py` (puck system identification)
  - `calib/` - Solved intrinsics, extrinsics, marker and motor-anchor JSON
  - `Makefile` - Builds sFoundation library and control programs

### Fast puck tracking (200 Hz)
`bin/blobtrack.cpp` -> `build/blobtrack` runs the camera free-running and
streams BLOB COORDINATES rather than frames: at 200 Hz a 1440x1080 Mono8
frame is 311 MB/s down a pipe and puts Python in the hot loop. Thresholding
and centroiding happen in C++; `bin/puck_stream.py` decides which blob is the
puck, because that is a calibration question and calibration lives in Python.

Measured: 200 Hz at full 1440x1080, zero incomplete frames, worst inter-frame
gap 5.00 ms. Camera caps at 226 Hz.

FILMING A GAME FROM ABOVE (2026-12-09): the camera serves one program, so the
tracker saves the frames itself. `bash ai/bin/play.sh --film ...` sets
`BLOBTRACK_RECORD`, and blobtrack then also writes every second frame (100 fps,
`BLOBTRACK_RECORD_EVERY`) through an ffmpeg child to
`/mnt/x/videos/airhockey/camera-feed/play_<stamp>.mov`, with `.times` (seq and
t_us per recorded frame, dropped count on the last line) and `.blobs` (every F
line). Frames go through a ring to a normal-priority thread and are dropped,
never waited for. Measured on the camera alone and in `--dry`: 200 Hz kept,
worst gap 5.01 ms, 0 dropped, also at every frame; one ~20 ms gap when the
recording starts, before play. Not yet run in a live game. In the web UI it is
the "Film the overhead camera" checkbox above Start AI (`film` in the body of
`POST /api/robot/ai/start`).

Exposure/gain matter more than they look. 300 us keeps blur to ~1.5 mm at
5 m/s, but at 0 dB the puck marker peaks at 96 against a threshold of 90 and
was detected in 11% of frames. 12 dB of gain saturates it and the background
only goes 2 -> 5, because the scene is dark by construction. Defaults are
300 us / 12 dB / threshold 90 -> 100% detection.

Known blind spot: the IR ring's own reflection is ~92 x 103 mm at table
centre. The tracker coasts on the last velocity for up to 150 ms across it.

**Marker convention (changed 2026-08-26).** The PUCK carries FOUR
retroreflectors in a square 21.85 mm from its centre; a hand-held mallet
carries ONE dot. It used to be the other way round, and the reason for the
swap is that a player's hand wraps the mallet and hides whatever is stuck to
it, while nothing ever touches the puck. Three consequences: a dropout no
longer loses the puck, the reported centre is the centre rather than wherever
one sticker was placed, and four corners give ORIENTATION, so `record_puck.py`
now logs spin instead of leaving it to be inferred.

The puck is found by SOLVING the square (`puck_markers.py`), never by
averaging the corners: the mean of three sits 21.85/3 = 7.3 mm toward the
missing one, and at 200 Hz that step reads as 1460 mm/s of velocity that never
happened — appearing exactly when a corner drops out, i.e. correlated with
glare and with speed. Any three corners have an exact answer instead, because
the widest pair is the diagonal and a diagonal's midpoint is the centre.
Verified end to end through the real camera pose: position error stays at
~1 mm whether 4, 3 or 2 corners are visible (`puck_stream.py --selftest`).

The ROBOT mallet still carries its three markers (a centre plus two at 26.5 mm
radius) and is still found as a cluster — `MalletTracker(markers=3)`, which is
the default. Its 53 mm span is what keeps it from passing the square test, so
`SQUARE_TOL_MM` cannot be loosened much past 5 mm.

### Hardcoded goalie (DEMO — delete when a policy lands)
`airhockey/demo_goalie.py` + `bin/goalie_demo.py` + `tests/test_demo_goalie.py`.
Straight lines, elastic walls, point paddle. Deliberately isolated: nothing
else imports it, and it is meant to be deleted rather than refactored. The
tracking underneath it is the part that survives.
    python ai/bin/goalie_demo.py --dry-run   # tracks + predicts, commands nothing
    python ai/bin/goalie_demo.py             # moves the robot

SUPERSEDED by `airhockey/heuristics.py`, which is the same idea done against
measured physics and evaluated. Two differences worth porting if this file
outlives the transition. It reflects walls SPECULARLY, but the rail keeps 78.5%
of the normal component and 66% of the tangential, so the outgoing ray is 19%
steeper — a one-bounce prediction lands ~67 mm off, most of a mallet. And it
gates on CLOSING SPEED ("below 150 mm/s is drift, ignore it"), which is right
about rig wear and wrong about air hockey: a puck trickling at 100 mm/s next to
the net is a goal by geometry. Gating on predicted ARRIVAL TIME instead took
goals conceded from 0.10 to 0.04 per game.

## Key Design Decisions
- **Physics are general-purpose**: Support configurable camera delay, motor dynamics models, friction, restitution, etc. Goal is to closely match real-world behavior.
- **Control rate**: ONE constant, `dynamics.ACTION_HZ` (50 since 2026-09-06,
  was 100). The env default `action_dt`, curriculum episode lengths
  (written in SECONDS in `rewards.CURRICULUM`), both trainers, eval and
  `run_policy --cmd-hz` derive from it. 50 because the planner must answer
  inside a tick: `ai/bin/bench_planner.py` measured 6 MPPI iterations at
  12.6 ms eager / 6.3 ms under CUDA graphs on the 4090 (cost is launch-bound,
  samples are free); `PLAN_ITERATIONS = 6` for training and the table.
  Sensing latency is unaffected — the camera model ticks on its own 200 Hz.
  `PLAN_EVAL_MEAN = True`: eval and deploy execute the MPPI elite MEAN,
  not a sampled elite (local TD-MPC2 flag `plan_eval_mean`). Stock
  TD-MPC2 samples an elite even in eval mode; on a flat value landscape
  that is a random target every tick, which is what the 2026-09-05 table
  runs showed and the sim reproduces on a static scene. Halves the target
  jumps and doubled goals vs the goalie in sim.
  **Planning horizon** is per lineage: 5 steps (100 ms) for 1.x and 2.x,
  **8** (160 ms) for 3.x -- the change that let a strike from a standstill
  into the plan (2026-09-07). `policy_loader.trained_horizon` reads it from
  `runs/<run>/run.json` (both trainers write it), so eval and the table
  plan at what the run trained at. Until 2026-09-19 the loader listed only
  3.0-3.3 by name, so the `hold_eval` rows for 3.4-3.11 in `ai/RETRAIN.md`
  were measured at horizon 5; 3.11 re-measured at 8 (end of that file)
  shoots after 92-95% of its holds at 3.4-4.1 m/s.
- **Observation space**: Puck (pos + vel), own paddle (pos + vel), opponent paddle (pos + vel) — all in 2D — then a side flag, two cap ratios (constants since the band was pinned), the PREVIOUS ACTION (2026-09-03: needed for the smoothness term to be learnable from a frame), the SHOT TYPE REQUESTED (2026-09-06: one-hot bank-left / bank-right / straight, all zero = no preference; x = 0 rail is LEFT facing the far goal), and TIME ON SIDE (seconds since the puck last crossed the centre line, clipped at 5 s and divided by it). 22 dims; the previous action is three wide (x, y, accel fraction). Older 15-, 17- and 20-wide checkpoints load with their columns moved into place and zero weight on the new inputs (`policy_loader.OBS_LAYOUTS`, `load_checkpoint`). Camera delay is applied to observations to simulate real sensing latency.
- **Reward and env rules, current** (the self-play stage of
  `rewards.CURRICULUM` as of 3.11, 2026-09-14; the four pretrain stages
  keep their 2026-09-06 terms). `ai/RETRAIN.md` is the run-by-run record
  of how each rule was arrived at, 22 runs; this is where it stands:
  - Accel pinned at **40 m/s²** (`AGENT_DR_ACCEL_M_S2`; the drives follow
    it CLOSE in the tracking test), speed 12 m/s. The cap features stay in
    the observation as constants. Discount 0.995.
  - An ON-TARGET shot (`rewards.predict_shot` traces the puck through the
    measured lossy-wall model; once per possession) pays 30 + 1 per m/s,
    scaled by shot speed -- nothing under 1.5 m/s, full from 3 -- and a
    matching shot type pays 10. A shot or goal pays IN FULL only once the
    puck has been under control this possession (`control_gate`: under
    0.5 m/s within 0.2 m of the paddle for 0.3 s), **5%** otherwise
    (`patience_floor`). Goals +100 / -50.
  - The paddle's DRIVE at a held puck pays 0.25 x speed² per step from
    anywhere behind or beside it (0.15 m off the puck-to-goal line, 0.40 m
    back), 8 per possession: the strike's motion. Nothing else about the
    setup is prescribed -- the cushion, trap, hold and wind-up incomes
    still exist in `BatchRewardShaper` and are OFF.
  - The env is the referee: a puck on the robot's side for more than
    **3 s** (`batch_env.SHOT_CLOCK_S`), or dead there (1.2 s unattended /
    5 s attended), is TURNED OVER -- relaunched toward the opponent at
    **-50** (`STUCK_TURNOVER_PENALTY`). A per-step tax was tried first and
    was paid rather than avoided.
  - Hygiene: the accel fraction taxed 0.04 per step, smoothness 0.5 per
    unit of action change, home pull 0.05 while the puck is away, defense
    0.05 (was 1.0: it paid ten times the goals for every style and
    switched off whenever the puck was held -- why runs 1-7 never stopped
    it).
  - Opponent mix per episode: 60% a copy of itself on the robot's body,
    20% `sniper` (a scripted striker on a FREE body, 5-8 m/s shots), 20%
    `weak_goalie`; a shot type drawn per possession; 20% of episodes get
    sensing fuzz (the opponent's mallet hidden for 0.3-1.5 s spells, shown
    as the deploy encoder's fallback; 50-150 ms puck dropouts through the
    tracker's coast). `rewards.curriculum_env_kwargs` hands these to the
    env.
  - Result in sim (3.11, at its trained horizon 8): stops the puck in
    most possessions, holds ~0.9 s, shoots after 92-95% of its holds at
    3.4-4.1 m/s; games against itself are mostly draws. NOT yet run on
    the table.
- **Action space**: Target (x, y) position for the paddle, plus (run 2,
  2026-09-06, `action_mode="profile_a"`, 3 dims) the ACCEL CAP for this
  command as a fraction of the machine's (`BatchAirHockeyEnv.accel_fraction`,
  quadratic: slot -1 -> 5%, 0 -> 29%, +1 -> 100%); speed stays at the
  clamp. Under the accel tax the policies settle at a mean fraction of
  ~0.35, i.e. ~13 m/s², and ask for ~3 m/s² on most idle ticks. The
  reward taxes the fraction (`accel_cost_weight`), so a high cap is spent
  on strikes and saves, not on wandering -- heat is torque and torque is
  accel, and run 1 tripped a drive after 20 s of continuous traversal.
  On the table the accel rides on `CMD x y speed accel`; the master
  forwards it to the Teensy as ACCEL only when it changes. Older 2-dim
  checkpoints still load and play (`policy_loader.checkpoint_shapes`).
  The motor dynamics model converts the target to actual paddle movement.
- **Web UI**: Real-time visualization over WebSocket for debugging. Binds to 0.0.0.0 for access over Tailscale. Not used during training. Has instant/realistic physics toggle for manual play. Three tabs since 2026-11-18, each showing only its own controls (`data-tabs` on the sidebar sections):
  - **Robot** (opens here): *Play against the AI* -- a level from
    `ai/models.json` and Start / Stop AI -- and *Manual control* (Take up
    cable slack, Hardware on/off, pretension, click/follow), views, motor
    load, motion limits, tracking test. NORMAL OPERATION NEEDS NO
    TERMINAL: `cdpr_master` is started by whichever button needs it
    (`RobotSession.ensure_master`: `make -C sw build/cdpr_master`, launch
    detached at realtime priority when permitted, wait for the port; the
    error shows the master's last log lines, usually no Teensy or no motor
    power) and then stays up, idle with the drives off, until "Shut down
    motor controller" (only offered for a master the UI started; pid in
    `logs/ui_master.json`) or until it has gone 10 minutes unused (no AI,
    take-up, Manual control or TCP client; `MASTER_IDLE_S`,
    `shut_down_idle_master`, 2026-11-29), so it does not sit at realtime
    priority holding the USB devices. The UI's wording calls it the motor controller.
    `airhockey/robot_session.py` does the actions: take-up is the master's
    `TAKEUP` on a short-lived connection; the AI is `ai/bin/play.sh --difficulty <level> --tension
    <mm> --park home` as a child process (`--use-running-master` when a
    master is listening; its PRETENSION is then set first; `--park home`
    so Stop AI returns the mallet to HOME, which `run_policy` now waits
    for before disconnecting), output in
    `logs/ai_session.log`, pid in `logs/ai_session.json` so a restarted
    server still finds and can stop it. Stop is SIGINT to its process
    group, i.e. Ctrl-C. When a session ends on a master it did not start,
    the UI sends DISABLE (the runner alone leaves the drives holding). One at a time, and never while a tab holds the
    hardware. Routes: `GET /api/robot`, `POST /api/robot/takeup[/stop]`,
    `POST /api/robot/ai/start|stop`, `POST /api/robot/master/stop`; the two that start motion need
    `{"confirm": true}` in the body (sent by the buttons; there are no
    confirmation dialogs, by the user's choice). `web/robot.js` is the
    client. Whether a master is running is read from `/proc/net/tcp`,
    never by connecting (the master serves one client).
    REALTIME PRIORITY (2026-11-19): the policy loop, the camera tracker and
    the motor controller ask for SCHED_FIFO 40 (`play.sh`,
    `robot_session._launch_master`) and run at normal priority, without
    failing, when the SERVER that starts them lacks the account's rtprio
    limit. That limit is set at login (`/etc/security/limits.d/
    99-airhockey.conf`, created 2026-11-10), so a server started from an
    older shell, the desktop session or an AI assistant's shell has 0. On
    2026-11-19 a server restarted that way ran every session at normal
    priority: another project's batch job (8 cores for ~6 min every 15)
    stretched single policy ticks from 3 ms to 20-50 ms, 2-9% of ticks
    were more than 30 ms late in those minutes, and v4.3.12 conceded 0.56
    goals a minute in them against 0.11 otherwise. ALWAYS (re)start the
    server with `bash ai/bin/restart_server.sh` (a fresh login through
    `ssh localhost`, refuses while the table is in use). `/api/robot`
    carries `realtime`, `master_realtime` and `master_usb_lost` (2026-11-22:
    the serial devices a running master holds although they were unplugged;
    it opens them only at start, so it times out on every command after a
    USB drop. The next button that needs a master shuts such a master down
    and starts a fresh one, `_replace_dead_master_locked`) and the Robot tab shows a
    timing warning when either is false; a controller started without the
    permission keeps normal priority until it is shut down and started
    again. `lag_ms` in ticks.csv DRIFTED upward 0.4-0.55 ms a minute in
    every session until 2026-11-19 (camera clock against the PC's, 7-9
    ppm; the offset was taken once at the first frame): in older logs read
    its spikes above the running median, not its level. `LagMonitor` now
    follows the drift (reference down at once, up at most 100 ppm).
    THE NETWORK RUNS ON THE GPU ON THE TABLE (2026-11-19; `run_policy.py`
    default for `neural:`, `--device cpu` forces the CPU, CPU fallback when
    CUDA is missing or fails, also in mid-session with flag
    `neural_gpu_lost`; `neural_deploy.inference_device`). Realtime priority
    removed the waiting for a core (late ticks in a burst minute 3-4.5% ->
    0.2-1.7%) but not the rest: a stand-in loop at SCHED_FIFO, pinned,
    never kept off its core, with the clock at 5 GHz, still took 14-20 ms
    (p99) for the forward pass during that job's bursts, because the pass
    reads 23 MB of weights and the other job was allocating 12 GB (TLB
    shootdowns on the loop's own core up 30-fold); a loop over a few kB was
    not slowed at all. On the GPU the same pass is 0.3-0.9 ms, 3-5 ms p99,
    6.5 ms worst through the bursts, 3.5 ms on the first call after 30 s of
    quiet; outputs differ by 2e-7. Not yet played on the table this way.
  - **Simulation**: play by mouse or watch checkpoints.
  - **Recordings**: two kinds, kept apart. SIMULATED GAMES
    (`ai/recordings/*.json`, replayed on the page's table) are listed by
    `airhockey/recording_index.py`: each entry says who played blue (the
    robot's end, bottom) and red, what kind of game it was, and files under
    the registered model version when the checkpoint is one, else the
    run; entries are cached in `logs/recordings_index.json` and built off
    the event loop (3,000 files used to be parsed on it). The loaded game
    gets an info card, a running score and a legend. TABLE SESSIONS (the
    real robot's logs) open in the session viewer, mounted at `/sessions/`
    (`replay_server.py`, still standalone on 8422; `ai/REPLAY.md`), whose
    list shows date, length, model version, caps and live/dry.
  - **Camera view** (`vision_service.py`) identifies three things and labels
    each in the overlay: the ROBOT paddle (3-marker cluster), the PUCK (its
    four-corner square, drawn at the true 40.7 mm radius with a spoke to each
    claimed corner) and the PLAYER's mallet (a lone blob). All three come out
    of ONE pass of thresholding and connected components — `track_mallet.
    locate()` takes a `cands=` argument so the frame is only labelled once.
  - In **control** mode the canvas draws the camera puck and player mallet
    (`cam_puck_*` / `cam_player_*` in the frame message, sim coordinates via
    `dynamics.table_mm_to_sim`). Deliberately never in sim mode: two pucks on
    one canvas with no way to tell which one the game believes in.
  - The camera is never started automatically — one process at a time can
    hold the Spinnaker device, so the UI holding it would break
    `record_puck.py`, `blobtrack`, and every other vision tool.
- **Recording**: Save game trajectories at intervals during training for later visual replay. Columnar JSON format for ~78% size reduction. Includes per-frame reward and cumulative reward.

## Model versions (neural player)
`v<major>.<study>.<model>`: major = a large or architectural change, study =
goes up each time a person or an AI session finishes a study and trains from
it, model = the models trained within that study. `ai/models.json` is the
registry (version -> run directory, parent, `latest`, the difficulty modes);
`ai/MODELS.md` is the readable table with the old names; `airhockey/models.py`
resolves names (`neural:latest`, `neural:v4.1.2`) and prints the next free
version (`PYTHONPATH=ai python3 -m airhockey.models next study`). Register
every new neural model there and do not invent other names.

A DIFFICULTY MODE is a model plus an acceleration limit for its body
(2026-11-18). The limit clips the commanded accel cap and the guard's
braking; inputs and other outputs keep the model's trained units. One rule
in three places: `run_policy.py --accel` (table), `train_neural_player.py
--body-accel` (training; recorded in run.json and picked up by
`checkpoint_environment`, so evaluators given `--environment-from <that
checkpoint>` build the limited env), and `neural_coordinates.limit_cap`.
The older behaviour of `--accel` on the table (rescaling the model's units)
halved v4.1.2's goal share at 60 m/s^2 in sim. Launcher:
`ai/recipes/table-faithful-20261110/finetune.py --arm accel --body-accel N`.
Modes as of 2026-11-18: `max` = v4.1.2, `hard` = v4.1.2 clipped to 60,
`medium` / `easy` / `beginner` = v4.2.0 / v4.2.1 / v4.2.2, which are v4.1.2
continued under a 40 / 25 / 15 m/s^2 body limit (sim goal share 97 / 90 /
81% against the table people; clipped v4.1.2 at those limits 94 / 72 / 49%).
None of v4.2.x has been on the table; results and caveats in `ai/MODELS.md`.
A mode may carry a `note` (shown under the UI's level selector) and any key
is a level: 2026-11-19 added `new` = v4.3.12, the best checkpoint of the
v4.3 study, at full strength (played 38 minutes on the table that evening:
about level with `max`); 2026-11-20 added `calm` = v4.4.14 (self-play line,
simulation only). `latest` and `max` stay v4.1.2.

THE v4.3 STUDY (2026-11-19, record: "Round 5" of
`ai/recipes/table-faithful-20261110/README.md`, results `ai/MODELS.md`).
On the table v4.1.2's possessions end in a shot 50% of the time (83% in its
training sim); the commonest loss is the rebound off its OWN BLOCK leaving
at 1-2 m/s with the mallet behind it (it recovers a third of the rebounds
under 2 m/s, 70% in sim, and never chases one above ~1.5 m/s). The sim
profile `table-20261119` (compliant mallet, calibrated on those rebounds)
reproduces this. Trainer options added or first used, all opt-in:
`--defense-followthrough-fraction` (block-only defense drills that go on
after the block), `--slow-exit-penalty`, `--unproductive-return-penalty`,
recovery drills at higher speed with `--recovery-persistent-bias`
(`--recovery-min/max-speed`, `--recovery-fraction`), and `finetune.py
--trainer-arg=<token>` to pass any of them. LESSONS: (1) at this lineage's
fine-tune step (lr ~8e-6, KL 0.02, 164k samples per update) checkpoints 40M
steps apart differ more than arms do; evaluate snapshots on 2-3 seeds and
register the snapshot, not the last file (`"file"` in `ai/models.json`).
Three times the batch (`--n-envs 3840 --workers 15`) held a gain that the
small-batch runs lost, and kept improving (v4.3.12). (2) Rewards alone did not teach taking control of a
puck moving away (0-1 of 128 in the drill, every model): the gain is more
chasing and softer blocks. (3) `--roam-weight` (a difficulty model that
stands out from its goal) changed nothing in three tries; v4.3.7 is not a
difficulty model. Delaying the camera's view does make a full-speed bot
beatable in sim (+60 / 120 / 200 ms: 80 / 57 / 47% goal share) but is not
in the runner.

JUDGE THE OFFENSE BY SHOT QUALITY, NOT GOALS PER MINUTE (the user,
2026-11-19): wanted is a robot that takes the time to control the puck and
then makes a fast shot on target, consistently, not one that rushes. The
measures ("Round 6" of the recipe README): share of shots struck from a
controlled puck (v4.1.2 16%, v4.3.12 26%), first touch to shot (0.6-0.75 s),
on-target rate (51% / 67%), and controlled fast on-target shots per 100
possessions (5 / 14). Round 6 / `v4.4.0` (`finetune.py --arm selfplay`):
80% full games, of them 75% against the learner's own snapshots and 25%
against the simulated people, no teacher and no fixed older networks, no
imitation; `--game-shaping-scale 0` makes a game pay goals, the physical
costs and the anti-stall rules only (drills keep their rewards). Before it,
self-play was ~4% of all experience.
RESULT (`v4.4.1`, 271M steps, stopped): at 101M steps about v4.3.12 with
fewer pucks given away (registered file); after that the aim moved out to
the edge of the goal, where the sim had no posts (shots that fit between the
posts 69% -> 55%, wide misses 24% -> 34%, goals per shot unchanged). Hence
the posts profile above; `v4.4.2` is the same arm under it. First touch to
shot did not move (0.77 s): the simulated people concede to a third of all
shots however struck and rarely score, and the learner's own copy concedes
once in ten minutes, so goals alone pay for shooting often, not for
preparing. Two copies of this robot score on each other ~0.1 times a
minute; 95% of the goals in that arm come from the quarter of games against
people.
DOES A PREPARED SHOT PAY? NOT ESTABLISHED (an earlier note here said it
scored 1.4 times as often on the table and blamed the simulated people's
defence; that was three November sessions). Shots of 4 m/s or more, from a
controlled puck / at a moving one: October, v4 against the two people the
`table` tiers are modelled on, 20% / 24% go in; November, v4.1.2, 42% / 31%;
sim, 24% / 24% (1,800 shots). The simulated people defend like the October
people (an on-target fast shot goes in 25% on the table, 32% in the sim);
November's defending was looser (35-57% by session) and the logs do not say
who played. So goals alone do not teach preparing the shot and the table
does not show that they should: pay for it directly if that style is
wanted. `HumanTier.guard_scatter_m` (opt-in, unused) plus a weak
`anticipation` reproduces the November numbers. `v4.4.2` (posts): the aim
held to 150M steps and drifted again after (shots between the posts 67% ->
61% at 252M, goals per shot unchanged). `--game-prepared-shot-weight W`
(opt-in) is the one payment kept in games: W for an on-target shot struck
from a captured puck, ramped with speed to 6 m/s. W = 100 (`v4.4.3`) moved
nothing against people; W = 300 (`v4.4.4`, half a goal) gave 40% of shots
from a controlled puck (30%), 25 prepared fast on-target shots per 100
possessions (17), first touch to shot 0.85 s (0.75), and twice the goals
conceded to the simulated people (0.27 a minute). THE SELF-PLAY ARM LOSES TO
v4.1.2 HEAD TO HEAD with or without the payment (9-16, 8-17; v4.3.12 wins
12-8): its only robot opponents were its own six latest snapshots. `v4.4.5`
adds v4.1.2 and v4.3.12 as fixed opponents (`--opponent-reference`, a
quarter of the games): level with v4.1.2 (20-18), prepared shots kept. The
goals v4.4.4 / v4.4.5 concede (0.27-0.30 a minute to the simulated people,
v4.1.2 0.32, v4.4.2 0.14) are mostly through the MALLET LIFT: taking
control of a fast shot means braking under it, and the arm's
`--no-selfplay-lift` had the learner's lift off in three quarters of its
games. `v4.4.6` turns it back on (`--selfplay-lift`): 37-43% of shots from
a controlled puck, 72-73% on target, 28-31 prepared fast on-target shots per
100 possessions (v4.1.2 6, v4.3.12 12), 0.22 conceded a minute, level with
v4.1.2, calmer motion than v4.1.2 on every playability line. BUT NOT FOR THE
TABLE: it hovers 0.35 m behind a puck lying at the front edge of its reach
(4-5% of resting pucks left, v4.3.12 0.4%), dithering until the load
reaches the shutdown level (3 of 256 rigid-sim games, each a 0-0 game;
v4.1.2 does the same in 1 of 128). `v4.4.7` adds the drill for those pucks
(`--reach-edge-drill-fraction 0.3`): by 202M steps (the registered file)
the front edge is fixed (forward zone 13% -> 0.4% of placed pucks left, all
zones 1.3%, v4.1.2 1.0%), shot quality is the best yet (47% of shots from a
controlled puck, 75% on target, 36 prepared fast on-target shots per 100
possessions), level with v4.1.2 head to head, load peak 0.92. STILL NOT FOR
THE TABLE: in 2 of 64 games against the simulated people a puck came to
rest against the right rail at mid depth and lay there to the end of the
game (43 s, 56 s); the stall map's placed rail pucks do not show it
(7-9% left, v4.1.2 4-7% with no such spell).
THE NIGHT OF 2026-11-19/20 (v4.4.8-v4.4.14; record: the last sections of the
recipe README). (1) CALM DEFENDING, asked for by the user after the table
showed half the goals v4.1.2 / v4.3.12 concede going in off or under their
own moving mallet and none of the 15 m/s^2 beginner's: the motion charges
multiplied outside the learner's own possession (`--defense-motion-scale 4`)
did little; times 25 while a shot is incoming (`--incoming-motion-scale 25`)
took the forward lunge on fast shots from 91 mm to 16-28 (v4.1.2 150, the
beginner on the table 20) with shots as hard (6.6-6.7 m/s on target) and
the same goals conceded (fewer through a lift, more clean). (2) THE HOVER
BESIDE RAIL PUCKS came from the drills' hot starts: a third of them start
at 0.75-0.94 of the load limit, where a stay by the right rail trips motor
0's fast limit (12000 against 600 for leaving the puck), and without the
rail anchor the arm unlearnt striking right-rail pucks, cold ones too
(v4.4.2 10% -> v4.4.10 67% never touched; v4.3.12, with the anchor, 1%).
Starting side-rail drills at loads <= 0.6 (`--edge-drill-max-load 0.6`,
v4.4.13) brought it back in 50M steps with no imitation (11% / 14% right /
left; rest spells 10 -> 1 in 448 games). Tried and WORSE: a drill with the
mallet level beside the puck (`--rail-rest-drill-fraction`, v4.4.8), the
approach potential (`--edge-approach-weight` 30: nothing; 1000: harm). The
real drive telemetry agrees with the load model by the right rail (motor 0
holds at 0.92 of its limit there), so the model is not the fault. (3) THE
GATE'S 64 GAMES CANNOT SEE A REST SPELL THAT HAPPENS IN 1-3% OF GAMES: run
`eval_resting_puck.py --parts games` on 3 more seeds (448 games), and test
the deployed policy on the edge drill's own states by side and load
(scratch `drilldet.py`); checkpoints 50M steps apart still differ a lot on
this (v4.4.14: the weakness moved to the left rail at 101M and 202M, with
15 long spells in 448 games, and was nearly gone at 303M). The same start
for every edge-of-reach drill puck (`--fringe-drill-max-load 0.6`, v4.4.14)
fixed the front edge in 200M steps (8.7% -> 0.2%). `v4.4.14` at 303M is
the best all-round snapshot and the UI level `calm`: 45% of shots from a
controlled puck, 73% on target at 6.7 m/s, 0.18 conceded a minute, 22-15
against v4.1.2, lunge 25 mm, load peak 0.84, placed resting pucks left 0.9%
(v4.1.2 1.0%), no puck left longer than 5.6 s in 448 games; left-rail
practice pucks are still left 29% of the time from cold. Not yet on the
table. RUN THE RESTING-PUCK GATES ON EVERY
SNAPSHOT OF THIS LINE; the shot-quality table does not show a stall.
Record: the last sections of the recipe README.

## Run names
The scheme below is for TD-MPC2 runs only.
`<major>.<minor>-<description>-<stage>` (e.g. `3.3-turnover-selfplay`):
major = a new lineage (action space, observation layout, horizon, model),
minor = a recipe change resumed within it, stage = curriculum stage or
`selfplay`, `-<step>k` for a pinned snapshot. `ai/RUNS.md` is the registry
with each run's parent; `airhockey/run_names.py` enforces it in both
trainers; `python -m airhockey.run_names <major> <description> <stage>`
prints the next free name. Pre-scheme names (`runN_selfplay`) are symlinks.
Every run directory carries a `run.json` (horizon, action rate, model size,
parent) that `policy_loader.trained_horizon` reads; a pinned snapshot is a
directory whose `agent.pt` is a symlink to one of the run's
`agent_step_*.pt` files. `runs/` is not in git; the machine at the table is
the only copy of the checkpoints.

## Commands

All commands run from the REPO ROOT — do not `cd`. Keeping one working
directory means unrelated commands can be pasted back to back.
```bash
# Install
pip install -e "./ai[dev]"

# Run visualization server (on the table's PC use ai/bin/restart_server.sh instead)
PYTHONPATH=ai python -m airhockey.server

# Run tests
pytest ai

# Run full training pipeline (pretrain + self-play)
bash ai/bin/run_full_pipeline.sh 4.0-<description>   # runs named <major>.<minor>-<description>-<stage>

# Run SAC curriculum training
python ai/bin/train.py --curriculum

# One pretrain stage of the TD-MPC2 curriculum
python ai/bin/train_tdmpc2.py --curriculum-stage contact --steps 150000 --run-name 4.0-<description>-contact

# Self-play, resumed within the current lineage (3.x = horizon 8). Logs go to
# logs/<run>.log by convention; the trainer prints per-opponent W/L/D and the
# shaper's counters every 10k steps. ~1 h per 1M steps on the 4090.
python -m airhockey.run_names 3 <description> selfplay          # the next free name
python ai/bin/train_selfplay.py --resume runs/3.11-shot-ramp-selfplay/agent.pt --steps 1000000 \
    --n-envs 32 --model-size 5 --horizon 8 --run-name 3.12-<description>-selfplay \
    --record-freq 50000 --opponent-update-freq 50000 > logs/3.12-<description>-selfplay.log 2>&1

# Checkpoint diagnostics in sim (~10 min each at the defaults; they print the
# planner settings they used, horizon included)
python ai/bin/hold_eval.py 3.11-shot-ramp-selfplay                 # stop / hold / shoot / referee, per opponent
python ai/bin/income_breakdown.py 3.11-shot-ramp-selfplay          # reward per term: bot vs prior vs planner
python ai/bin/jitter_eval.py 3.5-shot-clock-turnover-selfplay 3.11-shot-ramp-selfplay
python ai/bin/run_stats.py logs/3.11-shot-ramp-selfplay.log        # a run's counters, first / middle / last

# Fast trainer (batched MPPI, auto-curriculum); older entry point
python ai/bin/train_tdmpc2_fast.py --curriculum --steps 5000000

# Profile training loop components / the planner
python ai/bin/profile_loop.py
python ai/bin/profile_selfplay.py --run 3.11-shot-ramp-selfplay --n-envs 32
python ai/bin/bench_planner.py --run 3.11-shot-ramp-selfplay --compile

# Heuristic-bot tournament (the non-ML baseline a policy has to beat)
python ai/bin/eval_heuristics.py
python ai/bin/eval_heuristics.py --bots goalie,striker --opponents random
python ai/bin/eval_policy.py 3.11-shot-ramp-selfplay --iterations 6   # a checkpoint on the same terms

# Against people (sim): club + elite human-proxy panels, ~40 s CPU per tier
python ai/bin/eval_human_proxy.py runs/rail30-100-20261001-v1/agent.pt
python ai/bin/eval_human_proxy.py expert --tier club --record ai/recordings/expert
# The two people who played v4, in the table-faithful sim (lift events reported)
python ai/bin/eval_human_proxy.py runs/teacher-calm-20261018-v4/agent.pt --tier tables --sim-profile table-20261029
# Playability gates: candidate | reference | the same gates from real sessions
python ai/bin/eval_playability.py runs/teacher-calm-20261018-v4/agent.pt \
    --reference runs/rail30-100-20261001-v1/agent.pt --tier table --sim-profile table-20261029 \
    --from-table-log 20261029-182715 20261029-183722 --reference-table-log 20261019-213539
# Resting-puck gates (stall map, corner pucks, rest spells in games); ~8 min per candidate on 2 CPU threads
python ai/bin/eval_resting_puck.py runs/<run>/agent.pt --reference runs/teacher-calm-20261018-v4/agent.pt \
    --sim-profile table-20261029
# Fast defense at human speeds (defaults = the original 10-18 m/s fixtures)
python ai/bin/eval_fast_defense.py expert --output logs/fd-human.json \
    --speed-min 3.7 --speed-max 10 --bank-fraction 0.5 --release-y-min 1.0
```

## Hardware
- **Motors**: all four nodes now use `CPM-SCSK-2331S-RLNA`, following the
  user-reported replacement of nodes 0/2 on 2026-09-29. These are the same
  parts previously installed at 1/3: 620 oz-in (4.38 N·m) peak, 2580 rpm,
  800 encoder counts/revolution. Previously 0/2 were 2331P-ELNA, 6400 CPR.
- **Step input**: still 800 pulses/revolution, independently of encoder CPR.
  `shared/motor_hardware.h` defines the installed profile; `ClearPath::enable`
  reads every model, encoder resolution and step-input density and refuses
  mismatches before energizing any motor. New drive configuration must match
  the existing ClearView step/dir settings. Source changes do not program
  ClearView nonvolatile settings or establish direction/mechanical calibration.
- **Limits**: speed ceiling remains 12 m/s and firmware acceleration ceiling
  120 m/s². Existing policy sessions retain their explicit caps (v3: 60 m/s²).
  The old 2.19 N·m workspace force calculation is historical; no new force
  envelope has been measured and no limits were increased for the replacement.
- **Thermal model**: `ai/recipes/motor-load-20260929.json` is the new default,
  using same-part drive limits/time constants from nodes 1/3. Position-specific
  current coefficients remain provisional historical priors, not a post-swap
  fit. Fresh drive RMS telemetry overrides the live fallback. The September 20
  recipe and existing checkpoints/logs are preserved for historical analysis.
- **Shaft**: Ø9.5 mm (3/8"), 3 mm keyway, key 3×3×10 mm not supplied
  (McMaster 96717A086). Teknic's manual explicitly recommends circumferential
  clamping over set screws.
- **Communication**: SC4-Hub (USB) -> sFoundation C++ API -> motors via proprietary serial
- **Power**: 24-75V DC supply
- **Drive gains (2026-11-08)**: the original auto-tune held a self-sustained
  ~16 Hz oscillation on motors 1 and 3 with the 370 g paddle. All four drives
  were left at KI x0.35 of baseline (1163/1706/2035/1393), which removed it
  and cut median overshoot from 9.6 to 3.3 mm on that paddle. This has NOT been
  tested on the standard paddle. Gains are non-volatile on the drive, and the
  x0.35 state has no saved snapshot: recreate it with `drive_gains scale`.
  2026-11-17: the baseline was restored (`drive_gains restore ... --apply`,
  just before session `20261117-202103`), so the drives may NOT be at x0.35
  now. Since 2026-11-10 the mallet rings at 21-22 Hz along x near the robot's
  goal (camera, 14-30 Hz rms: 0.4-0.5 mm in October, ~1.1 mm at x0.35 in
  November, ~2.0 mm after the restore). Cause not found; the commands carry
  no such content, so it is mechanical or in the drive loop, not the policy.
  2026-11-18: the ring test at baseline gains showed motors 0 and 1's
  CURRENT oscillating 1-3 A at 18-21 Hz while holding near the goal (and
  motor 2 holding ~5.7 A there at 2 mm pretension, which tripped its RMS
  limit): the servo loop is in the ring. KI x0.35 was re-applied that
  evening (1163/1706/2035/1393, read back) and cut the ring 3-4x ("way
  less vibrating"); snapshot `sw/drive_config/ki-x0.35-20261118`. KV x1.3
  and x1.6 on top were marginal. The drives were LEFT at KI x0.2 of baseline
  (665/975/1163/796, KV at default) as a trial the user had not judged;
  `drive_gains restore sw/drive_config/ki-x0.35-20261118 --apply` goes back.
  STANDARD GAINS AT EVERY START (2026-12-09): on 12-06 and again on 12-09 the
  drives were found back at the baseline auto-tune days after KI x0.35 had
  been written and read back (what resets them is not established; possibly
  switching the motor supply off). `cdpr_master` therefore compares all four
  drives with `sw/drive_config/ki-x0.35-20261118` when it starts and before
  every ENABLE / TAKEUP, rewrites KV/KP/KI/KFA where they differ (WARNING in
  `logs/cdpr_master.log`) and refuses to start or enable if a drive's serial
  is not the saved one or a write does not hold (`sw/lib/standard_gains.*`,
  `--gains <backup-dir>` for another set, `--gains none` to skip). To change
  the standard, change `STANDARD_GAINS_DIR` in `sw/bin/cdpr_master.cpp`; a
  gain written with `drive_gains` alone is overwritten at the next start.
  The camera pose was recalibrated the same evening (2026-11-18 21:53): the
  table markers had drifted 9-12.5 px (13-18 mm) since October, so every
  table session from some point in that span until then saw the puck that
  far from where the mallet's step counts put it.
- **Paddles**: `standard` (170 g), `heavy` (370 g) and `printed` in
  `shared/cdpr_geometry.py`. `printed` is `hw/mallet/bin/gen_printed_mallet.py`
  and carries DESIGN values (98 g, markers 68.10/37.30 mm), not measurements.
  It balances its centre of mass on the 30 mm spring plane and has four side
  marker recesses, of which only two adjacent ones may be taped. The active
  profile is `standard`.
- **Mallet jumping**: unresolved and its cause not measured. A paddle tips at
  about g*r/|cable height - COM height| regardless of mass, which is why the
  printed mallet moves mass rather than adding it. It played live for a few minutes on 2026-11-08 (`logs/run_policy/20261108-1606*` and `-1608*`), and no assessment is written up.
- **Pretension**: the master and web UI accept 0-6 mm (UI default 1.5). Slack
  let cables come off the spools at 60 m/s²; 3 mm stopped that but idles
  motors 0/2 at ~2.5 A, so step up toward 6 mm while watching heat.

## Commands (hardware)
```bash
# Build everything
make -C sw                       # sFoundation SDK first time, then binaries
make -C vision                   # snap (Spinnaker capture)
pio run -d fw                    # Teensy firmware
pio run -d fw -t upload          # flash it
make -C fw/test                  # host tests for the motion profile
make -C sw test                  # host tests for the master (no SC-Hub, no Teensy)

# Day to day: everything is a button in the web UI (port 8420; the server is
# normally left running). START OR RESTART IT WITH ai/bin/restart_server.sh,
# never by hand: it must come from a fresh login to carry the realtime limit.
bash ai/bin/restart_server.sh                 # refuses while the table is in use
bash ai/bin/restart_server.sh --wait-idle 60  # waits for a minute of idle table first
# Start AI runs play.sh: starts cdpr_master if none is running, takes up cable
# slack, measures the mallet, enables and plays. Take up cable slack and
# Hardware start cdpr_master themselves too. The same from a terminal:
bash ai/bin/play.sh --difficulty easy --tension 1.5

# Play with the trained policy (from the repo root)
# Defaults reproduce training; the runner prints a sim/real alignment block
# and marks every DEVIATION. Flags only, no environment variables.
bash ai/bin/play.sh --policy tdmpc2:3.11-shot-ramp-selfplay --gentle   # FIRST run of a new checkpoint
bash ai/bin/play.sh --policy tdmpc2:3.11-shot-ramp-selfplay            # as trained
bash ai/bin/play.sh --policy tdmpc2:latest --dry                          # camera + policy, commands nothing
bash ai/bin/play.sh --policy tdmpc2:latest --tension 1.5                  # master pretension, mm (default 0)
python ai/bin/run_policy.py --policy tdmpc2:latest --opponent   # dry-run, no master

# Puck tracking / goalie demo
vision/build/blobtrack --probe                  # report achievable frame rate
python vision/bin/puck_stream.py                # live puck position at 200 Hz
python vision/bin/puck_stream.py --raw          # every surviving blob
python ai/bin/goalie_demo.py --dry-run          # goalie, commands nothing

# Motors. These are MUTUALLY EXCLUSIVE — pick one. Every one of them calls
# PortsOpen on the same SC-Hub USB port, and a second process trying to open
# it just errors. Running activate "alongside" cdpr_master does not work.
#
#   activate     manual: energize by hand, no TCP. ENTER toggles all four,
#                q is the emergency stop, and it de-energizes on exit, so it
#                must STAY RUNNING for the motors to stay on.
#   cdpr_master  everything driven over TCP (web UI, ai/bin/goalie_demo.py).
#                It opens the port itself and energizes on ENABLE, so it does
#                NOT want activate running. Ctrl-C is the stop here, and a
#                second Ctrl-C forces the exit.
#   test_motor   standalone single-motor check.
#
# Nothing moves until commanded, whichever you pick.
sw/build/activate                # ENTER toggles all four
sw/build/cdpr_master             # TCP 8421 -> Teensy bridge; use ALONE
sw/build/test_motor              # or: sw/build/test_motor /dev/ttyACM0

# Drive tuning. Needs the SC-Hub alone: stop cdpr_master and activate first.
sw/build/drive_gains sw/drive_config/<new-dir>                       # back up, read-only
sw/build/drive_gains scale sw/drive_config/baseline-20261108 KI 0.35 # dry run; add --apply to write
sw/build/drive_gains restore sw/drive_config/baseline-20261108       # dry run; add --apply to write

# Printable mallet (pip install manifold3d trimesh numpy)
python hw/mallet/bin/gen_printed_mallet.py --cable-z 30

# Camera / calibration
vision/build/snap shots 8 1 --exposure 1000 --gain 0
python vision/bin/capture_intrinsics.py
python vision/bin/calibrate_intrinsics.py --images 'vision/calib_shots/*.png'
python vision/bin/check_intrinsics.py
python vision/bin/calibrate_extrinsics.py vision/extr_shots/*.png
python vision/bin/measure_motors.py --height 36 --seeds "..." vision/ambient/*.png
python vision/bin/calib_report.py vision/extr_shots/shot_000.png --ambient vision/ambient/shot_002.png
python vision/bin/track_mallet.py            # mallet position + CAL line
python vision/bin/track_mallet.py --watch

# Geometry drift guard (C++ header vs both Python mirrors)
python shared/check_geometry.py
```

## World Model Architecture (TD-MPC2)
STOCK upstream TD-MPC2 (MLP dynamics), from the checkout at
`~/dev/p-airhockey/tdmpc2` — NOT the GRU variant this section used to
describe. That fork (GRUCell dynamics, prioritized replay, tuple-returning
act) lived at `/home/rbhagat/projects/tdmpc2`, which does not exist on this
machine; discovered 2026-08-29 when training crashed on its missing pieces.

What the local checkout DOES carry, as LOCAL commits (`git log` in that
repo; it is NOT a github fork with a remote -- do not `git pull --rebase`
them away):
- **batched MPPI planning**: `act()` accepts `(N, obs_dim)` observations
  with a per-env bool `t0` mask and plans every env in one call
  (`_plan_batch`), warm-starting from a persistent `[N, horizon,
  action_dim]` buffer allocated OUTSIDE the planner so
  `torch.compile(mode="reduce-overhead")` (CUDA graphs) can wrap it. Both
  trainers and `deploy.py` use it. `train_tdmpc2_fast.py`'s
  prioritized-replay path degrades to uniform sampling with a warning
  because stock `Buffer` has no `set_beta`.
- `plan_eval_mean` (execute the elite mean in eval mode), `pi_smooth_coef`
  (temporal smoothness regulariser on the prior, in pre-squash space),
  `plan_smooth_coef` + `prev_action_start` (an MPPI action-change cost,
  parked at 0).
- `bc_coef`: behaviour cloning of the prior toward demonstrated actions,
  with a per-step `demo` flag carried through the buffer
  (`sample_with_demo`). Used with `train_selfplay --demo-envs`.

Costs on the 4090 (`ai/bin/bench_planner.py`): a 6-iteration single-env
plan is ~12.6 ms eager / ~6.3 ms under CUDA graphs at horizon 5, ~26%
more at 8 -- why the control rate is 50 Hz and the table plans at
training's settings. At 32 envs the planner is compute-bound: TF32 + 256
samples + CUDA graphs gave ~3x (`ai/bin/profile_selfplay.py`); self-play
collects ~200-300 env-steps/s, ~1 h per 1M steps.

## Tech Stack
- Python, NumPy for physics/env
- Gymnasium for RL environment API
- FastAPI + WebSocket for visualization server
- Vanilla JS + Canvas for web UI
- Stable-Baselines3 for RL training (SAC)
- TD-MPC2 for model-based planning (checkout at ~/dev/p-airhockey/tdmpc2, local batched-MPPI commit)

## Training Learnings
- **Algorithm**: SAC works much better than PPO for this continuous control task.
- **Curriculum learning**: Train on proximity-only reward first (`exp(-3*dist)`), then add full rewards. This bootstraps the agent to move toward the puck before learning what to do with it.
- **Reward design (SAC era, 2026-03; the TD-MPC2 curriculum's terms are in
  `rewards.CURRICULUM` and described under "Key Design Decisions")**:
  - Exponential proximity: `0.1 * exp(-3*dist)` — dense signal that pulls the paddle toward the puck.
  - Goal scored: +100.
  - Goal conceded: -5 (kept low intentionally — a large penalty discourages hitting the puck at all).
  - Puck progress: one-way reward, only credits forward movement toward the opponent's goal.
  - Contact reward: +5 on paddle-puck contact.
- **Action space normalization**: Actions must be normalized to [-1, 1]. This is critical for learning; using raw position coordinates causes action saturation and kills gradients.
- **VecNormalize**: Hurts SAC performance. Do not use it.
- **Symmetric self-play (2026-09-02)**: `BatchAirHockeyEnv(opponent_body="robot")`
  makes the far side an exact copy of the machine — same profile law, same
  caps and DR draw, the workspace box mirrored, side flag ROBOT on both
  views — and `opponent_obs()` builds its view natively (own paddle fresh,
  rival through the camera). `train_selfplay.py` uses it by default
  (`--human-opponent` restores the human model). Before this the sparring
  partner was the human model, which the learner had never been in the
  body of, and it played far worse than the robot. The robot's accel DR
  band is pinned (40 m/s² since the retrain; was 10–60, then 60); the cap
  features stay in the observation as constants so the band can be
  reopened without reshaping the network. `eval_policy.py A --vs B` plays
  two checkpoints on equal bodies; `--human-body` reproduces the
  pre-change ladder.
- **Smoothness (2026-09-03, raised 2026-09-14)**: the self-play stage taxes
  step-to-step action change everywhere (`smooth_weight` 0.5/unit since
  3.6, 0.2 before; a full corner-to-corner flip costs 1.4, a strike's
  target jump ~0.5 against the 30 it earns; 0.02 was invisible to the
  two-hot value heads) plus a tiny idle pull to the goal's centre line
  while the puck is away. The previous action is in the observation so
  the term is learnable from a frame. Measured with `ai/bin/jitter_eval.py`:
  0.2 -> 0.5 took the planner's target change with the puck at a
  standstill from 53 to 23 mm per tick (p90 212 -> 87); the planner still
  moves 2-3x more than the prior alone, and on the table that jitter is
  what tripped a drive's RMS overload on 2026-09-07 together with the
  phantom-puck bug (now the 0.5 s puck timeout).
- **Retrain lessons (2.x-3.x, 2026-09-06 to 09-14; every run's numbers in
  `ai/RETRAIN.md`)**:
  - A per-step income that the wanted behaviour switches off will prevent
    it: the defense term paid ten times the goals and holding the puck
    ended it. Look at `income_breakdown.py` before touching a reward.
  - "Controlled" must be defined strictly (held at rest for a time); a
    gate that accepted "slowed within reach" or "waited N seconds" was
    slapped through.
  - A tax on stalling gets paid whenever stalling is safe (a held puck
    concedes nothing). The env taking the puck at a goal's cost is what
    worked; and the table has no referee, so a policy that stalls in sim
    stalls for ever on the table (3.3, 2026-09-07).
  - Demonstrations in the replay buffer did not transfer through value
    learning alone; cloning transferred them into the prior, and the
    planner then overrode the prior wherever the reward preferred
    otherwise. Compare prior vs planner.
  - A strike from a standstill needed three things at once: its payoff
    inside the planning horizon (8 steps), the drive's motion paid densely
    (0.25 x v²), and an on-target ramp that covers the speed this body
    produces from a hold (2-2.5 m/s at its habitual ~13 m/s²).
  - Judge a checkpoint with `hold_eval.py`, not the training counters,
    and check the 500k and the final checkpoint separately: the same run
    has gained and lost a skill within 1M steps (2.12).
  - Table side: pause the policy 0.5 s after the puck is lost (the sim's
    longest unseen spell), shed stale frames, plan at the run's horizon,
    and remember the sim has no thermal limit -- the drives do.
- **Training throughput**: SAC's bottleneck is gradient updates, not environment stepping. Using `train_freq=32` with `gradient_steps=4` gives roughly 3x speedup over the default.
- **Episode init**: Puck should start heading toward the agent so it encounters the puck quickly and gets reward signal faster.
- **Network size**: 128x128 MLP is sufficient for basic play. Will likely need larger networks for strategic/competitive play.
