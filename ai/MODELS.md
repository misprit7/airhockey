# Neural-player models

One scheme for every neural player: **`v<major>.<study>.<model>`**.

- **major**: a large or architectural change (network, observation or action
  layout); a checkpoint that cannot simply continue the previous one.
- **study**: goes up each time a person or an AI session finishes a study
  and trains from its conclusions.
- **model**: the models trained within that study, in order.

`ai/models.json` is the registry and the only place a version is tied to a
run directory (`runs/` is not in git). `airhockey/models.py` reads it:

```bash
PYTHONPATH=ai python3 -m airhockey.models                  # every version, latest, difficulty modes
PYTHONPATH=ai python3 -m airhockey.models path latest      # its checkpoint file
PYTHONPATH=ai python3 -m airhockey.models next study       # next free version (study | model | major)
```

**The latest model is `v4.1.2`** (what was called a3). On the table:

```bash
bash ai/bin/play.sh --tension 1.5                      # latest, full strength
bash ai/bin/play.sh --difficulty easy --tension 1.5    # max | hard | medium | easy | beginner
bash ai/bin/play.sh --policy neural:v4.0.0 --tension 1.5
```

Evaluators take the path: `runs/v4.1.2/agent.pt` (each version is also a
symlink under `runs/`).

## Versions

| version | was called | parent | body accel | what it is |
|---|---|---|---|---|
| `v0.1.0` | `rail30-100-20261001-v1` ("production") | - | 100 | PPO network of the rail30 / 100 m/s² work. Training reference and opponent only. |
| `v1.0.0` | `teacher-dagger-20261018-v1` | v0.1.0 | 100 | Widened to 1536 and distilled from the physics teacher. |
| `v2.0.0` | `teacher-ppo-20261018-v2` | v1.0.0 | 100 | PPO with possession delay. Failed its table test (idle jitter). |
| `v3.0.0` | `teacher-ppo-measured-20261018-v3` | v2.0.0 | 100 | v2 under the measured paddle contact. Experimental. |
| `v4.0.0` | `teacher-calm-20261018-v4` ("v4") | v2.0.0 | 100 | Calm-accel cost. 13 table sessions, 2026-10-19 to 11-08. |
| `v4.1.0` | `_neural-table-faithful-20261110-a` ("v5a") | v4.0.0 | 100 | Table-faithful sim, the table people. |
| `v4.1.1` | `..-a2` | v4.1.0 | 100 | Dead-puck clock, guard and effort costs, corner drills. |
| **`v4.1.2`** | `..-a3` | v4.1.1 | 100 | Two imitation anchors on resting pucks. **Latest.** On the table 2026-11-10 and 11-17. |
| `v4.2.0` | - | v4.1.2 | 40 | v4.1.2 continued with its body limited to 40 m/s². Sim only. |
| `v4.2.1` | - | v4.1.2 | 25 | The same at 25 m/s². Sim only. |
| `v4.2.2` | - | v4.1.2 | 15 | The same at 15 m/s². Sim only. |
| `v4.3.0` | - | v4.1.2 | 100 | v4.1.2 continued with a compliant mallet in the sim. Sim only. |
| `v4.3.1` | - | v4.1.2 | 100 | v4.3.0 plus a cost on unproductive returns. Sim only. |
| `v4.3.2` | - | v4.1.2 | 100 | v4.3.0 with a softer mallet on every worker. Base of v4.3.4 onward. Sim only. |
| `v4.3.3` | - | v4.1.2 | 100 | v4.3.1 plus faster recovery drills. Sim only. |
| `v4.3.4` | - | v4.3.2 | 100 | Calibrated soft-mallet sim, slow exits cost 100. Sim only. |
| `v4.3.5` | - | v4.3.2 | 100 | "Control first" rewards. Lost defense; not for use. |
| `v4.3.6` | - | v4.3.2 | 100 | v4.3.4 plus defense drills that continue after the block. Sim only. |
| `v4.3.7` | - | v4.3.2 | 100 | Failed attempt at a roaming difficulty model; not for use. |
| `v4.3.8` | - | v4.3.6 | 100 | Chase drills on pucks leaving at 0.6-2.4 m/s (its 40M-step snapshot). Sim only. |
| `v4.3.9` | - | v4.3.8 | 100 | v4.3.8 with a larger policy step. Defense slipped; not for use. |
| `v4.3.10` | - | v4.3.8 | 100 | v4.3.8 pushed harder (its 40M-step snapshot). Superseded by v4.3.12. Sim only. |
| `v4.3.11` | - | v4.3.8 | 100 | v4.3.8 tilted toward stopping the puck. Lost the gain; not for use. |
| **`v4.3.12`** | - | v4.3.8 | 100 | v4.3.8's recipe, three times the batch (its 60M-step snapshot). Best of the study; level `new`. Sim only. |
| `v4.3.13` | - | v4.3.12 | 100 | v4.3.12 continued with six times the batch. Equal to it on two seeds; gates not run. Sim only. |
| `v4.4.0` | - | v4.3.12 | 100 | First launch of the self-play arm (a game pays goals and physical costs only). Ends not equal; not for use. Sim only. |
| `v4.4.1` | - | v4.4.0 | 100 | The self-play arm with equal ends (its 101M-step snapshot). About v4.3.12, fewer pucks given away; later snapshots aim at the edge of a goal that had no posts. Sim only. |
| `v4.4.2` | - | v4.4.1 | 100 | The self-play arm continued in the sim with goal posts (its 101M-step snapshot). Same play as v4.4.1 within noise; the aim held to 150M steps and moved out again after. Sim only. |
| `v4.4.3` | - | v4.4.2 | 100 | The self-play arm plus one payment in games for a prepared, fast, on-target shot (100, a sixth of a goal), 111M steps (its 101M-step snapshot). Prepared shots 30% -> 33% of on-target shots in training; nothing measurable against the simulated people. Sim only. |
| `v4.4.4` | - | v4.4.3 | 100 | v4.4.3 continued with that payment at 300 (half a goal); its 101M-step snapshot. 40% of shots from a controlled puck (v4.4.2 30%), 25 prepared fast on-target shots per 100 possessions (17); concedes twice as often to the simulated people; loses to v4.1.2 head to head 8-17, as v4.4.2 does (9-16). Sim only. |
| `v4.4.5` | - | v4.4.4 | 100 | v4.4.4 continued with v4.1.2 and v4.3.12 as fixed opponents in a quarter of the games; its 101M-step snapshot. Keeps v4.4.4's prepared shots and is level with v4.1.2 head to head (20-18, was 8-17); still concedes 0.30 a minute to the simulated people, most of it through the mallet lift. Sim only. |
| `v4.4.6` | - | v4.4.5 | 100 | v4.4.5 continued with the learner's mallet lift on in every game (`--selfplay-lift`); its 202M-step snapshot. 37-43% of shots from a controlled puck, 72-73% on target, 28-31 prepared fast on-target shots per 100 possessions (v4.3.12: 12), concedes 0.22 a minute to the simulated people (v4.1.2 0.32), level with v4.1.2 head to head. NOT FOR THE TABLE: hovers behind a puck at the front edge of its reach (4-5% of resting pucks left; v4.3.12 0.4%), and 3 of 256 rigid-sim games reached the load shutdown level. Sim only. |
| `v4.4.7` | - | v4.4.6 | 100 | v4.4.6 continued with the front-edge resting-puck drill (`--reach-edge-drill-fraction 0.3`); its 202M-step snapshot. Best shot quality so far: 47% of shots from a controlled puck, 75% on target, 36 prepared fast on-target shots per 100 possessions (v4.3.12: 12), 0.22 conceded a minute, level with v4.1.2 head to head (18-19), load peak 0.92. Resting pucks left 1.3% (v4.4.6 4-5%, v4.1.2 1.0%), the front edge fixed. NOT FOR THE TABLE yet: in 2 of 64 games against the simulated people a puck lay against the right rail for 43 and 56 s. Sim only. |
| `v4.4.8` | - | v4.4.7 | 100 | v4.4.7 continued with the rail-rest drill (`--rail-rest-drill-fraction 0.35`); its 101M-step snapshot, stopped. WORSE than its parent: placed resting pucks left 5.1% (v4.4.7 1.3%), the two long rail spells still there, 16-24 against v4.1.2. Do not use; kept as the record of a failed drill. Sim only. |
| `v4.4.9` | - | v4.4.7 | 100 | v4.4.7 continued with hard acceleration costing four times as much outside its own possession (`--defense-motion-scale 4`); its 101M-step snapshot, stopped. Shot speed held (6.5 m/s on target) but the defending is hardly calmer (forward lunge on fast shots 91 -> 83 mm, mallet speed at contact unchanged at 1.5-1.6 m/s) and shots from a controlled puck slipped 47% -> 43%. Placed resting pucks left 0.5% (the best yet); long rest spells still occur about once in 64 games. Sim only. |
| `v4.4.10` | - | v4.4.9 | 100 | v4.4.9 continued with the three motion charges times 25 while a shot is incoming (`--incoming-motion-scale 25`); its 202M-step snapshot, stopped. Calm defending without softer shots: forward lunge on fast shots 28 mm (v4.1.2: 150, v4.4.7: 91; the 15 m/s^2 beginner on the table: 20), hard reversals gone, goals through a mallet lift 0.08 a minute (v4.4.7 0.13, v4.1.2 0.23), on-target shot speed 6.6 m/s, 43% of shots from a controlled puck. The price: clean goals conceded 0.16 a minute (0.09), total unchanged at 0.24; 13-19 against v4.1.2. NOT FOR THE TABLE yet: placed resting pucks left 2.8% and the right-rail hover is untreated. Sim only. |
| `v4.4.11` | - | v4.4.10 | 100 | v4.4.10 continued with twice the side-rail practice and the rail approach potential at 30 (`--edge-drill-fraction 0.3`, `--edge-approach-weight 30`); its 101M-step snapshot, stopped. The rail hover did not move (rail practice pucks never touched 36%, v4.4.10 38%; long rest spells in about 1 game in 45): the potential at 30 per metre is worth 2-3 points for closing to a puck, too little to matter. Defending calmer still (lunge 26 mm), shots as hard (6.7 m/s), concedes 0.18 a minute. Not for the table. Sim only. |
| `v4.4.12` | - | v4.4.11 | 100 | v4.4.11 continued with the rail approach potential at 1000 per metre; its 50M-step snapshot, stopped. WORSE: rail practice pucks never touched 47% (v4.4.11 36%), now on the left rail too; long rest spells in about 1 game in 30; placed resting pucks left 6.1%. Do not use. Sim only. |
| `v4.4.13` | - | v4.4.11 | 100 | v4.4.11 continued with side-rail drills started at motor loads of at most 0.6 of the limit (`--edge-drill-max-load 0.6`); its 101M-step snapshot, stopped. THE RAIL HOVER IS GONE without imitation: rail practice pucks never touched 21% (36%), cold right-rail ones 11% (67%); rest spells of 4 s or more 1 in 448 games (10, to 59 s). Calm defending kept (forward lunge on fast shots 16 mm; v4.1.2: 150), shots as hard (6.7 m/s on target, 73% on target, 43% from a controlled puck), concedes 0.18 a minute, level with v4.1.2 (20-20), load peak 0.94 in the rigid sim. Still leaves 8.7% of placed pucks at the front edge of reach. Sim only. |
| `v4.4.14` | - | v4.4.13 | 100 | v4.4.13 continued with the safe-load start for every stationary drill puck at the edge of reach (`--fringe-drill-max-load 0.6`); its 303M-step snapshot. The best all-round model of the self-play line and the UI level `calm`: 45% of shots from a controlled puck, 73% on target at 6.7 m/s, 34 prepared fast on-target shots per 100 possessions (v4.3.12: 12), concedes 0.18 a minute, beats v4.1.2 22-15 head to head, forward lunge on fast shots 25 mm (v4.1.2: 150), load peak 0.84. Placed resting pucks left 0.9% (v4.1.2 1.0%; front edge 0.4%, side rails 7.7%); in 448 games no puck left longer than 5.6 s. Earlier snapshots of this run were weak on the left rail (101M, 202M), and left-rail practice pucks are still left 29% of the time from cold. Sim only. |
| `v4.4.15` | - | v4.4.14 | 100 | v4.4.14 continued unchanged from its final (400M) snapshot; stopped at 45M steps to free the GPU for v4.4.16. No snapshot evaluated. Sim only. |
| `v4.4.16` | - | v4.4.14 | 100 | v4.4.14 continued from its 303M snapshot with mirrored imitation of its own rail-zone successes (`--mirror-success-weight 1`); its 50M-step snapshot, stopped. MUCH WORSE: placed resting pucks left 11% (0.9%), a puck left lying for 4 s or more in 52 of 448 games (3), both rails now equally bad (about 30% of cold rail practice pucks never touched), shots on target 66% (73%), concedes 0.27 a minute (0.18). Do not use; kept as the record of a failed mechanism. Sim only. |
| `v4.5.0` | - | v4.4.14 | 100 | v4.4.14 (303M) continued 45.6M steps with CAPS temporal/spatial smoothness, 2.5 ms substep peak-accel effort, jerk and approaching-puck cap costs, plus v4.4.14 in the reference pool (`ai/recipes/sim2real-smooth-20261126/`). Cuts `|accel|>60` duty 20% (2.43%→1.95%), reversals 22% (19.9→15.6/min), jerk RMS 9% (957→871), mallet-lift goals 47% (19→10 in 128 games), beats v4.1.2 23–10 head to head, passes corners 384/384 (48/48 all 8 cells), and cuts side-rail stalls to 5.4% (7.1%). Sim only. |
| `v4.5.1` | - | v4.4.14 | 100 | v4.4.14 (303M) continued 42.5M steps with outcome-verified cold-rail mirrored self-imitation (`--mirror-verified-weight 0.04`) and `--free-request-share 0.5`. Cures v4.4.16's failure: cold L/R rail drills untouched 1.0%/0.0% (overall 7.6% vs 10.9%), mid-left rail stalls 0.0% (were 33–50%), corners PASS 8/8. First model to unlock `ShotSelector` `auto` mode: 97.9%/97.6% goal share (0.141 GA/min, 5 lift goals, 0.0 s stall in 128 games). Sim only. |
| `v4.5.2` | - | v4.5.1 | 100 | v4.5.1 continued with combined tuned CAPS smoothness, substep peak-accel, jerk, incoming-cap, verified rail mirroring and `--free-request-share 0.35`; registered file is its 25M-step Pareto snapshot (`agent_step_2937585664.pt`). On the real table (2026-12-09, fixed motor gains, `auto` mode): 1 goal conceded on 81 incoming shots, `|accel|>60` duty 1.04%, far-half cap `>80` 0.0%, but soft offense (5.89 m/s median exit, 5.72 m/s on `free`). |
| `v4.6.0` | - | v4.5.2 | 100 | v4.5.2 (25M) continued 101M steps with surgical own-possession smoothness exemption (`--own-motion-scale 0.15`, `--caps-temporal-own-scale 0.15`), speed ceiling raised to 9.5 m/s, and compliance widened to `[0, 3]` (`ai/recipes/offense-hillclimb-20261210/`). Stiff shot speed 6.79/8.07 m/s (vs 6.20/7.14), 11.0% ≥8 m/s (22×); intermediate stepping stone. Sim only. |
| `v4.6.1` | - | v4.6.0 | 100 | v4.6.0 continued 125M steps with open-lane anti-defender aiming (`--prepared-shot-open-weight 220`), inner post margin (`0.11 m`), verified free-shot mirroring (`0.04`), and speed ceiling 10.5 m/s. Stiff shot speed 7.35/8.43 m/s (20.9% ≥8 m/s, 84–90% clean inside posts, 2 mm noise −48%); beats v4.4.14 and v4.5.2 41–20 (`auto`); corners PASS 8/8. Incoming cap still saturated (`97.9 m/s²`). Superseded by v4.6.4. Sim only. |
| `v4.6.2` | - | v4.6.1 | 100 | v4.6.1 continued with goal weight 900, far-cap walk-back braking (`0.25 s`), and pre-squash incoming-cap logit regularization (`0.05 @ 65 m/s²`); registered file is its 101M-step Pareto snapshot (`agent_step_3263954944.pt`). Crushes hidden incoming substep spikes (76%→9.5%, incoming cap 98→46.5 m/s²); fastest stiff-sim `random` shots (7.66/8.72 m/s, 34.4% ≥8 m/s), proxy `auto` 1,020–31 (349–9 / 333–8 / 338–14), H2H `random` 39–6 vs v4.1.2, 59–21 vs v4.4.14, 51–19 vs v4.5.2; playability 245–4 (lunge 15/51 mm, 1 lift goal). Higher reversals (36.3 / 1.97 ≥3 m/s/min) and 1 long rest spell (8.5 s in 128g); superseded for live use by v4.6.4. Sim only. |
| `v4.6.3` | - | v4.6.2 | 100 | v4.6.2 continued 125M steps with global `--own-reversal-scale 1.0` (without corner exemption), goal weight 1100, and `elite` proxy in training. Cut hard reversals −60% (0.91/min), lunge 13/46 mm, hidden spikes 2.26%, and beat v4.5.2 49–13 (`auto`), but FAILED the corner gate (33–45/48 on `left_bank`). Do not use; kept as ablation record. Sim only. |
| `v4.6.4` | - | v4.6.2 | 100 | v4.6.2 (101M) continued 75M steps with corner-exempt `--own-reversal-scale 0.75`, resting-puck enforcement (`--dead-puck-weight 120` @ 1.0 s, `--reach-edge-drill-fraction 0.45`), pre-squash incoming-cap regularization (`0.04 @ 62 m/s²`), and `elite` proxy in training. Best model on the 15 g quieter-puck profile (`table-20261119-posts`): stiff shot speed **7.57/8.64 m/s** (30.4% ≥8 m/s), jerk RMS **812**, 2 mm noise **0.0253**, hard reversals ≥3 m/s **0.25/min**, incoming lunge **11/39 mm**, proxy `auto` (144g) **322–4 / 316–8 / 360–16**, PERFECT **384/384** corners, 0 rest spells ≥1 s in 128 games. On the 2026-12-11 livelier 40 g puck + 240 g mallet table, right-bank aim drifted outward (`+104..+116 mm`) and drifting-away shots lost accuracy; superseded by `v4.6.5`. |
| **`v4.6.5`** | - | v4.6.4 | 100 | v4.6.4 continued on calibrated `table-20261211-posts` (40 g puck, 240 g mallet, 6.5 ms servo lag, stiffer compliance `[0.6, 1.4]`, `--free-request-share 0.60`, `--prepared-shot-open-weight 120`, `--game-prepared-shot-weight 540`, `--own-reversal-scale 0.45`); registered file is the **+100.7M Pareto snapshot** (`agent_step_3440115712.pt`). **Flagship calibrated 40 g puck model** (apples-to-apples vs `v4.6.4` on `table-20261211-posts`): `free` clean ≤148.6 mm **88.6%** (vs 62.8%, ≤120 mm **85.4%** vs 53.5%, wide >250 mm **4.5%** vs 15.8%, drifting `pre_vy > 0.15` clean **88.4%** vs 60.5%, speed **8.60/9.79** vs 7.78/8.99 m/s, right-bank `dx` **+24.1** vs +103.9 mm); `random` clean **86.4%** (74.3%), wide **5.0%** (11.2%), speed **8.62/9.77 m/s**. Proxy `auto` (144g): **1,103–13 (98.84%, 0.090 GA/min)** — `table` **350–1** (99.7%), `table_plus` **338–3** (0 lift), `elite` **415–9** (8.65 GF/min, load 0.767). H2H (64g): `random` **59–9** vs v4.1.2, **25–14** vs v4.4.14, **29–6** vs v4.5.2, **22–15** vs v4.6.4; `auto` **69–9** vs v4.1.2, **40–18** vs v4.4.14, **34–7** vs v4.5.2, **24–14** vs v4.6.4. Gates: **PERFECT 384/384 corners**, **0 rest spells ≥4 s** in 64 games (504–12, longest 1.9 s), stall map **1.7%** (`0/816` start-beside), playability **281–4** (idle cap 6.4/7.3, lunge 17/55 mm, hard reversals 0.59/min, load 0.80), hidden incoming spikes **1.61%** (cap 42.5/53.0 m/s²). Sim only. |

Majors 1 to 4 keep the numbers the packaged models already had (v1 to v4);
only v1 was an architectural change. From here on a major means what the
scheme says. Arm a4 of the table-faithful recipe is a recipe only; it has not
been trained and has no version.

Older write-ups (`ai/RUNS.md`, `ai/recipes/*/README.md`) use the old names;
the "was called" column is the translation.

## Difficulty modes

A mode is a model plus an acceleration limit for its body. The limit clips
the acceleration cap the model commands and the motion guard's braking; the
model's inputs and its other outputs keep the units it trained in. The table
runner (`run_policy.py --accel`, in mm/s²), the trainer (`--body-accel`) and
the evaluators (a `run.json` carrying `body_accel`) all apply that one rule
(`neural_coordinates.limit_cap`, `tests/test_body_accel.py`).

Before 2026-11-18 the runner rescaled the model's units to the session cap
instead. In sim that cost v4.1.2 half its goal share at 60 m/s² (51%, against
98% clipped), so `--accel` below the trained cap was not usable as a
difficulty setting.

Modes are entries in `ai/models.json` (`difficulty`); change a mode by
editing its `model` and `accel` there (no `accel` = the limit the model
trained under).

| mode | model | limit, m/s² | goal share | robot goals / min | conceded / min | shot speed, m/s |
|---|---|---|---|---|---|---|
| `max` | v4.1.2 | 100 | 97.7% | 5.9 | 0.14 | 7.3 |
| `hard` | v4.1.2, clipped | 60 | 97.1% | 5.2 | 0.16 | 6.1 |
| `medium` | v4.2.0 | 40 | 97.2% | 4.2 | 0.12 | 5.3 |
| `easy` | v4.2.1 | 25 | 90.3% | 2.5 | 0.27 | 3.3 |
| `beginner` | v4.2.2 | 15 | 80.6% | 1.4 | 0.35 | 2.6 |

Sim only: `eval_human_proxy` against the `table` and `table_plus` people
under `--sim-profile table-20261029`, 64 one-minute games each; the three
trained rows pool two seeds (256 games). The sim flatters the robot (v4.0.0
took about 80% on the table against 95-99% here), so read the column as an
order, not a forecast. What falls with the limit is pace: shot speed and
goals per minute.

### v4.2.x: trained under the limit (2026-11-18)

Each is v4.1.2 continued for about 285M steps (290 minutes, three runs side
by side) with `--body-accel`, the teacher's accelerations scaled to the same
limit, and nothing else changed from arm a3
(`ai/recipes/table-faithful-20261110/finetune.py --arm accel --body-accel N
--run-name <version>`). Only the learner's seat is limited; observations and
units stay those of 100 m/s², so v4.1.2 itself is untouched.

Against v4.1.2 clipped to the same limit, same games:

| limit | goal share, clipped -> trained | stall map, stalled trials | worst corner cell touched | rest spells >= 4 s in 64 games |
|---|---|---|---|---|
| 40 | 93.8% -> 97.2% | 5.1% -> 1.8% | 48/48 -> 44/48 | 2 -> 0 |
| 25 | 71.5% -> 90.3% | 5.3% -> 2.9% | 47/48 -> 34/48 | 4 -> 1 |
| 15 | 49.1% -> 80.6% | 6.1% -> 3.7% | 41/48 -> 27/48 | 2 -> 1 |

- The trained models are closer together in strength than the clipped ones.
  For a weaker opponent at the same speed, run the clipped model
  (`--policy neural:v4.1.2 --accel 25000`), or clip a trained one further:
  v4.2.2 at 12 / 10 / 8 m/s² took 69% / 67% / 55% (one seed).
- Worse than clipped: a puck in the LEFT back corner with a right-bank or
  straight request is left alone more often (v4.2.1 34-35 of 48, v4.2.2
  27-28 of 48). No resting-puck gate passes for any of them, v4.1.2
  included.
- Playability gates at the limit (`eval_playability`, `table`): idle cap p50
  7-8 m/s², no tick above 40, forward lunge on incoming shots about half of
  clipped v4.1.2's. Modeled load peaks 0.95-1.00 in the worst game of each,
  as it does for v4.1.2 at full strength (0.99). v4.2.2 is the one to watch
  for heat: 13 s of 32 minutes at or above 0.95 in the playability replay,
  against none for clipped v4.1.2 and none for the other two.
- Every snapshot was scored on both seeds; none is separable from the final
  checkpoint (40: 96.4-98.3%, 25: 89.3-93.9%, 15: 70.2-80.6% with the final
  highest), so each version is its run's final `agent.pt`.
- None of the three has been on the table.

## v4.3.x: the soft mallet and the puck after a block (2026-11-19)

Why, what was changed in the sim and the trainer, every arm and the failed
attempts: "Round 5" in `ai/recipes/table-faithful-20261110/README.md`. In
short: on the table v4.1.2's possessions end in a shot half the time (83% in
the sim it trained in), and the commonest way it loses the puck is its own
block: the rebound leaves at 1-2 m/s with the mallet behind it. The sim's
mallet was rigid; the table's hangs on cables. With a compliant mallet
calibrated on the table's rebounds (`--sim-profile table-20261119`) the sim
reproduces those numbers, and the models below were trained there.

`latest` and `max` are still **v4.1.2**: nothing here has been on the table.
One extra level, `new`, runs the best checkpoint, **v4.3.12**, at full
strength (Start AI in the web UI, or `bash ai/bin/play.sh --difficulty new
--tension 1.5`). If it plays better on the table, make it `latest` and `max`
in `ai/models.json`.

Against the `table` and `table_plus` people, 64 one-minute games per tier
and seed, three seeds each; possession numbers from 32 of those minutes per
seed in the calibrated sim. "Table" is v4.1.2's own sessions of 2026-11-17
and 11-18 (37 min), for the scale.

| | table, v4.1.2 | v4.1.2 | v4.3.8 | v4.3.10 | **v4.3.12** |
|---|---|---|---|---|---|
| rigid sim (`table-20261029`): goal share | | 97.5% | 97.7% | 97.9% | 98.6% |
| rigid sim: goals for / against per minute | | 6.07 / 0.16 | 5.32 / 0.13 | 4.76 / 0.10 | 5.03 / 0.07 |
| calibrated sim (`table-20261119`): goal share | | 94.6% | 95.9% | 96.9% | 96.9% |
| calibrated sim: goals for / against per minute | | 4.75 / 0.27 | 5.25 / 0.22 | 5.08 / 0.16 | 5.66 / 0.18 |
| possessions ending in a shot | 49.5% | 61.9% | 69.6% | 70.4% | 71.4% |
| puck leaves under 2 m/s, robot not playing it | 13.2% | 13.0% | 8.7% | 8.0% | 7.3% |
| puck leaves at 1-2 m/s | 19.6% | 22.4% | 13.9% | 11.6% | 12.6% |
| shots that are a single touch | 35.8% | 28.0% | 22.0% | 21.8% | 21.3% |
| puck speed before the last touch of a shot, 75th percentile | 1.37 m/s | 2.2 m/s | 1.1 | 1.2 | 1.2 |
| after a block of a >= 4 m/s shot: puck recovered | 25.8% | 27.2% | 29.4% | 35.3% | 37.5% |
| ... of rebounds at 1-1.5 / 1.5-2 m/s | 28% / 19% | 41% / 8% | | | 53% / 27% |
| after a block: rebound leaves slowly, untouched | 21.8% | 26.7% | 22.5% | 18.5% | 18.6% |
| robot against v4.1.2, calibrated sim, 64 games at both ends: goals, shots on target | | | 15-21, 926 v 982 | 19-23, 904 v 1029 | 19-18, 1022 v 1028 |
| lighter compliant sim (`table-20261118`), one seed: goal share | | 97.5% | 97.4% | 98.0% | 97.7% |

Gates for v4.3.12 beside v4.1.2 in the calibrated sim
(`eval_playability.py`, `eval_resting_puck.py`):

| | v4.3.12 | v4.1.2 |
|---|---|---|
| idle accel cap, p50 / p90 | 7.6 / 9.3 m/s² | 8.4 / 10.4 |
| time above 60 m/s², rms accel | 4.7%, 26.5 m/s² | 5.7%, 26.8 |
| reversals at 1.5 m/s or more, per minute | 49 | 46 |
| cap above 40 m/s² while the puck is on the far half | 28% of ticks | 23% |
| forward excursion on shots of 5 m/s or more | 131 mm | 150 mm |
| modeled motor load, peak | 0.82 | 0.84 |
| resting puck never struck in 10 s (1632 placements) | 0.4% | 1.0% |
| corner pucks touched, worst cell of 8 | 41 of 48 (right corner, left-bank request) | 47 of 48 |
| rest spells of 4 s or more in 64 games | 0 (longest 1.0 s) | 0 |

What the numbers do NOT show, and what is worse:

- Sim only. The calibrated sim was fitted to sessions played before the
  camera was recalibrated on 2026-11-18 (the puck was seen 13-18 mm off), so
  the table as it is now may be kinder than that sim, and v4.1.2 itself may
  play better than it did.
- It scores less per minute in the rigid sim (5.0 against 6.1 goals): fewer
  one-touch shots, more prepared ones. In the calibrated sim that trade
  pays (5.7 against 4.75).
- It does not take control of a puck that is moving away (0-1 of 128 in the
  recovery drill, like every model here): it strikes it from behind, on
  target 77-93 times of 128 against 66-70 for v4.1.2. What changed is how
  often it goes for a rebound and how hard its block rebounds (median 1.61
  against 1.88 m/s).
- A puck resting in the robot's right back corner under a left-bank request
  is left alone in 7 of 48 trials (v4.1.2: 1). If one sits there, nudge it.
- The gain was found by evaluating snapshots, and the small-batch runs lost
  it again 40M steps later (v4.3.8 at 80M: shots back to 61%). The
  large-batch run kept it at every snapshot (20M to 90M: 67-72% shots,
  29-37% of blocks recovered); the registry points at its 60M one
  (`"file"`), which has three seeds, the head-to-head and the gates.

## Adding a version

1. Train into `runs/<version>` (or any directory) with the next free
   version from `python3 -m airhockey.models next study|model`.
2. Add the entry to `ai/models.json` (`run`, `file`, `date`, `accel`,
   `parent`, one-line `summary`) and a row to the table above.
3. Move `latest` only when the new model has replaced the old one at full
   strength, and say on what evidence.
