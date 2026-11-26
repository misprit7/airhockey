# Sim-to-Real Smoothness, Substep Physics, and Verified Symmetry Study (2026-11-26)

## Objective

Improve the neural air hockey AI (`v4.4.14` / `calm` frontier) so it is simultaneously:
1. **Better in simulation**: higher or equal shot quality & win rate against `v4.1.2`, `v4.3.12`, `v4.4.14`, and human proxies, fewer goals conceded (especially mallet lifts), and elimination of the left-rail resting-puck blind spot — plus tactical `free`/`auto` shot selection.
2. **Better on physical hardware**: respecting real cable-driven parallel robot (CDPR) constraints by eliminating hidden substep acceleration spikes, high-frequency jerk, noisy action/target chatter, and needlessly high acceleration caps during defense and idle play.

## Evidence-Driven Diagnosis (Baseline: `v4.4.14` at 303M steps + Nov 22 Table Session)

Analysis of both the real-world table session (`logs/run_policy/20261122-144755`, 4.9 policy minutes) and simulation rollouts (`table-20261119-posts`) uncovered four concrete gaps:

1. **The 76.6% Hidden Substep-Spike Loophole**:
   - On the Nov 22 table log, `v4.4.14` still commanded a median **95.9 m/s²** accel cap (`p90 = 99.9 m/s²`) on incoming fast shots and **78.3 m/s²** even while the incoming puck was still on the far half — despite training with `--incoming-motion-scale 25`.
   - Sim instrumentation revealed why: `accel_duty` (`>60 m/s²`) and `accel_effort` (`>40 m/s²`) only measured the **20 ms finite-difference average** `|dv/dt|`. Inside each 20 ms tick, `v4.4.14` commanded `cap = 98.2 m/s²` (median) and fired **80.3 m/s² median substep acceleration spikes** (`81.8 m/s²` RMS at 2.5 ms resolution) while keeping the 20 ms average at `21.7 m/s²`! **76.6% of incoming-shot ticks** (and **10.3% of all ticks**) had `substep_peak > 60 m/s²` while `20ms_realized < 40 m/s²`.
   - On the real robot, these sub-tick impulses ring the 18–21 Hz cables (`cam vs ctl` p99 = 52.2 mm, max = 157.2 mm) and excite mallet lifts (`0.12` of `0.18` conceded goals/min in sim).
2. **Unpenalized Jerk & Action Chatter**:
   - Jerk (`|da/dt|`, p90 = 1273 m/s³ in sim) is unpenalized everywhere.
   - The environment's action-change penalty (`0.002 * ||a - a_prev||²`) is 10,000x smaller than a 600-point goal, leaving idle target jump p90 at `13.7 mm/tick` on the table (`10.1 mm` in sim vs `4.7 mm` for `v4.1.2`) and active `||da||_2` p99 at `1.41`.
   - PPO has no policy-level temporal or spatial smoothness regularization (CAPS) to suppress sensitivity to 1–2 mm camera jitter.
3. **Left/Right Rail Asymmetry (and Why `v4.4.16` Failed)**:
   - `v4.4.14` leaves 0% of cold right-rail practice pucks untouched but **29% of cold left-rail** (48% hot left), with action asymmetry `||a - reflect(a(mirror))||_2 = 0.79`.
   - `v4.4.16` failed because it mirrored every `advantage > 0` rail step, including hovering states that beat a pessimistic critic.
   - Probing `v4.4.14`'s critic confirmed `V(right) < V(left)` even though right-rail play is much better — so **actual episode outcome verification** (`aimed > 0` or `edge_recovery > 0`), not critic value or advantage, is required to filter mirrored self-imitation.
4. **Unused Free Shot Selection**:
   - Every checkpoint to date has only been trained with random forced shot requests (`--free-request-share 0`). Training with `--free-request-share 0.5` unlocks `ShotSelector` `free`/`auto` modes so the policy reads the defender and puck geometry instead of executing awkward forced cross-table banks.

## Hypotheses & Experimental Plan (`v4.5.x` Study)

All changes are opt-in training-only mechanisms; the deployed checkpoint remains the identical `NeuralPlayer` architecture.

- **Arm A (`v4.5.0`) — Sim2Real Smoothness & Substep Physics**:
  - Resume `v4.4.14` (303M snapshot).
  - Add:
    - Substep peak acceleration effort (`--substep-accel-effort-weight 60`, threshold `40 m/s²`, scaled by `defense_motion_scale` / `incoming_motion_scale`)
    - Tick-to-tick jerk penalty (`--jerk-weight 40`, threshold `200 m/s³`, scaled by `harder`)
    - Incoming commanded cap penalty (`--incoming-cap-weight 30`, threshold `35 m/s²`)
    - CAPS temporal smoothness (`--caps-temporal-weight 0.08`, masked on puck velocity jumps > `0.6 m/s`)
    - CAPS spatial smoothness (`--caps-spatial-weight 0.08`, 2 mm pos / 0.06 m/s vel noise)
    - Add `v4.4.14` itself to `--opponent-reference` (alongside `v4.1.2` and `v4.3.12`) so the new model must hold/beat `v4.4.14` head-to-head.
  - *Stopping / success criteria*: Cut hidden substep spikes on incoming shots by >50%, reduce incoming median cap from 98 m/s² toward ≤60 m/s², reduce jerk and idle/active target jumps, lower mallet speed at contact & lift concessions, while keeping shot quality (`>=30` prepared fast on-target / 100 poss, `>=6.3 m/s`), head-to-head competitive with `v4.1.2`/`v4.4.14`, and resting-puck stall ≤ `v4.4.14`.

- **Arm B (`v4.5.1`) — Outcome-Verified Rail Symmetry + Free Tactical Shot Selection**:
  - Resume `v4.4.14` (303M snapshot).
  - Add:
    - Outcome-verified mirrored self-imitation (`--mirror-verified-weight 0.15`, cold rail/fringe states from episodes that achieved an actual aimed shot or edge recovery)
    - Free shot selection (`--free-request-share 0.5`)
    - Add `v4.4.14` to `--opponent-reference`.
  - *Stopping / success criteria*: Eliminate the left-rail cold-puck weakness (29% -> <10%) without degrading the right rail or overall resting-puck gates, AND achieve strong `free` / `auto` tactical shot selection without losing explicit-request accuracy.

- **Arm C (`v4.5.2`) — Combined Best Flagship**:
  - Combine the validated mechanisms from Arms A and B (tuning weights based on Arm A & B diagnostics), train longer, run the full benchmark & gate suite (`eval_human_proxy`, `eval_playability`, `eval_resting_puck`, head-to-head vs `v4.1.2`, `v4.3.12`, `v4.4.14`, substep/jerk diagnostics, and `free`/`auto` shot-selection eval), and save web-UI replays.

## Results Log

### Baseline (`v4.4.14` at 303M steps, `agent_step_2869952512.pt`)

| Metric (`table-20261119-posts`, sim vs `table` proxy unless noted) | `v4.1.2` | `v4.4.14` (`calm`) | Nov 22 table (`v4.4.14`) |
|---|---:|---:|---:|
| Playability: idle cap p50 / p90 (m/s²) | 8.5 / 10.4 | 6.9 / 8.1 | 6.6 / 8.1 |
| Playability: far-half cap > 40 / > 80 | 29.4% / 16.0% | 19.2% / 12.3% | 18.4% / 10.2% |
| Playability: all ticks cap > 80 | 21.2% | 16.9% | 13.4% |
| Playability: \|accel\| > 60 duty / rms accel | 6.07% / 28.0 | 2.57% / 22.3 | 3.19% / 22.8 |
| Playability: reversals ≥ 1.5 / ≥ 3.0 (/min) | 49.0 / 3.72 | 21.8 / 0.31 | 14.8 / 0.41 |
| Playability: incoming forward lunge mean / p90 (mm) | 137 / 286 | 28 / 83 | 11 / 42 |
| Playability: mallet speed at contact (m/s) | 1.63 | 1.50 | 1.31 |
| Playability: idle command change p50 / p90 (mm) | 0.74 / 4.70 | 0.98 / 10.05 | 0.91 / 13.73 |
| Substep 2.5 ms peak accel RMS / p90 (m/s²) | — | 42.5 / 80.0 | — |
| Hidden substep spikes (peak>60 & 20ms<40): all / incoming | — | 12.0% / 76.0% | — |
| Incoming accel cap p50 / p90 (m/s²) | — | 98.3 / 100.0 | 95.9 / 99.9 |
| Tick-to-tick jerk RMS / p90 (m/s³) | — | 957 / 1422 | — |
| Action delta \|\|da\|\|₂ p90 / p99 | — | 0.578 / 1.441 | — |
| Spatial noise shift (2 mm / 0.06 m/s) | — | 0.0428 | — |
| Rail drill untouched: cold L / R, hot L / R | — | 5.2% / 0.0%, 33.3% / 5.2% | — |
| Head-to-head vs `v4.1.2` (64 × 60 s, equal soft ends) | — | 23–18 | — |

### Active / Completed Runs

#### Arm A (`v4.5.0`) — Sim2Real Smoothness & Substep Physics (45.6M steps, 116 updates)
- Resumed from `v4.4.14` (303M), `n_envs=3072`, `workers=12`, `value_warmup=8`, `substep_accel_effort_weight=30`, `jerk_weight=2.5 (thresh=250)`, `incoming_cap_weight=30 (thresh=35)`, `caps_temporal_weight=0.15`, `caps_spatial_weight=1.0`, plus `v4.4.14` added to `--opponent-reference`.
- **Training progression (u=1 → u=116)**:
  - `substep_accel_effort`: `0.176 → 0.137` (−22%, still falling)
  - `jerk_effort`: `1.570 → 1.102` (−30%, still falling)
  - `reversals`: `29.9 → 22.1 /min` (−26%)
  - `accel_duty`: `5.77% → 4.05%` (−30%)
  - `capsT`: `0.0274 → 0.0222` (−19%), `ev=0.988`, `kl=0.0087`
- **Evaluation vs `v4.4.14` (`table-20261119-posts`)**:
  - Playability (`table`, 32 games): `|accel|>60` duty **1.95%** (vs 2.43%), reversals ≥1.5 **15.6 /min** (vs 19.9), forward lunge **22 / 66 mm** mean/p90 (vs 27 / 87), idle cap **6.3 / 7.2** (vs 6.9 / 8.0), load peak **0.73** (vs 0.77).
  - Substep/jerk probe: all-tick substep peak RMS **40.5** (vs 42.5), jerk RMS **871** (vs 957, −9%), hidden spikes all **10.8%** (vs 12.0%).
  - Rail drills improved & balanced: cold L/R **2.1% / 4.2%** (was 5.2% / 0.0%), hot L/R **17.7% / 15.6%** (was 33.3% / 5.2%), overall **9.9%** (was 10.9%).
  - Head-to-head vs `v4.1.2`: **23–10** (vs `v4.4.14`'s 23–18 — cut goals conceded nearly in half!). vs `v4.4.14`: 15–27 (baseline self-match was 17–24).
  - Human proxy (`table` / `table_plus`, 64 games each, `table-20261119-posts`):
    - Goals: `408–10` (**97.6%** vs `v4.4.14`'s 96.8%) on `table`; `395–15` (96.3% vs 97.5%) on `table_plus`.
    - **Mallet lift concessions nearly cut in half**: `10 → 4` on `table`, `9 → 6` on `table_plus` (**19 → 10 total**, lift events **31 → 21**, −32%!).
    - On-target shot accuracy improved (`69.8% → 72.6%` on `table`, `70.4% → 72.9%` on `table_plus`) at equal speed (`6.82 / 6.69` vs `6.77 / 6.72 m/s`).
    - Caveat: `stall_s = 32.1 s` on `table` (one stalled game; `v4.4.14` had `0.0 s` on `table`, `3.5 s` on `table_plus`).
- **Key diagnostic finding for Arm C**: `incoming_cap_p50` stayed at **98.1 m/s²** (`hidden_spike_incoming = 79.1%`) because `incoming_cap_weight=30` only charged `1.8/s` (~7.5 pts per 0.25 s shot, 1.2% of a goal) against a tanh-saturated cap output, and `caps_temporal_weight=0.15` (`0.0033` loss) barely moved `||da||_2 p90` (`0.578 → 0.570`). In Arm C, we should raise `incoming_cap_weight` (~200) and CAPS weights (`0.5` temporal / `3.0` spatial) and train longer!

#### Arm B (`v4.5.1`) — Outcome-Verified Rail Symmetry + Free Tactical Shot Selection (42.5M steps, 108 updates)
- Resumed from `v4.4.14` (303M), `n_envs=3072`, `workers=12`, `value_warmup=8`, `mirror_verified_weight=0.04` (`pre-squash`, `min_count=32`, cold `<=0.6`), `free_request_share=0.5`, plus `v4.4.14` in `--opponent-reference`.
- **Training progression (u=1 → u=108)**:
  - Completely stable (fixing `v4.4.16`'s KL collapse): `kl=0.0098–0.020`, `ev=0.990`, `mv_loss` fell **5.4×** (`0.393 → 0.073`), stationary aimed rate held/improved (`0.90 → 0.91–0.96`).
  - Free-shot accuracy climbed nearly 4× (`free_aim['right']`: `0.15 → 0.56`).
- **Evaluation vs `v4.4.14` (`table-20261119-posts`)**:
  - **Rail drills (best ever without imitation!)**: cold L/R untouched **1.0% / 0.0%** (was 5.2% / 0.0%; `v4.4.16` collapsed to ~30% / 29%), hot L/R **20.8% / 8.3%** (was 33.3% / 5.2%), overall **7.6%** (was 10.9%).
  - **Human proxy (`table` / `table_plus`, 64 games each)**:
    - `random`: `415–10` (97.6%) / `408–16` (96.2%); lift concessions **8** in 128 games (vs `v4.4.14`'s 19).
    - **`auto` (FIRST checkpoint to unlock `ShotSelector(mode='auto')`!)**: **`380–8` (97.9%) / `415–10` (97.6%)** — **0.141 GA/min**, **only 5 lift goals conceded in 128 games (−74% vs `v4.4.14`!)**, **0.0 s stall across all 128 games**, peak load **0.745 / 0.756**, route mix 20% left / 60% right / 20% straight (`entropy=1.37 bits`, `free_share=62%`, `classifier_agreement=96%`).
    - `free`: `368–6` (98.4%) / `379–12` (96.9%), 88% right bank (confirming `auto` is the right deployment mode for variety).
  - Head-to-head (`random` mode): `22–21` vs `v4.1.2`, `20–30` vs `v4.4.14` (expected while 50% of possessions bootstrapped `free` from scratch).
  - Resting-puck gates (`table-20261119-posts`): **corner PASS 8/8** (`48/48` on 7/8, `46/48` on 1); mid-left rail (`y=0.40–0.50`) stalls **completely eliminated (0.0%)** (were 33–50% in `v4.4.14`); overall stall map 1.9% (front-edge cross-bank `forward-left/right_bank = 12.9%` due to 3.0 s dead-puck grace and 50% free share).

#### Arm C (`v4.5.2`) — Combined Flagship (80.2M steps, 204 updates; Pareto snapshot at 25M registered)
- Resumed from `v4.5.1` (`agent.pt`), 80.2M steps / 70 min, `n_envs=3072`, `workers=12`, `value_warmup=8`.
- Combined all validated winners:
  - `substep_accel_effort_weight=45` (`thresh=35`), `jerk_weight=3.5` (`thresh=200`), `incoming_cap_weight=200` (`thresh=30`)
  - `caps_temporal_weight=0.4`, `caps_spatial_weight=2.5` (`2 mm` noise)
  - `mirror_verified_weight=0.04` (`pre-squash`, cold `<=0.6`)
  - `free_request_share=0.35`, `dead_puck_grace=1.5`
  - Fixed reference pool: `v4.1.2`, `v4.3.12`, `v4.4.14`.
- **Monotonic training curve (u=1 → u=204)**:
  - `accel_duty`: `5.29% → 2.96%` (−44%), `jerk_effort`: `1.531 → 0.876` (−43%), `capsT`: `0.0288 → 0.0170` (−41%), `substep_accel_effort`: `0.181 → 0.125` (−31%), `reversals`: `27.9 → 19.5 /min` (−30%), `capsS`: `0.000469 → 0.000379` (−19%), `mv_loss`: `0.153 → 0.055` (−64%), `ev=0.987`, `kl=0.0082`.

### Full Pareto Comparison (`table-20261119-posts`, CUDA evals)

| Metric | `v4.1.2` (`max`) | `v4.4.14` (`calm`) | `v4.5.0` (Arm A) | `v4.5.1` (Arm B) | **`v4.5.2@25M`** (registered) | `v4.5.2@50M` | `v4.5.2@80M` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Human proxy `random` (128g) GF–GA | — | 896–26 (97.2%) | 803–25 (97.0%) | 823–26 (96.9%) | **817–24 (97.1%)** | 767–22 (97.2%) | 692–29 (96.0%) |
| Human proxy `auto` (128g) GF–GA | unusable | unusable | unusable | 795–18 (97.8%) | **738–9 (98.8%!)** | **743–15 (98.0%)** | 723–33 (95.6%) |
| `auto` GA/min / lift goals (128g) | — | — | — | 0.141 / 5 | **0.070 / 6** | **0.117 / 3** | 0.258 / 12 |
| `random` lift goals (128g) | — | 19 | **10** | **8** | **12** | **10** | **8** |
| On-target accuracy (`table` / `table_plus`) | — | 69.8% / 70.4% | 72.6% / 72.9% | 69.6% / 69.5% (`auto`) | **72.8% / 72.5% (`auto`)** | **75.2% / 74.8% (`auto`)** | 73.5% / 72.9% (`auto`) |
| `\|accel\| > 60` duty (`eval_playability`) | 6.07% | 2.43% | 1.95% | — | **1.82%** | **1.49%** | **1.22%** |
| Reversals ≥ 1.5 / ≥ 3.0 (/min) | 49.0 / 3.72 | 19.9 / 0.09 | 15.6 / 0.06 | — | **14.3 / 0.00** | **11.1 / 0.06** | **13.4 / 0.09** |
| RMS accel / idle cap p50–p90 (m/s²) | 28.0 / 8.5–10.4 | 21.9 / 6.9–8.0 | 21.0 / 6.3–7.2 | — | **20.7 / 6.0–6.7** | **19.5 / 5.9–6.6** | **19.4 / 6.1–6.8** |
| Incoming lunge mean / p90 (mm) | 137 / 286 | 27 / 87 | 22 / 66 | — | **20 / 81** | **22 / 69** | **18 / 70** |
| Substep 2.5 ms peak RMS / p90 (m/s²) | — | 42.5 / 80.0 | 40.5 / 76.5 | 41.5 / 77.7 | **40.1 / 75.6** | **37.5 / 71.1** | **37.8 / 70.9** |
| Jerk RMS / p90 (m/s³) | — | 957 / 1422 | 871 / 1290 | 914 / 1358 | **845 / 1265** | **784 / 1135** | **730 / 1088** |
| Action delta `\|\|da\|\|₂` p90 / 2mm shift | — | 0.578 / 0.0428 | 0.570 / 0.0414 | 0.553 / 0.0472 | **0.530 / 0.0397** | **0.497 / 0.0261** | **0.498 / 0.0359** |
| Rail drill cold L/R untouched | — | 5.2% / 0.0% | 2.1% / 4.2% | **1.0% / 0.0%** | **2.1% / 1.0%** | 5.2% / 0.0% | 2.1% / 1.0% |
| Corner gate (8 × 48 trials) | PASS | PASS (48/48) | **PASS (48/48 all 8)** | PASS (min 46/48) | **PASS (min 47/48)** | PASS (min 46/48) | FAIL (min 45/48) |
| Head-to-head vs `v4.1.2` (`random`, 64g) | — | 23–18 | **23–10** | 22–21 | 14–15 | 18–21 | 25–26 |
| Head-to-head vs `v4.4.14` (`random`, 64g) | — | 17–24 (self) | 15–27 | 20–30 | **27–28** | 19–26 | 12–36 |

### Interpretation, Saved Replays & Next Actions

1. **Best overall registered checkpoint: `v4.5.2` (`agent_step_2937585664.pt`, 25M snapshot)** — best Pareto trade-off across strength, smoothness, rail symmetry, corner pass, and `auto`-mode dominance (`99.2% / 98.5%`, `0.070 GA/min`, `0.00` hard reversals, `0.73` peak load, level head-to-head with `v4.4.14` and `v4.1.2`).
2. **Strongest pure explicit-request (`random`) smoothness upgrade: `v4.5.0`** — beats `v4.1.2` `23–10`, passes corners `384/384`, cuts side-rail stalls to `5.4%`, halves mallet-lift goals (`19 → 10`), and cuts `|accel|>60` duty 20% / reversals 22%.
3. **Why `incoming_cap_p50` stayed near 96–98 m/s² even at weight 200**: during incoming shots the cap pre-tanh mean sits deeply saturated (`>+2.0`, `tanh' < 0.07`), so even a strong reward penalty barely moves the saturated cap slot in 200 updates. **Concrete next action**: add a direct pre-squash cap regularization or `tanh` temperature/bound for non-strike incoming states, or train with `--std-floor` boosted specifically on the cap dimension during incoming shots so PPO explores 40–70 m/s² caps cleanly!
4. **Web UI replays saved** under `ai/recordings/`:
   - `v4.5.2-25m-auto_*` (`v4.5.2` registered 25M snapshot in `auto` mode)
   - `v4.5.2-50m-auto_*` (`v4.5.2` 50M snapshot in `auto` mode)
   - `v4.5.2-random_*`, `v4.5.2-auto_*` (`v4.5.2` 80M snapshot)
5. **Physical hardware status**: Simulation only — `latest` (`v4.1.2`) and `calm` (`v4.4.14`) deployment defaults were NOT changed. When ready for an authorized table test:
   ```bash
   bash ai/bin/play.sh --policy neural:v4.5.2 --shot-type auto --tension 1.5
   ```






