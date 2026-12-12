# Offense Hillclimb & Surgical Smoothness Study (2026-12-10, `v4.6.x`)

## Objective

Push the neural air hockey AI beyond `v4.5.2` by making its **offense markedly faster, sharper, more accurate inside the goal posts, and tactically opponent-aware** — while **preserving** the low-jitter smoothness, calm defense (`1/81` conceded on real table), and resting-puck reliability achieved in `v4.5.2`.

## Evidence-Driven Diagnosis (ONLY Most Recent Session: `20261209-221028`, Fixed Motor Gains)

Forensic audit of `logs/run_policy/20261209-221028` (`v4.5.2` @ 25M, `--shot-type auto`, 3.80 active min, 89 robot shots, 81 incoming shots) paired with stiff-vs-compliant sim sweeps revealed:

1. **Defense & smoothness are working great on the real table**:
   - **81 incoming shots** (`p50 = 6.34 m/s`, `p90 = 8.41 m/s`, `max = 9.76 m/s`) → only **1 goal conceded** (`98.8%` save rate).
   - Realized `|a| > 60` duty = **1.04%** (vs `3.19%` for `v4.4.14` on Nov 22), far-half cap `> 80` = **0.0%**, `cam vs ctl` error p50 = **4.3 mm**, rest spells `>= 1.5 s` = **1** (`2.5 s`).
2. **Why offense felt slow (`5.89 m/s` median exit; `5.72 m/s` on `free`) — four root causes**:
   - **6.0 m/s prepared-shot reward ceiling**: `game_prepared_shot_weight` saturated at `6.0 m/s` (`clip((speed - 2)/4, 0, 1)`). In soft sim (`gain=2.8`), a lazy `4.4 m/s` mallet swing got `6.96 m/s` via cable slingshot — on the stiffer real table (`gain ~ 0–0.5`), that same `4.2–4.5 m/s` swing dropped straight to **`6.01 m/s`**. Yet hardware cleanly hit **`7.5–8.5 m/s`** when swinging at `5.4–6.4 m/s` / `75–92 m/s²` (`max = 8.48 m/s`, `0.00%` guarded).
   - **Offensive strikes were paying full smoothness drag**: `own_motion_scale` was hardcoded to `1.0` on `accel_duty`, `accel_effort`, `substep_accel_effort`, `jerk_effort`, and `caps_temporal` applied at full strength (`0.4`) during strike windup/acceleration, holding median strike accel to **`57.7 m/s²`** instead of `75–90 m/s²`.
   - **`free` (`req=none`, 61% of shots in `auto`) was slower (`5.72 m/s` vs `6.13–6.63 m/s`) and 85.5% right-bank collapsed** (`47 R / 6 L / 2 S`, only 2 straight shots when free).
   - **Bank shots lived on the post edge**: `v4.5.2` aimed bank shots near the outer post (`+31..+57 mm` in sim, `p75 = +110..+147 mm`), so real-table contact scatter pushed controlled bank shots to `±175 mm` (`23.4%` clean `<= 149 mm`, vs `78.3%` clean on straight shots).

## Hypotheses & Experimental Arms (`v4.6.x`)

All new training hooks are opt-in and training-only (zero deployment overhead):

- **Arm 1 (`v4.6.0`) — Surgical Strike Unleashing + High-Speed Power Ramp**:
  - Resume `v4.5.2` (25M).
  - Exempt own-possession strikes from smoothness drag (`--own-motion-scale 0.15`, `--caps-temporal-own-scale 0.15`), keep full defense/idle smoothness (`4×`/`25×` + CAPS).
  - Raise speed ceiling (`--prepared-shot-speed-max 9.5 --prepared-shot-speed-exponent 1.5 --shot-speed-scale 9.5`), add `v4.5.2` to `--opponent-reference`, widen compliance down to `gain: [0.0, 3.0]` so the policy cannot lean on soft-spring slingshot to reach 7+ m/s.
- **Arm 2 (`v4.6.1`) — Experimental: Open-Lane Anti-Defender Aiming + Verified `free`-Shot Symmetry + Clean Post Margin**:
  - Builds on Arm 1's recipe (or resumes `v4.5.2` in parallel/sequence) + `--mirror-free-weight 0.04` (left-right mirroring of verified fast `free` possessions), `--prepared-shot-open-weight 180` (fast shots away from opponent mallet), `--prepared-shot-clean-margin 0.11` (pull bank shots safely inside posts).
- **Arm 3 (`v4.6.2`+) — Evidence-Driven Iteration**:
  - Combines the verified winners from Arms 1 & 2, tests stronger opponent pressure / pre-squash incoming-cap pull-down or longer convergence, and selects the best Pareto snapshot.

## Success & Stopping Criteria
- **Offense (primary)**:
  - Stiff-sim (`gain=0.3`) & `table-20261119-posts` controlled shot median speed: **`6.03 / 6.66 m/s` → `>= 7.2 / 7.8 m/s`** (`p90 >= 8.5–9.5 m/s`, mallet strike speed `4.5 → >= 5.5 m/s`).
  - `free` route symmetry: eliminate 85% right-bank collapse (balanced L/R + tactical straight) and bring `free` shot speed up to parity with explicit requests.
  - Decisive head-to-head wins vs `v4.1.2`, `v4.4.14`, AND `v4.5.2` (both `random` and `auto`), plus stronger scoring vs `table_plus` and `elite` human proxies!
- **Defense & smoothness (non-regression gates)**:
  - Keep `auto` human-proxy conceded rate `<= 0.12 GA/min`, mallet-lift goals low, idle cap `<= 7 m/s²`, far-half cap `> 80` near `0%`, incoming lunge `<= 30 mm`, peak load `< 0.85`, corners PASS 8/8, cold rails `<= 3%`.

## Results Log

### Baseline (`v4.5.2` @ 25M, `agent_step_2937585664.pt`)
- **Stiff sim (`gain=0.2–0.5`, matches fixed-gain real table)**:
  - `random`: ctrl speed p25/p50/p75/p90 = **5.48 / 6.20 / 6.79 / 7.14 m/s**, `>=7`: **16.3%**, `>=8`: **0.5%**, `mal_v p50/p90` = **4.55 / 5.01 m/s**, `strike_ra p50` = **59.8 m/s²**, duty `1.52%`, jerk `831`, far cap `10.3/22.5`, 2 mm noise `0.0446`.
  - `free`: ctrl speed p50/p90 = **6.14 / 6.87 m/s**, `>=7`: **6.0%**, `>=8`: **0.5%**, `mal_v p50/p90` = **4.47 / 4.82 m/s**; routes **76.4% R / 22.0% S / 1.6% L** (L: `0.90 m/s`, `0.0%` clean!).
- **Compliant sim (`table-20261119-posts`)**:
  - `random`: ctrl speed p50/p90 = **7.01 / 8.48 m/s**, `>=7`: **50.4%**, `>=8`: **17.0%**, `mal_v p50/p90` = **4.55 / 5.05 m/s**, duty `1.74%`, jerk `905`.
  - `free`: ctrl speed p50/p90 = **6.76 / 8.34 m/s**, `>=7`: **38.9%**, `>=8`: **15.0%**, routes **73.4% R / 25.6% S / 1.0% L**.
- **Human proxy `auto` (48 games × 60 s each)**:
  - `table`: **316–6** (98.1%, 6.58 GF/m, 0.125 GA/m, 3 lift, load 0.761)
  - `table_plus`: **295–12** (96.1%, 6.15 GF/m, 0.250 GA/m, 7 lift, load 0.735)
  - `elite`: **294–18** (94.2%, 6.12 GF/m, 0.375 GA/m, 4 lift, load 0.736)
- **Head-to-head (64 × 60 s, equal compliant+lifting ends)**:
  - `random`: **48–16** vs `v4.1.2`, **38–24** vs `v4.4.14`, **24–21** vs `v4.5.2`.
  - `auto`: **19–22** vs `v4.4.14`, **19–20** vs `v4.5.2` (confirming `free`'s slow/predictable right-bank hurts vs strong defenders!).

### Completed & Active Runs

#### Arm 1 (`v4.6.0`) — Surgical Strike Unleashing + High-Speed Power Ramp (101M steps, 128 updates, 39 min)
- Resumed from `v4.5.2` (25M), `n_envs=6144`, `workers=16`, `minibatch=4096`, `own_motion_scale=0.15`, `caps_temporal_own_scale=0.15`, `prepared_shot_speed_max=9.5`, `exponent=1.5`, `weight=420`, `shot_speed_scale=9.5`, `gain=[0.0,3.0]`, `v4.5.2` added to refs.
- **Stiff sim (`gain=0.2–0.5`, real-table match) at 101M (`agent.pt`)**:
  - `random`: ctrl speed p50/p90 = **6.79 / 8.07 m/s** (vs `v4.5.2` 6.20/7.14), `>=7`: **41.7%** (16.3%), `>=8`: **11.0%** (0.5%, **22×!**), `mal_v` = **5.03 / 5.65 m/s** (4.55/5.01), `strike_ra p50` = **72.5 m/s²** (59.8), 2 mm noise `0.0377` (better than `v4.5.2`'s `0.0446`), jerk `879`, far cap `12.6/29.8` (slightly up from `10.3/22.5`).
  - `free`: ctrl speed p50/p90 = **6.51 / 7.63 m/s** (6.14/6.87), `>=7`: **28.6%** (6.0%, **4.8×**), `>=8`: **3.1%** (0.5%), `mal_v` = **5.11 / 5.52 m/s**; right bank `dx_p50` pulled to **+9.6 mm** (90.1% clean), straight **61.7% share / 86.8% clean**, but left bank still starved (**1.3%**, `1.22 m/s`).
- **Compliant sim (`table-20261119-posts`)**:
  - `random`: p50/p90 = **7.84 / 9.48 m/s** (7.01/8.48), `>=7`: **73.8%**, `>=8`: **46.1%** (17.0%).
  - `free`: p50/p90 = **7.78 / 9.31 m/s** (6.76/8.34), `>=7`: **75.4%**, `>=8`: **41.5%** (15.0%).
- **Human proxy `auto` (48g each)**:
  - `table`: **279–6** (97.9%, 0.125 GA/m, **2 lift goals**, load 0.736)
  - `table_plus`: **270–16** (94.4%, 0.333 GA/m, 5 lift, load 0.749)
  - `elite`: **318–17** (**94.9%, 6.62 GF/m** — beats `v4.5.2`'s 294–18 / 94.2%!)
- **Head-to-head (64 × 60 s, equal ends)**:
  - `random`: `31–26` vs `v4.1.2`, `30–37` vs `v4.4.14`, **`23–22`** vs `v4.5.2`.
  - `auto`: `32–39` vs `v4.4.14` (up from `v4.5.2`'s `19–22` in GF!), **`24–22`** vs `v4.5.2`.
- **Diagnosis for Arm 2 & Arm 3**:
  - Unleashing strike speed worked dramatically (+0.6–1.0 m/s median, 22× more 8+ m/s stiff shots, beats `elite` harder, beats `v4.5.2` in both modes, only 2 lift goals vs `table`).
  - Two clean gaps to fix: (1) `free` left bank is still starved without `--mirror-free-weight`, and (2) `game_prepared_shot_weight=420` vs `game_goal_weight=600` caused slight accuracy/defense slippage in H2H (`30–37` vs `v4.4.14`) and `far_cap` crept up (`10.3 → 12.6`).

#### Arm 2 (`v4.6.1`) — Open-Lane Aiming + Verified `free`-Shot Symmetry + Clean Post Margin (125M steps, 50 min)
- Resumed from `v4.6.0` (`agent.pt`), `own_motion_scale=0.08`, `caps_temporal_own_scale=0.10`, `far_cap_weight=80 @ 25 m/s²`, `free_request_share=0.45`, `prepared_shot_speed_max=10.5`, `exponent=1.7`, `weight=480`, `prepared_shot_open_weight=220`, `prepared_shot_clean_margin=0.11`, `mirror_free_weight=0.04`, `v4.6.0` in refs.
- **BREAKTHROUGH RESULTS (`agent.pt`, 125M)**:
  - **Stiff sim (`gain=0.2–0.5`, real-table match)**:
    - `random`: ctrl speed p50/p90 = **7.35 / 8.43 m/s** (vs `v4.5.2` 6.20/7.14, **+1.15 / +1.29 m/s!**), `>=7`: **63.4%** (16.3%), `>=8`: **20.9%** (0.5%, **42×!**), `mal_v` = **5.54 / 6.02 m/s**, `strike_ra p50` = **78.8 m/s²** (59.8), clean accuracy S/L/R = **89.5% / 84.1% / 87.3%** (`dx` `-16.5 / -11.5 / +3.9 mm`), **2 mm noise shift = 0.0232 (−48% vs `v4.5.2`!)**.
    - `free`: ctrl speed p50/p90 = **7.18 / 8.30 m/s** (`7.33` @ 101M), `>=7`: **56.9%**, `>=8`: **19.8%** (**40×!**), `mal_v` = **5.65 / 6.04 m/s**, right bank **7.58 m/s at −3.5 mm bullseye** (`84.7%` clean), straight **6.92 m/s** (`87.2%` clean).
  - **Compliant sim (`table-20261119-posts`)**:
    - `random`: p50/p90 = **8.54 / 10.29 m/s** (`>=7`: **86.5%**, `>=8`: **63.5%**).
    - `free`: p50/p90 = **8.59 / 10.39 m/s** (`>=7`: **86.8%**, `>=8`: **66.3%**).
  - **Human proxy `auto` (48g each)**:
    - `table`: **330–5** (**98.5%**, 6.88 GF/m, **0.104 GA/m**, 3 lift, load 0.753)
    - `table_plus`: **332–12** (**96.5%**, 6.92 GF/m, 0.250 GA/m, 6 lift, load 0.733)
    - `elite`: **339–12** (**96.6%**, **7.06 GF/m**, **0.250 GA/m**, **3 lift**, load 0.771 — vs `v4.5.2`'s 294–18 / 94.2%!)
  - **Head-to-head (64 × 60 s, equal ends — DOMINATES EVERY PREDECESSOR)**:
    - `auto`: **41–20** vs `v4.4.14` (was `19–22`!), **41–20** vs `v4.5.2` (**2.05×**!).
    - `random`: **38–15** vs `v4.1.2`, **42–26** vs `v4.4.14`, **43–21** vs `v4.5.2` (**2.05×**!).
  - **Remaining targets for Arm 3 (`v4.6.2`)**: (1) `far_cap_p90` crept up (`22.5 → 36.8`) because walk-back wasn't bounded by `--far-cap-brake-seconds 0.25`; (2) `incoming_cap_p50` still saturated at `98.5 m/s²`; (3) `free` left bank still low (`1–4%`, needs stronger `--mirror-free-weight`).

#### Arm 3 (`v4.6.2`) — Killer Instinct + Pre-Squash Incoming Cap Pull-Down (125M steps, 50 min)
- Resumed from `v4.6.1` (`agent.pt`), `game_goal_weight=900`, `game_prepared_shot_weight=450`, `prepared_shot_open_weight=240`, `own_motion_scale=0.20`, `reversal_weight=14`, `jerk_weight=5.0`, `far_cap_weight=100 @ 25 m/s²`, `far_cap_brake_seconds=0.25`, `incoming_cap_logit_weight=0.05 @ 65 m/s²`, `mirror_free_weight=0.12`, `v4.6.1` in refs.
- **ALL-TIME RECORD RESULTS (`agent.pt`, 125M)**:
  - **Head-to-head (64 × 60 s, equal ends)**:
    - `random`: **54–15** vs `v4.4.14` (**3.60×!**), **40–13** vs `v4.1.2` (**3.08×!**), **39–18** vs `v4.5.2` (**2.17×!**).
    - `auto`: **47–26** vs `v4.4.14`, **41–23** vs `v4.5.2`.
  - **Human proxy `auto` (48g each)**:
    - `table`: **337–3** (**99.12%**, 7.02 GF/m, **0.062 GA/m**, 0 clean GA, 3 lift, load 0.774).
    - `table_plus`: **323–15** (95.6%, 6.73 GF/m, 10 lift, load 0.761).
    - `elite`: **344–14** (**96.1%**, **7.17 GF/m**, **0 lift goals!**, load 0.762).
  - **Playability (`table`, 32g)**: **240–2 (99.2%, 0 clean GA!)**, idle cap **6.4 / 7.3**, idle jump p90 **5.68 mm** (was 9–10 mm!), forward lunge **18 / 58 mm** (calmest ever!), `all ticks cap > 80` **8.4%** (halved from 17.5%), `far-half cap > 80` **5.4%** (halved from 12.7%), peak load **0.77** (`0.0 s >= 0.95`).
  - **Hidden substep-spike loophole crushed**: `incoming_cap` **46.4 / 58.6 m/s²** (was 98.3 / 100!), incoming 2.5 ms substep peak **42.2 m/s²** (−47%!), `hidden_spike_incoming` **6.67%** (was **76.0%**, −91%!), `hidden_spike_all` **4.68%** (was 12.0%), 2 mm noise **0.0253–0.0284**.
  - **Resting-puck & rail gates**: **PERFECT `384/384` corners** (`48/48` all 8 cells!), overall rail drill **8.1%** untouched (`4.2%` cold L / `6.2%` hot L).
  - **Stiff & compliant shot speed**: stiff `random` **7.38 / 8.49 m/s** (**7.66 / 8.72 m/s**, `34.4% >= 8 m/s` at `+101M`!), stiff `free` **7.28 / 8.31 m/s** (`7.49 / 8.55 m/s` at `+101M`!), compliant `random` **8.63 / 10.29 m/s** (`69.2% >= 8 m/s`!).
  - **Even stronger `+101M` snapshot (`agent_step_3263954944.pt`)**:
    - **Head-to-head**: `random` **39–6** vs `v4.1.2` (**6.5×!**), **59–21** vs `v4.4.14`, **51–19** vs `v4.5.2`; `auto` **56–20** vs `v4.4.14`, **49–20** vs `v4.5.2`!
    - **Human proxy `auto` (144g total)**: `table` **349–9**, `table_plus` **333–8 (97.7%, 4 lift)**, `elite` **338–14 (96.0%, 4 lift)** → **1,020–31 (97.1%, 7.08 GF/m)**!
    - **Playability (`table`, 32g)**: **245–4** (only **2 lift events / 1 lift goal** in 32 min!), forward lunge **15 / 51 mm** (all-time calmest!), idle cap **6.1 / 6.9**, idle jump p90 **5.82 mm**, `far-half cap > 80` **5.4%**, `all cap > 80` **8.2%**, load peak **0.76**, reversals **36.3 / 1.97 /min**.
    - **Speed**: stiff `random` **7.66 / 8.72 m/s** (`>=7`: 70.8%, `>=8`: **34.4%**), stiff `free` **7.49 / 8.55 m/s** (`>=8`: 25.4%), compliant `random` **8.90 / 10.82 m/s** (`>=8`: **76.0%**), `inc_cap p50 = 46.5 m/s²`, 2 mm noise `0.0252`.
  - **One remaining target for Arm 4 (`v4.6.3`)**: `reversals >= 1.5 / >= 3.0 = 36.3–38.4 / 1.97–2.28 /min` in `eval_playability` stayed elevated because `own_motion_scale=0.20` also scaled down `reversal_weight` during own possession (`0.20 * 14 = 2.8`), allowing whippy windup reversals. Decoupling `--own-reversal-scale 1.0` keeps forward strike acceleration unleashed while enforcing smooth single-stroke windups!

#### Arm 4 (`v4.6.3`) — Global Reversal Penalty Ablation (125M steps, failed corner gate)
- Resumed from `v4.6.2` (`agent.pt`), `own_motion_scale=0.18`, **`own_reversal_scale=1.0`** (applied globally, *without* corner exemption), `reversal_weight=12`, `game_goal_weight=1100`, `game_prepared_shot_weight=480`, `prepared_shot_open_weight=260`, `far_cap_weight=120 @ 25 m/s²`, `far_cap_brake_seconds=0.25`, `incoming_cap_logit_weight=0.04 @ 62 m/s²`, `mirror_verified_weight=0.06`, `human_proxy_tiers=table,table_plus,elite`, `v4.6.2` in refs.
- **What worked dramatically**:
  - Proved decoupling `--own-reversal-scale` works on open-table smoothness: hard reversals `>= 3 m/s` cut **−60%** (`2.28 → 0.91 /min`), incoming lunge **`13 / 46 mm`**, `hidden_spike_incoming` **`2.26%`**, `incoming_cap 43.3 m/s²`, only **4 lift goals in 144 proxy games** (`table_plus 307–5`), H2H `49–13` vs `v4.5.2` (`auto`) & `49–13` vs `v4.1.2` (`random`).
- **Why it is NOT for deployment**:
  - **FAILED the corner resting-puck gate** across all snapshots (`left/left_bank` `33–45/48` untouched) because applying `own_reversal_scale=1.0 × 12` globally penalized the short back-and-forth scoop needed to clear a puck pinned in a corner pocket (`ANCHOR_RAIL` / `kind == 0`).
- **Fix**: Exempted `ANCHOR_RAIL` and `kind == 0` corner/rail drills from `own_reversal_scale` in `ai/airhockey/neural_training.py`, verified with unit tests (`test_neural_smoothness.py`), and launched Arm 5 (`v4.6.4`).

#### Arm 5 (`v4.6.4`) — **FLAGSHIP**: Corner-Exempt Single-Stroke Cannon + Resting-Puck Polish (75M steps, 30 min)
- Resumed from `v4.6.2@101M` (`agent_step_3263954944.pt`), `own_motion_scale=0.18`, **corner-exempt `own_reversal_scale=0.75`** (`reversal_weight=10`), `dead_puck_weight=120 @ 1.0 s`, `stationary_failure_penalty=1200`, `reach_edge_drill_fraction=0.45`, `game_goal_weight=1000`, `game_prepared_shot_weight=480`, `prepared_shot_open_weight=250`, `far_cap_weight=110 @ 25 m/s²`, `far_cap_brake_seconds=0.25`, `incoming_cap_logit_weight=0.04 @ 62 m/s²`, `mirror_verified_weight=0.06`, `mirror_free_weight=0.12`, `human_proxy_tiers=table,table_plus,elite`, `v4.6.2` in refs.
- **FULL SUITE RESULTS (`runs/v4.6.4/agent.pt`, 75M)**:
  - **Stiff sim (`gain=0.2–0.5`, real-table match)**:
    - `random`: ctrl speed p25/p50/p75/p90 = **6.94 / 7.57 / 8.11 / 8.64 m/s** (vs `v4.5.2` 5.48/6.20/6.79/7.14 — **+1.37 / +1.50 m/s!**), `>= 7 m/s`: **70.9%** (vs 16.3%), `>= 8 m/s`: **30.4%** (vs 0.5%, **61×!**), `mal_v p50/p90` = **5.64 / 6.12 m/s** (4.55/5.01), `strike_ra p50` = **78.5 m/s²** (59.8), clean accuracy S/L/R = **87.3% / 89.9% / 75.3%**, **jerk RMS = 812** (EVEN LOWER than `v4.5.2`'s 831!), **2 mm noise = 0.0253 (−43% vs `v4.5.2`!)**, `inc_cap p50 = 42.7 m/s²`.
    - `free`: ctrl speed p50/p90 = **7.38 / 8.32 m/s** (`+1.24 / +1.45 m/s` vs `v4.5.2`), `>= 7`: **66.2%** (6.0%), `>= 8`: **21.4%** (0.5%, **43×!**), jerk RMS **761**.
  - **Compliant sim (`table-20261119-posts`)**:
    - `random`: p50/p90 = **8.76 / 10.18 m/s**, `>= 7`: **88.7%**, `>= 8`: **67.6%** (vs 17.0%).
    - `free`: p50/p90 = **8.36 / 9.90 m/s**, `>= 7`: **85.3%**, `>= 8`: **60.0%** (vs 15.0%).
  - **Human proxy `auto` (144 games × 60 s total)**:
    - `table` (48g): **322–4** (**98.77%**, 6.71 GF/m, **0.083 GA/m**, **0 lift goals**, load 0.784)
    - `table_plus` (48g): **316–8** (**97.53%**, 6.58 GF/m, **0.167 GA/m**, 4 lift goals, load 0.789)
    - `elite` (48g): **360–16** (**95.74%**, **7.50 GF/m — all-time high!**, 4 lift goals, load 0.774)
  - **Head-to-head (64 × 60 s, equal compliant+lifting ends)**:
    - `random`: **45–13** vs `v4.1.2` (**3.46×**), **52–26** vs `v4.4.14` (**2.00×**), **48–25** vs `v4.5.2` (**1.92×**), `32–40` vs `v4.6.2@101M`.
    - `auto` (live deployment mode): **43–33** vs `v4.4.14`, **45–21** vs `v4.5.2` (**2.14×**), **`38–28` vs `v4.6.2@101M`**!
  - **Playability, Substep Smoothness, Resting-Puck & Rail Gates (ALL PASS)**:
    - Playability (`table`, 32g): **240–4** (3 lift events, 2 lift goals), idle cap **6.1 / 6.9 m/s²**, `far-half cap > 80` **4.0%**, `all ticks cap > 80` **7.2%**, `|accel| > 60` duty **3.90%**, rms accel **22.3**, **reversals ≥1.5 / ≥3.0 = 29.6 / 0.25 /min** (**8× drop** in hard reversals vs `v4.6.2`!), **incoming lunge 11 / 39 mm (all-time calmest!)**, peak load **0.79 (`0.0 s >= 0.95`)**, idle jump `0.86 / 6.17 mm`.
    - Substep/jerk (`eval_sim2real`): `all_peak_p90 61.3`, `all_jerk_rms 852`, `hidden_spike_all 3.46%`, **`incoming_cap 43.6 / 57.6 m/s²`**, **`incoming_peak 40.8 / 43.5 m/s²`**, **`hidden_spike_incoming 5.69%`** (down from **76.0%**!), `spatial_noise_shift_2mm 0.0243`.
    - **Corners: PERFECT `384/384` PASS** (`48/48` all 8 cells, `0.29–0.57 s` first touch).
    - **Games rest-spell gate (128 games): PASS — `0` rest spells `>= 1 s` in all 128 games** (`table` 484–8 longest 0.6 s, `table_plus` 496–18 longest 0.6 s → **980–26, 97.4%**).
    - **Stall map (1632 trials)**: **2.0%** untouched (cut 3× from `v4.6.2`'s 5.8%; `start beside 0.0% (0/816)`, `back 0.0%`, `corner 0.0%`, `mid 0.2%`, `rail 4.2%`, `forward 5.3%`).
    - **Rail drill**: **6.8% overall untouched (all-time best!)** — `cold L 1.0%`, `hot L 0.0%`, `cold R 0.0%`, `hot R 26.0%`.

#### Arm 6 (`v4.6.5`) — **FLAGSHIP (`table-20261211-posts`)**: Calibrated 40 g Puck + 240 g Mallet + Crisp Aiming (151M steps, 61.9 min; registered `+100.7M` Pareto snapshot)
- **Motivation (2026-12-11 live sessions `20261211-222923` & `20261211-223049`, `v4.6.4`)**:
  - Switching to the livelier 40 g puck + 240 g mallet (`table-20261211-posts`: `drag_b [0.011,0.019]`, `wall_restitution [0.77,0.89]`, `wall_tangential [0.86,0.98]`, `puck_mass [0.036,0.044]`, `paddle_mass 0.240`, `SpeedRestitution 0.38–0.54 → 0.24–0.38`, `mallet_compliance delay_s [0.004,0.009] / gain [0.6,1.4]`) exposed three specific `v4.6.4` weaknesses: (1) right-bank shots pushed outward (`dx = +103.9..+116.2 mm`, `free` clean only `62.8%`, wide misses `15.8%`), (2) drifting-away pucks (`pre_vy > 0.15`) dropped to `60.5%` clean in `free` (`72.8%` in `random`), and (3) `free` was slower than explicit requests (`7.78` vs `8.12 m/s`).
- **Recipe**: Resumed from `runs/v4.6.4/agent.pt` (`step=3,339,452,416`) on `--sim-profile table-20261211-posts` (with `mallet_compliance far_body=true` for equal self-play ends and `v4.6.4` `mallet_lift`), `--free-request-share 0.60`, `--prepared-shot-open-weight 120`, `--game-prepared-shot-weight 540`, `--prepared-shot-clean-margin 0.11`, `--prepared-shot-speed-max 10.0`, `--prepared-shot-speed-exponent 1.5`, `--game-goal-weight 1000`, `--own-reversal-scale 0.45`, `--mirror-free-weight 0.08`, and `v4.6.4` added to `--opponent-reference`; all `v4.6.4` defense/smoothness/resting-puck settings preserved.
- **Snapshot comparison on `table-20261211-posts` (apples-to-apples vs `v4.6.4`)**:

| Model / Snapshot | `free` spd p50/p90 (`<=120` / `cln 148.6` / `mth 189.3` / `wide >250`) | `free` still / drift cln | `random` spd p50/p90 (`<=120` / `cln` / `wide`) | Proxy `auto` 144g (`table` / `t+` / `elite`, lift) | H2H vs `v4.6.4` (`rand` / `auto`) | H2H vs `v4.5.2` / `v4.4.14` / `v4.1.2` (`auto`) | Corners / 64g Rest ≥4s / Stall / Rail |
|---|---:|---:|---:|---|---|---|---|
| `v4.6.4` (base) | 7.78/8.99 (`53.5%` / `62.8%` / `73.7%` / `15.8%`) | 74.2% / 60.5% | 8.12/9.28 (`68.4%` / `74.3%` / `11.2%`) | 958–20 (313–3 / 275–6 / 370–11, 2 lift) | 26–16 / 21–23 | 36–11 / 24–13 / 55–10 | — / — / — / 7.8% |
| `v4.6.5` (`+75.5M`) | 8.61/9.74 (`57.0%` / `74.9%` / `84.4%` / `8.8%`) | 76.5% / 74.5% | 8.47/9.83 (`74.3%` / `82.4%` / `6.1%`) | 1,198–22 (453–3 / 343–4 / 402–15, 4 lift) | 18–14 / 24–17 | 54–10 / 40–15 / 70–10 | 384/384 / **FAIL 1 (6.4s)** / 1.6% / 11.5% |
| **`v4.6.5` (`+100.7M`, REGISTERED)** | **8.60/9.79 (`85.4%` / `88.6%` / `91.9%` / `4.5%`)** | **89.3% / 88.4%** | **8.62/9.77 (`81.0%` / `86.4%` / `5.0%`)** | **1,103–13 (98.84%: 350–1 / 338–3 / 415–9, 3 lift)** | **22–15 / 24–14** | **34–7 / 40–18 / 69–9** | **384/384 / PASS 0 (1.9s) / 1.7% / 11.7%** |
| `v4.6.5` (`+151.0M`) | 8.67/9.88 (`77.5%` / `82.3%` / `86.8%` / `9.4%`) | 88.5% / 81.3% | 8.61/9.89 (`83.0%` / `86.5%` / `6.5%`) | 1,188–19 (397–5 / 361–3 / 430–11, 5 lift) | 17–16 / 20–15 | 48–13 / 32–16 / 73–9 | 382/384 / PASS 0 (2.1s) / 3.0% / 20.1% |

- **Why `+100.7M` (`agent_step_3440115712.pt`) is the undisputed Pareto champion**:
  - **Accuracy breakthrough**: pulls right-bank aim from `+103.9 / +116.2 mm` (`v4.6.4`) straight into the clean slot (`+24.1 / +25.4 mm`, `92.5%` clean in `free`, `89.1%` clean in `random`), slashes `free` wide misses **−72%** (`15.8% → 4.5%`), and lifts drifting-away (`pre_vy > 0.15`) clean accuracy by **+27.9 pp** (`60.5% → 88.4%`) in `free` and **+13.3 pp** (`72.8% → 86.1%`) in `random`!
  - **Best defense & H2H**: concedes only **13 goals in 144 proxy games** (`0.090 GA/min`, `98.84%` share, `table 350–1`, `table_plus 338–3` with 0 lift goals, `elite 415–9` at `8.65 GF/min`, peak load `0.767`), and beats `v4.6.4` head-to-head in BOTH `random` (**22–15**) and `auto` (**24–14**), plus `v4.5.2` (**29–6 / 34–7**), `v4.4.14` (**25–14 / 40–18**), and `v4.1.2` (**59–9 / 69–9**).
  - **All safety/smoothness/resting-puck gates PASS**: **PERFECT `384/384` corners** (`48/48` all 8 cells), **0 rest spells `>= 4 s`** in 64 games (`504–12`, longest `1.9 s`), **`1.7%` stall map** (`0/816` start-beside, `0.0%` back/corner, `0.2%` mid), `playability` (`table`, 32g) **281–4** (vs `v4.6.4` `228–3`, idle cap `6.4/7.3`, far-half cap `> 80` `3.2%`, lunge `17/55 mm`, hard reversals `0.59/min`, peak load `0.80` / `0.0 s >= 0.95`), and `sim2real` hidden incoming spikes cut in half to **`1.61%`** (`incoming_cap 42.5 / 53.0 m/s²`, `jerk_rms 899`, `2 mm noise 0.0319`).

## Summary Comparison Table (`table-20261119-posts` historical baseline + `table-20261211-posts` for `v4.6.5`)

| Model | Stiff `random` p50/p90 (`>=8`) | Stiff `free` p50/p90 (`>=8`) | Proxy `auto` (`table` / `t+` / `elite`) | H2H vs `v4.5.2` (`rand` / `auto`) | H2H vs `v4.4.14` (`rand` / `auto`) | Incoming Cap / Hidden Spikes | Lunge p50/p90 | Reversals ≥1.5 / ≥3.0 | Corners / Rest ≥4s / Stall |
|---|---:|---:|---|---|---|---:|---:|---:|---|
| **`v4.5.2` (base)** | 6.20 / 7.14 (`0.5%`) | 6.14 / 6.87 (`0.5%`) | 316–6 / 295–12 / 294–18 | 24–21 / 19–20 | 38–24 / 19–22 | 98.3 / 76.0% | 20 / 61 mm | 14.3 / 0.00 | 384/384 / 0 / ~1.5% |
| `v4.6.0` | 6.79 / 8.07 (`11.0%`) | 6.51 / 7.63 (`3.1%`) | 279–6 / 270–16 / 318–17 | 23–22 / 24–22 | 30–37 / 32–39 | 98.0 / — | — | — | — |
| `v4.6.1` | 7.35 / 8.43 (`20.9%`) | 7.18 / 8.30 (`19.8%`) | 330–5 / 332–12 / 339–12 | 43–21 / 41–20 | 42–26 / 41–20 | 97.9 / 76.0% | 21 / 67 mm | 38.1 / 0.91 | 382/384 / — / — |
| `v4.6.2` (101M) | **7.66 / 8.72 (`34.4%`)** | **7.49 / 8.55 (`25.4%`)** | **349–9 / 333–8 / 338–14** | **51–19 / 49–20** | **59–21 / 56–20** | 46.5 / 9.5% | 15 / 51 mm | 36.3 / 1.97 | 383/384 / 1 (8.5s) / 5.8% |
| `v4.6.3` (ablation) | 7.19 / 8.28 (`18.2%`) | 7.10 / 8.21 (`14.4%`) | 328–6 / 307–5 / 348–16 | 37–24 / 49–13 | 47–25 / 37–28 | **43.3 / 2.26%** | 13 / 46 mm | 31.1 / 0.91 | **FAIL (33/48)** |
| `v4.6.4` (15 g base) | 7.57 / 8.64 (`30.4%`) | 7.38 / 8.32 (`21.4%`) | 322–4 / 316–8 / 360–16 | 48–25 / 45–21 | 52–26 / 43–33 | 43.6 / 5.69% | **11 / 39 mm** | 29.6 / 0.25 | **384/384 / 0 (0.6s) / 2.0%** |
| **`v4.6.5` (100.7M, 40 g FLAGSHIP)** | **8.62 / 9.77 (`table-20261211-posts`)** | **8.60 / 9.79 (`88.6%` cln)** | **350–1 / 338–3 / 415–9** | **29–6 / 34–7** | **25–14 / 40–18** | **42.5 / 1.61%** | 17 / 55 mm | 42.8 / 0.59 | **384/384 / 0 (1.9s) / 1.7%** |

## Saved Web UI Replays (`ai/recordings/`, unversioned)
- `v4.6.5-auto_vs_human-proxy-table-g0.json` (`table` tier, `auto` mode, `table-20261211-posts`)
- `v4.6.5-auto_vs_human-proxy-table_plus-g0.json` (`table_plus` tier, `auto` mode, `table-20261211-posts`)
- `v4.6.5-auto_vs_human-proxy-elite-g0.json` (`elite` tier, `auto` mode, `table-20261211-posts`)
- `v4.6.4-auto_vs_human-proxy-table-g0.json` (`table` tier, `auto` mode, `table-20261119-posts`)
- `v4.6.4-auto_vs_human-proxy-table_plus-g0.json` (`table_plus` tier, `auto` mode, `table-20261119-posts`)
- `v4.6.4-auto_vs_human-proxy-elite-g0.json` (`elite` tier, `auto` mode, `table-20261119-posts`)

## Recommendation
- Use **`v4.6.5`** (`agent_step_3440115712.pt`, available at the top of the Robot UI version dropdown with `shots: best (auto)` automatically selected, or `--policy neural:v4.6.5 --shot-type auto`) as the primary live-table candidate for the 40 g puck + 240 g mallet setup.
- Keep physical deployment defaults (`latest = v4.1.2`, `calm = v4.4.14`) unchanged until `v4.6.5` is validated on the real table.






