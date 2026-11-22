# TanyaoDojo: project log, July to September 2026

The chronological record of the project as it stood on 2026-09-30, kept as it was written: what was tried, in what
order, what each measurement said, and the corrections made along the way. The [README](README.md) has the overview
and the current numbers.

Later work is documented next to its code:

- [`patches/symmetry_augmentation/`](patches/symmetry_augmentation/README.md): 18-way symmetry augmentation of the offline base.
- [`patches/stage1_explore/`](patches/stage1_explore/README.md) and [`patches/calibrated_anchor/`](patches/calibrated_anchor/README.md): online-RL variants.
- [`patches/majsoul_data/`](patches/majsoul_data/README.md): more data from another platform, and a longer-trained control.
- [`patches/data_quality/`](patches/data_quality/README.md): selecting training games by player quality.
- [`patches/online_transfer/`](patches/online_transfer/README.md): whether an offline gain survives online RL.
- [`patches/sequential_eval/`](patches/sequential_eval/README.md) and [`patches/eval_throughput/`](patches/eval_throughput/README.md): cheaper evaluation.

Evaluation protocol throughout: duplicate 1v3 against mortal_v4, seed_key 20260711, pt [90, 45, 0, −135].

## Status (2026-09-30)

Two generations of tech stack, one scorecard:

```mermaid
xychart-beta
    title "Strength milestones vs v4 (avg_pt, higher is better)"
    x-axis ["Offline v11", "Value line rl1 peak", "BC 20k games", "BC 353k games", "BC wide 192x8", "Large net 10-yr pool", "Large net 14-yr pool", "Refined g402", "v2 refined g186"]
    y-axis "avg_pt vs v4" -16 --> 0
    line [-2.50, -1.96, -14.29, -12.52, -8.87, -6.95, -5.76, -5.07, -4.66]
```

| Line | Status | Best | Notes |
|---|---|---|---|
| **Value line** (Mortal stack, online value regression + anchoring) | Own pipeline 100k **-0.64**; offline base scaled up to v4's size (256×54): 100k -2.68, paired vs v11 -0.18 ± 0.62 → capacity ruled out | Fine-tuned from v4 for 40k steps: **+0.123 ± 0.101 over 1.1M games (significant)** — but that is "v4 + our RL" and does not count toward the own-pipeline goal | The gap has been priced down to individual decisions (counterfactual rollouts on the true walls): push/fold -0.15, riichi judgment about -0.18, ordinary tile choice zero; the excess pushing is caused by online RL. GRP truncation shows no visible bias at the decision level. See the A², Step 0, B1 and GRP sections of [RESULTS.md](RESULTS.md) |
| **Mahjax line** (fully GPU-vectorized JAX) | Stopped (2026-09-11) | **-4.66 ± 0.535** (BC base, 100k); best RL 12k -3.38 (z=1.77, not significant) | A clean rerun after fixing the objective mismatch, the wall RNG and the GAE reset was still flat (vs the contaminated line at equal compute: +0.09 ± 1.91); **gap located: offense -95 / defense -13 points per hand, riichi rate 2.41pp below v4 — too passive** |

> **Correction, 2026-09-12: the value line had not "held steady without improving".** When the line was shut down, only
> test_play had been looked at. Re-evaluated under the sacred protocol, the anchored line C' reached **-0.75 ± 1.31** at 12k
> only 9 hours after the anchor weight was relaxed from 0.5 to 0.2 — paired, stronger than rl1_best by **+1.75 (z=2.58)** and
> than the λ=0.5-phase snapshot by +1.56 (z=2.37), whereas the roughly 36 hours at λ=0.5 changed nothing (+0.19, z=0.33).
> Training has been resumed from that snapshot, aiming to match v4. Details in the last section of [RESULTS.md](RESULTS.md).

## Mahjax line architecture

```mermaid
graph LR
    A[Tenhou mjson<br/>2.51M games] -->|mjai parsing + wall reconstruction| B[Replay loop<br/>100% legality]
    B -->|obs_lean 34x20 planes| C[BC dataset<br/>~1.6B decision samples]
    C -->|bc_stream streaming| D[BC base<br/>LeanACNet]
    D -->|magnet anchor| E[league PPO<br/>opponent pool + self-snapshots]
    E -->|rolling checkpoints| F[Eval bridge<br/>libriichi mjai-log]
    D --> F
    F -->|4k/100k duplicate| G[Scorecard vs v4]
```

- **Throughput** (measured): env 300k steps/s (Ada); full PPO training 57.8k steps/s (narrow net, Ada) / 21k (wide net, single 4090)
- **Eval bridge**: stateless events→obs reconstruction (bit-identical over 100 games in a differential test), fallback=0 across 640k decisions

## Full scorecard (same evaluation protocol, directly comparable)

**Value line era** (100k games, ±0.53):

| Date | Model | Method | avg_pt vs v4 |
|---|---|---|---|
| 2026-07 | v1_best | Offline SL (192 wide, most recent 8 years) | -3.99 |
| 2026-07 | **v11** | Offline SL (+ cosine LR) | **-2.50 (offline ceiling)** |
| 2026-07 | v5 | Offline SL (256 wide + defense channels) | -2.67 |
| 2026-07 | v18 | Offline SL (all 18 years of data) | -3.02 |
| 2026-07 | rl1_best | Online RL (value regression + anchor) | -1.96 (100k) |
| 2026-07-24 (re-evaluated 09-12) | **C' final** | **Online value regression + Q anchoring (λ 0.5→0.2)** | **-0.75 ± 1.31 (12k, project best)** |

**Mahjax line** (resolution upgraded as the line progressed: 4k ±2.7 / 12k ±1.54 / **100k ±0.535**):

| Date | Model | Method | avg_pt vs v4 |
|---|---|---|---|
| 07-29 | BC 353k games | BC (narrow net, 1.75M parameters) | -12.52 |
| 07-29 | league run1 @ 270M steps | BC + league RL | -14.81 |
| 08-02 | Wide net, undertrained | BC (192×8, 1 epoch) | -10.53 (undertraining artifact) |
| 08-02 | **Wide net, fully trained** | **BC (192×8, 2 epochs)** | **-8.87 (line best at the time)** |
| 08-03 | Narrow net, 6-year pool v3.5 | BC (+40% data) | -10.46 (narrow-net plateau) |
| 08-04 | league m30lr3 @ 1B steps | BC + league RL | -9.70 |
| 08-04 | league m20lr1 @ 1B steps | BC + league RL | -10.41 |
| 08-05 | league endpoint @ 3B steps | BC + league RL (m20lr1/m30lr3) | -9.19 / -9.41 (flat across six checkpoints; line closed) |
| 08-04 | Large net 256×10 ep1 | BC (10-year pool, val 81.2%) | -6.95 |
| 08-04 | Large net ep2 | BC (overtrained, val falls back to 80.9%) | -9.25 (overtraining regression) |
| 08-06 | Large net × 14-year pool g1080 | BC (peak picked checkpoint by checkpoint, settled at 12k games) | -5.76 ± 1.54 |
| 08-06 | **Refined ft2-g402** | **BC (refined from g1080 at lr 1e-4, settled at 12k)** | **-5.07 ± 1.54 (new best)** |
| 08-08 | 16-year pool, two passes (+2013-14) | BC (+16% data, two epochs back to back) | -5.79 / -5.68 (12k; no gain, data lever exhausted) |
| 08-14 | obs v2, 10-year pool (four checkpoints) | BC (richer observation 34×36+32) | -6.18 / -5.90 / -5.64 / -5.52 (12k) |
| 08-17 | v2 refined g186 | BC (obs v2 + lr 1e-4 refinement) | -4.86 ± 1.54 (12k) |
| 08-21 | **v2 refined g186** | **Same as above · 100k-game milestone** (16M decisions, fallback=0) | **-4.66 ± 0.535 (this line's milestone)** |

A note on the two lines: the value line's strength comes from "fine-tuning on top of Mortal's complete infrastructure";
this line rebuilt the whole stack from scratch and used scaling laws (data / capacity / observation) to squeeze the gap
from -14.3 down to **-4.86**. All three BC levers have now bottomed out (plateau ≈ -5), and the last stretch is handed
to RL — but RL has so far failed four times in a row; see the table below.

## ⚠️ The biggest lesson: training objective ≠ evaluation objective (located and fixed 2026-08-23)

All four RL runs failed (-19.5 / -14.8 / -9.7 / -8.4, each below its own BC base). In hindsight they were traced to
a common root cause that has nothing to do with the choice of algorithm:

| | What RL optimized during training | What the arena scores |
|---|---|---|
| Episode | **One hand** (`round_mode="single"`; the episode terminates as soon as the hand ends) | **The entire hanchan** (8 hands) |
| Reward | **Raw point transfer** (in units of 100 points) | **Placement points [90, 45, 0, −135]** |

**Measured evidence** (measured directly, not inferred from reading the code):

- In `single` mode, 600 steps × 256 envs produce **1541 episodes** → an episode really is a single hand;
- Rewards range over [−120, 130], with samples like `[+30, −10, −10, −10]` and rows summing to ≈ 0 → raw point transfers;
- At game end mahjax writes `order_points` only into `state.round_state.score`, **never into `rewards`**
  — under every `round_mode`.

**Why this one item explains all four failures**: a single-hand raw-point maximizer **has no concept of "fourth place"** —
dropping to fourth costs it nothing extra, so it should be maximally aggressive. And the source of lost points recorded
in every past version of this project is precisely an elevated fourth-place rate. The mismatch also predicts that "more
RL steps make things worse" (which is what we measured), and it explains why the oracle critic was worse than useless:
a more accurate critic only makes the policy converge faster onto the **wrong** objective — the 100× drop in v_loss was
genuine optimization progress on the wrong objective.

**The fix** ([`jax_rl/reward_placement.py`](jax_rl/reward_placement.py)): `round_mode="half"`
+ reward fixed at 0 inside the episode + the arena's own placement points paid at game end. Note that at game end
`auto_reset` swaps the state for a new game and keeps only `(terminated, truncated, rewards)`, so the final scores are
lost — the placements must be computed before the reset and written into `rewards`. Verification: reward is 0 on all
510k non-terminal steps, terminal rewards are exactly a permutation of pt, rows always sum to 0, and the mean under a
random policy is 0.0000 (which incidentally reproduces the algebraic identity `A(π, π) ≡ 0` — with the same policy in
all four seats, the duplicate expectation must be zero).

**First result after the fix (2026-08-23→25, full 1B steps)**: starting from the -4.66 champion base,
11 external evaluations along the way (1600 games each, 277M→982M steps) = **-4.88 ± 0.81**, **statistically level**
with the base.

| | The four earlier runs (wrong objective) | After the fix |
|---|---|---|
| Relative to each run's base | **-3.2 to -10 pt** | **-0.2 pt (level)** |
| The longer it trains | The worse it gets | No longer gets worse |

**"The longer it trains, the worse it gets" has been stopped — but it has not started improving either.** The metrics say
why: `approx_kl≈4e-5/update`, and after a full 1B steps the policy is only `mag_kl=0.011` away from the base — a tight
trust region (ε=0.02) plus only **0.75 hanchan terminals** per rollout left the policy almost unmoved. So the next step
is not a different algorithm but **denser signal**:
GRP potential shaping (`reward_placement.auto_reset_shaped`) trains a potential Φ, "position → expected final placement
points", on 7.52M samples from human games; the reward becomes `Φ(s') − Φ(s)`, with `pt − Φ(s_T)` added at game end.
By the potential-based shaping theorem this is **policy-invariant**; the telescoping holds exactly in measurement (the
reward sum + Φ(s₀) is exactly a permutation of pt), and the share of steps with non-zero reward rises from 0.1% to
**1.10% (signal density ×11)**.

**A warning for similar projects**: the upstream Mahjax paper's own experiments use single-round mode, and this project
ported its PPO hyperparameters wholesale — **including that `round_mode`**. When you port a recipe, first confirm that
its episode boundary and reward definition are the same function as your evaluation objective.

## Key experimental findings (all 4k games, same protocol)

| Experiment | Result | Lesson |
|---|---|---|
| BC data scaling (narrow net) | 20k games -14.3 → 353k games -12.5, **+2.3pt per doubling**; plateaus after 1.05M games | The data lever has a plateau |
| Capacity scaling | 192×8 fully trained **-8.87** (breaks through the plateau); undertrained at 1 epoch it shows a misleading -10.5 | **Wide nets are sensitive to undertraining** |
| Pure self-play PPO | 5B steps -19.5 (below the BC base) | Four seats playing one policy does not transfer (and the **objective was mismatched**; see above) |
| Self-family league (8 arms × 1B-step sweep) | Best -9.70; none beat the base | The selection bias is really ~0.78pt (only 2 arms were evaluated externally, not 8); **objective mismatch** |
| obs erratum | The env never writes discards/meld_tiles (dead arrays) | The half-blind obs once capped strength at -10.2 |
| obs v2 enrichment (temporal order / hand-discard flags / riichi tile position / genbutsu) | Peak **-4.86** (12k), but it only showed after refinement | The observation lever ≈ 4 years of data, and it does not stack with data |
| Oracle critic (Suphx-style asymmetric AC) | 800M steps **-8.38**, 3.2pt below the base | **This conclusion is void**: it ran on the wrong objective; it is not a failure of the method itself |
| **100k milestone** (v2 refined g186) | **-4.66 ± 0.535**, the whole CI < 0 | Still 4.66pt short of beating v4; this is as far as BC alone goes |
| **Four RL failures in a row** (self-play / narrow league / 8-arm league / oracle) | Internal metrics look great, external strength drops | Root cause = objective mismatch; all four lines **must be redone after the fix** |
| **Rerun after the objective fix** (1B steps, placement reward) | **-4.88 ± 0.81**, level with the base | Degradation stopped; mag_kl 0.011 (read at the time as "the policy barely moved" — **later refuted by translating KL into behavior**; see below) |
| GRP potential shaping | Signal density 0.1%→**1.10%**, telescoping exact; at 1.07B steps mag_kl **0.022** (0.011 for the unshaped version at the same point) | Fixes reward sparsity without changing the optimal policy, and doubles how far the policy moves |
| External evals of the shaped run (first segment, stopped at 1.48B steps) | Two 12k adjudications **-3.79** / **-4.04**; whole run pooled **-3.78 ± 0.85** | Relative to the base **+0.88 ± 1.00**, z=1.73; **neither adjudication is significant on its own** (0.87/1.05σ, 0.62/0.74σ) |
| Does the anchor constrain "the distribution being scored"? | KL_human/KL_self = **0.89** (not ≫1); human top-1 agreement drops only 0.26pp | The anchor works; the concern **does not hold** at the current magnitude of drift |
| Single-hand scale ρ (the report claimed < 0.15) | Measured **0.235** (708k hanchan / 27.24M "hand × player" samples), R²=0.055 | The report's **number does not hold** (the true value is about 57% higher); but a single hand explains only 5.5% of placement variance, so group-relative routes remain inefficient |
| Direction of the entropy coefficient (the report admitted it might be backwards) | Evaluation already uses argmax; under the policy's own Q, τ∈[0.01,2] changes per-decision value by \|Δ\|≤0.0004pt (every CI contains 0), and entropy held at 0.50±0.01 for 1.3B steps | **No value to recover in either direction**; ent_coef is not a current lever |
| sp-solver features worth +1.0~1.5pt (the report's claim) | Discard efficiency measured: RL at 1.34B steps and the BC base are **almost identical** (shanten-optimal 96.42% vs 96.36%, ukeire given up 3.85% vs 3.72%) | The deviations are **trade-offs, not errors** (the human-imitating base deviates just as much); the cheapest source of that gain is ruled out, so the claim is doubtful |
| 8-arm selection bias ~1.9pt (the report's claim) | The arithmetic is right (E[max₈]=1.4236σ, σ at 4k = 1.38pt → 1.96pt); but back then **only 2 arms were evaluated externally** — the other 6 were screened out beforehand by the internal metric lr_r → the applicable value is E[max₂]=**0.78pt** | The formula holds, **but does not apply to this sweep**; -9.70 debiases to ≈-10.5 (worst case -11.7), conclusion unchanged |
| 4k highlights always regress (an iron rule of this project) | Confirmed for the 5th time: b1408's 4k -3.57 → 12k **-4.04**; b512's 4k -1.29/-3.50 → 12k -3.79 | A single 4k segment is only good for screening; **every record and conclusion is based on the 12k double segment** |
| Our own CI convention (audit) | `run_eval` computes the CI per **game**, but the four rotations of one duplicate deal are not independent; measured ICC = **−0.079**, so the CI computed per **deal group** is only **0.873×** the per-game one | The current CI is **13% too conservative**; true resolution 4k ±2.36 / 12k ±1.34 / 100k ±0.467; every past call underestimated significance, and none changes direction |
| **Paired head-to-head** (b1408 vs base g186, **same 2000 deals**) | **+0.636 ± 1.90**, z=0.66; same-deal correlation r=+0.307, pairing cuts variance by **30.7%** | The cleanest comparison so far: the effect really is on the positive side, but **8000 games cannot resolve it**; the ICC replicates on both models (−0.079 / −0.093) |
| Measurement budget (inverted from the above) | Taking +0.64pt to 2σ needs **71.5k games × 2 ≈ 86 hours of CPU**; +2pt needs only 7k games × 2 ≈ 9 hours | **Making a big effect is an order of magnitude cheaper than measuring a small one** — the next step should be loosening the trust region, not adding evaluation games |
| **KL → behavior translation** (self-correction) | b1408 and the base **disagree on the top-1 action 3.10%** of the time (≈30 decisions per hanchan), not "barely moved"; for comparison, the wrong-objective oracle arm disagrees **5.30%** and lost 3.3pt | **The premise "the anchor is too tight" does not stand**; distance itself does not decide strength, direction does. `policy_shift.py` is now a free **leading indicator** (results in minutes, replacing a 9-hour external eval) |

## Infrastructure

| Machine | Hardware | Role | Status |
|---|---|---|---|
| Local (Win11 + WSL2) | RTX 5060 Ti 8GB / 20 threads | Training · evaluation · development (currently the only one on duty) | Running long jobs |
| Training server | RTX 6000 Ada 49GB / 48 cores | Large BC training (shared; yields to other users) | Unavailable for long stretches |
| Cloud 8×4090 (compshare) | 8×RTX 4090 / 112 cores | League sweeps · dataset building | Released |

Trade-offs of long runs on a single machine: with 8GB of VRAM, league PPO (learner + forward passes for 3 opponents)
runs at about 3.9k steps/s, so 100M steps ≈ 7 hours; evaluation puts the champion on the CPU and gives training the GPU
to itself, so both run at full load at the same time.
