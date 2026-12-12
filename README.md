# TanyaoDojo

TanyaoDojo is a research project for training four-player Japanese riichi mahjong agents. Its goal is to beat
unmodified **Mortal v4** with a policy initialized and trained in this project. The main training pipeline learns an
offline Q network from human games, then improves it through anchored online reinforcement learning. A separate,
GPU-vectorized JAX pipeline explores behavior cloning and self-play.

- **Try a position.** Use the [decision explorer](https://huggingface.co/spaces/Twu31/TanyaoDojo-decisions) or the
  [mjai decision API](jax_rl/mjai_bot/decision_api.py) to inspect candidate discards from a position.
- **Run a match.** Follow the [evaluation quick start](#evaluation-quick-start) and [setup guide](SETUP.md).
- **Explore the research.** See the [results log](RESULTS.md), [experiment patches](patches/), and
  [riichi-eval](https://github.com/twu3202/riichi-eval) for counterfactual rollouts, decision-level EV maps, and
  variance reduction.

## Benchmark snapshot

Scores are mean placement points per hanchan against Mortal v4. Uncertainty is the half-width of the group-level
95% confidence interval. The independently trained line has yet to reach the target.

| Model | Games | Score vs. Mortal v4 |
| --- | ---: | ---: |
| Best independently trained model, tpt 408k (v11 + online RL) | 100,000 | **−0.637 ± 0.458** |
| Best offline base, q25 (top quarter of games by player quality) | 100,000 | −1.947 ± 0.451 |
| A², fine-tuned from Mortal v4 weights (reference only) | 1,100,000 | +0.123 ± 0.101 |
| Mahjax line, behavior-cloning base | 100,000 | −4.66 ± 0.54 |

A benchmark claim that the independently trained model beats v4 requires the lower bound of the 95% interval to
exceed zero. A² measures the effect of the online recipe on an already strong model and is excluded from that goal.
See the [matched 100k scoreboard](RESULTS.md#october-2026-every-100k-on-the-same-25000-seed-groups).

## Evaluation quick start

Build the upstream Mortal engine and set up the Python environment using [SETUP.md](SETUP.md). From this checkout, run an
eight-game CPU smoke test with a Mortal-format candidate and a separately obtained Mortal v4 checkpoint.

```bash
export MORTAL_DIR="/path/to/Mortal/mortal"
export PYTHONPATH="$MORTAL_DIR"
export MORTAL_V4="/path/to/mortal_v4.pth"
candidate="/path/to/candidate.pth"
logs="$(mktemp -d)/games"

python jax_rl/mjai_bot/run_eval.py "$candidate" --record-provenance --challenger-type mortal \
  --device cpu --amp off --games 8 --seed-start 10000 --seed-key 20260711 --log-dir "$logs"

python jax_rl/mjai_bot/group_ci.py --strict --require-provenance --seed-key 20260711 \
  --log-dir "$logs" --seed-lo 10000 --seed-hi 10001
```

The smoke test checks that both seeds have four finished rotations. For a benchmark, use the fixed seed ranges
below with a fresh output directory per model and segment. Compare the candidate and control on the same seed groups.

## Research lines

| Line | Approach | Status |
| --- | --- | --- |
| **Value line** (main) | Mortal-architecture Q network, 192 × 40. Offline Monte-Carlo targets + CQL on 2.51M Tenhou Phoenix games (16 years), then online self-play value regression anchored to a frozen model | Active. Own best −0.64. A better offline base (+0.55) did not survive the first online stage; the online plateau at 408k is the open problem |
| **Mahjax line** | Everything rebuilt in JAX from scratch: environment, observations, BC, PPO / league RL | Stopped 2026-09-11 at −4.66. Most valuable output: the objective-mismatch finding (below) |

## Evaluation protocol

Strength benchmarks use the following fixed settings. Diagnostic studies specify their own samples and units.

- **Format.** In duplicate 1v3, the challenger plays all four seats on the same seeded wall. The other three seats
  use the frozen Mortal v4 baseline in each rotation.
- **Fixed settings.** Use seed key `20260711` and placement points `[90, 45, 0, -135]`.
- **Unit.** A seed group contains four finished games. Compute confidence intervals over group means, or over
  within-group differences for a paired model comparison. Record the code revision, checkpoint hashes, and inference
  precision alongside the result.
- **Acceptance.** `group_ci.py --strict --seed-key 20260711` checks internal seed and player identities and rejects incomplete or duplicate rotations.
  Verify the runner receipt with `--require-provenance` before accepting a new fixed benchmark.
- **Diagnostics.** Phase splits, placement, bust, deal-in, riichi, and call rates help explain changes in score.
  Counterfactual diagnostics use [riichi-eval](https://github.com/twu3202/riichi-eval).

| Purpose | Inclusive seed ranges | Groups | Games |
| --- | --- | ---: | ---: |
| Initial screen | `10000–10999` | 1,000 | 4,000 |
| Fixed two-segment comparison | `10000–10999` and `14000–15999` | 3,000 | 12,000 |
| Milestone | `10000–34999` | 25,000 | 100,000 |

The 4,000-game segment and [sequential test](patches/sequential_eval/README.md) are screening tools. A finalized
comparison needs at least the two fixed segments. Milestones use the fixed 100,000-game panel.

## Matched rotation experiment

A duplicate wall supplies four trajectories, one for each seat occupied by the challenger. How much
does a policy head learn from visiting those other seats? The [rotation trainer](jax_rl/mjai_bot/rotation_train.py)
compares two ways of spending the same update budget. Both heads start from zero on frozen features.
One repeats the same seat four times. The other sees that seat once, then visits each remaining seat.
A third, unchanged policy provides a reference in the arena.

For each block of 100 walls, the trainer matches the row counts across relative seats by hashing
wall, seat and decision index. Both arms share the first epoch and the same five-fold, wall-held-out
baseline. The trainer checks that the first epoch produced identical parameters before continuing.
Use the [feature contract and commands](SETUP.md#7-compare-rotation-coverage) to run the experiment
with locally generated games. The heads are evaluated in full games against three fixed opponents.
The benchmark table above only tracks completed strength evaluations.

For a one-discard diagnostic, specify the trigger before play. Take the first eligible decision in
each rotation and include zero for a rotation with no trigger. Choosing uniformly from all opportunities
in a finished game instead measures a conditional effect that depends on the length of that game.
[Replay checks](jax_rl/mjai_bot/replay_checks.py) select entire walls for singleton checks across
all alternatives and future draws. A failed replay invalidates the observation.

## Figures

**Every riichi model with a full 100k on the same walls.**
Online RL took the v11 base from −2.50 to −0.64. Every later online variant landed within noise of that. Among offline
bases, only selecting games by player quality moved the needle; capacity, augmentation and longer training did not.
One online stage of 80k batches brings v11 and the selected base q25 to the same −1.82.

![riichi scoreboard](figures/riichi_scoreboard.png)

**Milestones of the two riichi lines.**

![milestones](figures/milestones.png)

**Where Phoenix-room humans lose to the AI, priced on the true walls.**
Each human decision that mortal_v4 disagrees with is replayed from the real wall: the human's choice in one branch, the
AI's in the other, with v4 playing all four seats afterwards. Reshuffling the unseen tiles 8 times gives the variance.
The AI's choice is worth more in every decision type with a real effect. The largest gap is declaring riichi where a
human stays silent (dama).

![rollout disagreements](figures/rollout_disagreements.png)

**Evaluation economics.** A sequential test on seed groups makes the same promote / drop decisions as the current
"12k gate, then 100k" rule for about half the games. Replaying 11 real comparisons, it played 436k games instead of
924k.

![sequential evaluation](figures/sequential_eval.png)

## Selected findings

- **The training objective must be the evaluation objective.** Four Mahjax RL runs failed because the reward was
  single-hand raw points, while the score is hanchan placement. A single-hand maximizer has no concept of fourth place.
  ([HISTORY.md](HISTORY.md))
- **Online gain came in stages, then stopped at 408k.** At 100k, the first online stage is worth about +0.6 over v11:
  rl1_best in July, and +0.68 ± 0.45 when replayed in the transfer test. The anchored stages after it added about
  +1.2 more, up to tpt 408k. Paired against 408k, every later variant was ≤ 0:
  - targeted exploration −0.13 ± 0.47;
  - calibrated anchors −0.36 and −0.40;
  - a v4-heavy opponent pool −0.23;
  - 40k more steps −0.30.

  ([RESULTS.md](RESULTS.md), [stage1_explore](patches/stage1_explore/README.md), [calibrated_anchor](patches/calibrated_anchor/README.md))
- **The offline base improves through data quality, not size.**

  | Change to the v11 base | Effect at 100k |
  | --- | --- |
  | v4-sized network (B1) | −0.18 ± 0.62 |
  | symmetry augmentation | +0.00 ± 0.60 |
  | 1.8× longer training | −1.26 ± 0.62 |
  | adding 1.34M Mahjong Soul games | −1.38 ± 1.77 at 12k |
  | training only on the 25% of games whose players score best (regret against v4) | +0.55 ± 0.60 |
  | the same at 12.5% of games | −0.15 ± 0.60 (data quantity binds) |

  ([data_quality](patches/data_quality/README.md), [majsoul_data](patches/majsoul_data/README.md),
  [symmetry_augmentation](patches/symmetry_augmentation/README.md))
- **That offline gain does not survive the first online stage.** v11 and q25 each trained 80k online batches with
  the same recipe and ended level: q25 online − v11 online = −0.00 ± 0.60. Online RL moved v11 by +0.68 and q25 by
  +0.13 (interaction −0.55, z −1.74). Both still trail 408k by 1.2, all of it in defence and in position before South
  4 ([online_transfer](patches/online_transfer/README.md)).
- **The remaining gap is in a few decision types.** Counterfactual EV maps against v4 put most of our lineage's
  deficit in push/fold (−0.15) and riichi judgement (−0.18). Ordinary tile choice costs about zero.
- **Measurement is the bottleneck.**
  - The paired per-group SD is 45 pt, so a 0.5-pt effect needs about 200–250k games to resolve. A 2-pt effect needs
    under 10k.
  - Making a large effect is cheaper than measuring a small one.
  - A sequential test halves the cost of the decisions we already make. It is the screening rule from 2026-10-21
    ([sequential_eval](patches/sequential_eval/README.md)).

## Recent experiments (newest first)

- **Immediate deal-in risk** (2026-11-28). Adding public tile features to a two-action risk model increased held-out
  log loss by 7.9% and 11.8% on two synthetic panels. This measured predictive calibration.
  [Method, sample sizes, and intervals](RESULTS.md#late-november-2026-targets-and-deal-in-risk).
- **Temporal-difference targets under riichi pressure** (2026-11-26). Substituting SARSA(λ) for Monte Carlo targets on
  exposed discards changed only 3 and 4 choices across the two fitted policies on 2,999 eligible diagnostic groups.
  The paired score interval included zero in each 4k strength screen, and the candidate did not advance.
  [Paired screens and terminal-return diagnostic](RESULTS.md#late-november-2026-targets-and-deal-in-risk).

The earlier screening runs below ended without a promotion. Their verdicts apply to the tested settings and budgets.

- **Pessimism dose** (closed, 11-11: dropped by SPRT at 5,000 groups). v11 was fine-tuned offline with a smaller
  conservative weight, plain CQL. A base went online only if its large Q gaps shrank (p90 ≤ 0.7×) without lifting
  the greedy action. It then ran the first online stage as A80k did, screened by SPRT against A80k
  ([pessimism_dose](patches/pessimism_dose/README.md)).
  - Offline: weight 1 missed the gate (p90 0.88×). Weight 0.2 passed by a hair (p90 0.695×, median 0.29×).
  - Weight 0 lost the action order offline: median gap 0.03, agreement with the human 66% (v11 81%), test games
    −16.8. This is the Cal-QL collapse mechanism without any online stage.
  - Online, weight 0.2: A2_80k − A80k −0.58 ± 1.21 on 6,000 groups (LLR −1.88 at 5,000); vs v4 −2.42; − 408k −1.54.
  - Exploratory 12k: the base was no weaker than v11 (+0.73 ± 1.75). The first stage gained less from it than from
    v11, by 1.75 ± 1.99 (z −1.7).
  - Mechanism (suggestive): the lower pessimism survived the stage, but the fine-tune made riichi passive (−0.77 pp
    against v4, v11 +0.65). Both stages taught defence; only the control's also taught attack.
  - With Cal-QL, the offline conservative weight is set aside as a lever in both directions.
- **Calibrated offline base, Cal-QL** (closed, 11-10: the online arm collapsed within 8,000 batches)
  ([calibrated_base](patches/calibrated_base/README.md)).
  - Offline, Cal-QL halved the large Q gaps (p90 0.45×, call-available 0.43×). Online, the collapse guard stopped the
    arm at −12.9 and −17.7 against v4 (A80k's run: +0.5, −0.6).
  - On 1,000 groups: CQ8k vs v4 −13.05 ± 2.56, A80k's own run at 8k −3.43. Q gaps fell to 0.14, and 44% of the
    greedy choices differed from v11's.
  - Why: Cal-QL lifted the data action 1.8 above the level its returns support. Online Monte Carlo training removed
    the lift, and the greedy action landed on the second-best. The order of actions in our offline Q is held by the
    conservative term; plain CQL's pessimism is what lets the first online stage keep the policy.
- **Model soups** (closed, 11-10: neither soup beats the recipe). Uniform weight averages of training draws that
  share a start ([model_soup](patches/model_soup/README.md)).
  - SV, the five 160k arms from A80k: − pooled control −0.21 ± 0.40 (16,000 groups), − A80k +0.11; vs v4 −1.94.
  - ST, the four 448k continuations of tpt 408k: − 408k −0.04 ± 0.45 (100k), − mean of its ingredients +0.26 ± 0.34;
    vs v4 −0.68.
  - Averaging cancels the continuations' drift on the 408k line and lands back on 408k, but finds nothing above it. On
    the v11 line it keeps only a third of the stage's gain.
- **Four-seat self-play, S2** (closed, 11-10: dropped by SPRT at 3,000 groups). The control's stage from A80k with
  three workers in four-seat self-play (all seats trained, one rotation per seed) and one 1v3 against v4
  ([four_seat](patches/four_seat/README.md)).
  - FS160k − pooled control −0.47 ± 0.88 on 5,000 groups (SPRT segments −0.05 ± 1.13); − A80k −0.21; vs v4 −1.93.
  - It plays like the control: deal-in +0.14 pp, riichi −0.18 pp, attack −16 / defence −10 per kyoku. Training on
    every seat of one deal, and the current policy as opponent, changed neither strength nor profile.
- **Critic upper-bound diagnostic** (closed, 11-09: no critic reaches 0.20, the PG direction closes). Critics were
  fitted offline to the PG probe's own games and scored on 2,236 held-out games: the probe's head, a separate public
  critic, and privileged critics that also see the opponents' hands, or the wall too
  ([critic_diag](patches/critic_diag/README.md)).
  - The best critic explains 0.114 of the return's variance [0.105, 0.123], against 0.098 for the probe's own head
    (+0.016 [+0.012, +0.019]). It would cut the policy gradient's noise variance by 2%.
  - Seeing the wall adds nothing beyond seeing the hands (+0.000). Full-trunk critics overfit the 55,000 training games
    and never beat their start.
  - The first run gave no verdict: my trunk LR was about 80 times the probe's per sample. The second run fixed it and
    added two side critics that cannot damage the public features.
- **C′ step replay** (closed, 11-09: three replays, none reproduced). The step that made C′ final was retrained from
  C392k's July state with July's recipe: λ 0.5 to 240,000, then λ 0.2 to 278,600, anchored to rl1_best.
  - Against C392k, on 16,000 groups each, July's step read +1.08 ± 0.56. The three replays read:
    - +0.07 ± 0.54 on the 5060 Ti;
    - −0.12 ± 0.55 in a second draw there;
    - −0.15 ± 0.53 on a separate workstation with July's topology and accelerator.
  - The topology contrast is −0.12 ± 0.48, so July's workers, freshness, pool and card add nothing measurable.
  - No replay's policy moved: riichi stayed at +2.07 to +2.95 pp, where July's fell to +0.58.
  - Reading set in advance: the July step was most likely a draw, and the C′ line closes
    ([cprime_replay](patches/cprime_replay/README.md)).
- **Unanchored first stage, P2** (phase 1 closed, 11-07). From v11 with July's recipe (no anchor, LR 5e-6), the fixed
  64k snapshot missed the pre-set gate: attack +0 per kyoku, riichi +0.88 pp. An evaluation-only trajectory then
  found the aggressive profile does grow:
  - it forms by 32k, peaks near 48k (attack +41, riichi +1.79 on 12k) and fades by 64k, at flat strength;
  - U40k, the snapshot July's best.pth rule picks, meets both thresholds on 16,000 groups (+20, +1.40)
  ([unanchored_first_stage](patches/unanchored_first_stage/README.md)).
- **C′ re-check** (closed, 11-06). The historical C′ jump, until now a 12k reading, holds on 13,000 new groups:
  C′ final − C392k = +0.98 ± 0.63 (z 3.1). C′ final is level with 408k. Its start rl1_best is as strong as the
  replay line's start but far more aggressive, and the relaxation repaired that. The replay line, anchored from its
  first batch, never had the aggression to repair ([cprime_recheck](patches/cprime_recheck/README.md)).
- **Control rerun** (closed, 11-06). Stage 2's control was trained a second time: +0.38 ± 0.53 over its start
  against the first run's +0.28, and the two runs differ by +0.10 ± 0.55 on 16,000 groups. The control's gain is
  the recipe, not its draw. Its "learned defence" was a 12k reading and is withdrawn
  ([online_control_rerun](patches/online_control_rerun/README.md)).
- **Separate policy and critic** (closed, 11-04). Stage 2 of the v11 line trained by PPO instead of Q regression
  was dropped at 2,000 groups: −1.61 ± 1.25 against the Q control on 4,000 groups, and −1.08 ± 1.24 against its own
  start. The policy moved as intended (2.4% of greedy decisions); it lost on both attack and defence. The critic
  explained under 10% of the return variance ([policy_critic](patches/policy_critic/README.md)).
- **Anchor schedule** (closed, 11-04). The historical C' schedule, 80k batches at λ 0.5 then 40k at λ 0.2, was
  dropped at 3,000 groups: −0.46 ± 0.99 against the control. The relaxation gave +0.20, against +1.56 in history.
  This was the last single recipe difference to the historical line
  ([online_anchor_schedule](patches/online_anchor_schedule/README.md)).
- **Reward schedule** (closed, 11-03). Stage 2 with the old training reward [6, 4, 2, 0] was dropped: −0.40 ± 0.91
  against the control. It gained attack and lost defence, where the control learned defence
  ([online_reward_schedule](patches/online_reward_schedule/README.md)). Before it, ten more re-anchored stages of
  the replay (240k → 1,040k) showed no trend, at about −1.91 against v4.
- **Snapshot ensemble** (closed, 10-29). The mean-Q ensemble of the four best own models at 100k was dropped at the
  first look: −1.67 ± 1.96 against 408k. It changed only 1.4% of decisions
  ([snapshot_ensemble](patches/snapshot_ensemble/README.md)).
- **Sample freshness** (closed, 10-29). The v11 line's stage 2 was repeated with each fresh sample trained on once
  instead of 1.8 times. It was dropped: −0.56 ± 0.89 against the reused control. The control learned defence in that
  stage and the fresh arm did not ([online_freshness](patches/online_freshness/README.md)).
- **Online capacity test** (closed, 10-27). With the same recipe, B1, the v4-sized base (256 × 54), is 2.3 behind v11
  at equal steps. The v11 line replayed on the 5060 Ti levels off about 1.1 below 408k
  ([online_capacity](patches/online_capacity/README.md)).
- **Early-end gap** (closed, 10-25). tpt 408k's last 0.64 points sit in games that end before South 4. No situation
  slice of the game-horizon EV map replicated on fresh walls. The one recurring family is pushing against riichi in
  the East, the known push defect ([early_end_gap](patches/early_end_gap/README.md)).
- **Evaluation throughput** (done, 10-21). Four processes with per-process thread caps play 1.55× the games per hour
  of the old layout, with every game byte-identical ([eval_throughput](patches/eval_throughput/README.md)).

## Repository layout

| Path | Contents |
| --- | --- |
| `jax_rl/` | Mahjax line: environment adaptation, observations, networks, BC / PPO / league trainers, `data_bridge/` (mjai parsing and replay) |
| `jax_rl/mjai_bot/` | Evaluation bridge and analysis tools, used by every line: `run_eval.py`, `group_ci.py`, `diag_*.py`, `seqtest.py`, data-quality and rollout tools (AGPL-3.0) |
| `patches/` | One directory per value-line experiment: the patch to upstream Mortal, run and evaluation scripts, and a README with the pre-registration and the result |
| `configs/`, `scripts/` | Value-line training configs and operation scripts |
| `deploy/` | A Mortal-format bot shell for riichi.dev |
| `artifacts/` | Small derived tables used by features |
| `figures/` | The figures above and the script that draws them |

**Documents.**

| Document | Contents |
| --- | --- |
| [HISTORY.md](HISTORY.md) | The chronological project log, July to September 2026 |
| [RESULTS.md](RESULTS.md) | Value-line results in detail, including the 100k tables |
| [SETUP.md](SETUP.md) | Environment, upstream clones, data rebuilding, smoke checks |
| [LICENSING.md](LICENSING.md) | Per-directory licensing |

## Data, checkpoints, and licensing

Tenhou game logs and derived datasets are excluded from this repository. Use [SETUP.md](SETUP.md#4-training-data)
to rebuild datasets from logs you are authorized to use. The [public model card](https://huggingface.co/Twu31/TanyaoDojo)
lists the released checkpoints and their formats. The benchmark table also covers research checkpoints.

The original code is under MIT. The Mortal-linked evaluation bridge, upstream patches, and other AGPL-covered
paths are listed in [LICENSING.md](LICENSING.md).
