# Environment setup

This repository contains **only this project's own code**. The evaluation bridge depends on `libriichi` from upstream
[Mortal](https://github.com/Equim-chan/Mortal) (AGPL-3.0); clone and build it yourself under its license terms. It is
not distributed with this repository.

## 1. Dependency versions (pinned; do not upgrade)

```
python 3.10 · jax[cuda12]==0.6.2 · flax==0.10.7 · optax==0.2.8
distrax==0.1.5 · chex==0.1.90 · numpy==2.2.6 · pydantic==2.13.4 · omegaconf==2.3.1
```

The environment install script is [`jax_rl/cloud_setup.sh`](jax_rl/cloud_setup.sh) (brings up the whole stack in one go on a cloud or fresh machine).

## 2. Mahjong environment (Mahjax)

```bash
git clone https://github.com/nissymori/mahjax ~/mahjax
export PYTHONPATH=~/mahjax
```

### 2.1 Mandatory wall-RNG patch (versions before v0.1.3)

**Before training, confirm that this patch is in place; otherwise the training data will be silently corrupted.**
In mahjax before `v0.1.3` (2026-09-04, upstream commit `fade6de` / #73), `red_mahjong/env.py::_init` calls
`_make_state` without passing `rng_key`, so that field keeps the dataclass default `PRNGKey(0)`; yet the walls from the
2nd hand onward are drawn from `split(round_state.rng_key)`, and `Env.step` does `del key` on its very first line after
receiving the key. The result is that **hands 2..9 of every hanchan use the same fixed set of 8 decks**, identical across
seeds, parallel environments, episodes and runs. `round_mode="single"` is unaffected;
**under `round_mode="half"`, 88.9% of training steps land on constant walls** (measured).

It does not crash and raises no error; tile conservation, zero-sum scoring, mask legality and end-of-game settlement all
pass as usual. It just quietly turns the training data into repeats of 8 decks. And because evaluation runs through
`libriichi.arena` and never touches mahjax, the symptom is "internal metrics look good, external strength does not
move". About 2.98B steps of RL in this project, from 2026-08-23 to 09-07 (≈131 GPU-h), fell into this trap.

If you are on an unpatched version, two changes to `_init` are enough (you do **not** need to upgrade to v0.1.3 — it
brings API breakage such as `step` requiring a key and a rewritten observation schema, with no benefit for this project):

```python
def _init(rng: PRNGKey, game_config=None) -> State:
    dealer_key, wall_key, round_key = jax.random.split(rng, 3)      # was: rng, subkey = split(rng)
    current_player = jnp.int8(jax.random.randint(dealer_key, (), 0, 4))   # was: rng
    ...
    deck = Tile.from_tile_id_to_tile(
        jax.random.permutation(wall_key, jnp.arange(136))).astype(jnp.int8)   # was: rng
    ...
    state = _make_state(..., rng_key=round_key)                     # this argument was missing
```

(The second change also fixes "the dealer and the wall share the same `rng`", which made the dealer a deterministic
function of the wall.)

**Verify after patching** — don't just look at the diff:

```bash
python - <<'EOF'
import jax, numpy as np, mahjax
env = mahjax.make("red_mahjong", round_mode="half", observe_type="dict")
a = np.asarray(jax.jit(env.init)(jax.random.PRNGKey(1)).round_state.rng_key)
b = np.asarray(jax.jit(env.init)(jax.random.PRNGKey(999)).round_state.rng_key)
assert not np.array_equal(a, b), "rng_key is still unseeded; the patch did not take effect"
print("OK", a, b)
EOF
```

## 3. Evaluation bridge dependency (libriichi, AGPL-3.0)

```bash
git clone https://github.com/Equim-chan/Mortal "$HOME/Mortal"
cd "$HOME/Mortal"
cargo build -p libriichi --lib --release
cp target/release/libriichi.so mortal/libriichi.so
```

These commands target Linux and WSL. For dependencies and other platforms, see the
[Mortal build guide](https://github.com/Equim-chan/Mortal/blob/main/docs/src/user/build.md). Set `MORTAL_DIR` and `PYTHONPATH`
to the `mortal/` directory of that checkout, as shown in the [quick start](README.md#evaluation-quick-start).
Provide your own Mortal v4 checkpoint through `MORTAL_V4`.

### 3.1 Anchored value fine-tuning patch (value line C', optional)

Every online-RL model of the value line, including the current best own model (tpt 408k, `−0.64 ± 0.46` vs
mortal_v4 at 100k), relies on an **anchor loss** added to the upstream trainer: during online training, the squared error between the Q-values of **all legal actions** and
those of a frozen base is penalized, suppressing the slow failure mode "the Q-values of untaken actions drift without
supervision → the action ranking erodes". The patch is inert for upstream — with no `[anchor]` section in the config, or
with `weight = 0`, behavior is identical to upstream.

```bash
cd ~/Mortal && patch -p1 < /path/to/TanyaoDojo/patches/anchor_train.patch
```

λ (i.e. `[anchor] weight`) is the main knob of this scheme, not an incidental decimal: at λ=0.5 the anchor pins the
policy in place, and about 40 hours of training give a 12k pairing of only `+0.19` (z=0.33); relaxed to 0.2, it reaches
`+1.56` (z=2.37) in 9 hours. Config: [`configs/online_selfplay.toml`](configs/online_selfplay.toml);
interpretation: [RESULTS.md](RESULTS.md).

### 3.2 Experiment patches

Each later experiment keeps its patch to the upstream trainer or dataloader, its run scripts and its pre-registered
README under [`patches/`](patches) (for example `patches/data_quality/dataloader_skip_illegal.patch`, which skips a
seat's game when a logged action is illegal under libriichi's masks). Each README says what its patch changes and how
the run used it; check a patch's paths before applying it, since some are single-file diffs taken inside `mortal/`.

## 4. Training data

**Not distributed**: the BC datasets are built from Tenhou Phoenix-room game logs, which are bound by Tenhou's terms;
this project does not redistribute the raw logs or any datasets derived from them. Bring your own logs and build the
datasets yourself with [`jax_rl/data_bridge/make_bc_dataset.py`](jax_rl/data_bridge/make_bc_dataset.py):

```bash
PYTHONPATH="$HOME/mahjax" python jax_rl/data_bridge/make_bc_dataset.py \
  "/path/to/authorized-logs/*.mjson.gz" 100 ./data/bc v2
```

## 5. Smoke self-check

```bash
python jax_rl/mjai_bot/test_tracker_diff.py "<log glob>" 100 v2   # the observation diff should match exactly
```

## 6. Validate duplicate evaluation logs

Run the [evaluation smoke test](README.md#evaluation-quick-start) first. For a fixed 12,000-game comparison,
play two segments per candidate and control. Use 4,000 games starting at seed 10000 and 8,000 games starting
at seed 14000, both with seed key 20260711. Give each model and segment its own log directory.

Pass `--record-provenance` to `run_eval.py` with a fresh `--log-dir` for each model and segment.
The runner writes `run.json` after all rotations finish. It records checkpoint and source hashes, the
effective inference settings, the arena placement histogram, and a digest of the finished log inventory.
Check the champion digest against your independently verified, unmodified Mortal v4 checkpoint.
Using the same digest across runs establishes consistency, but cannot establish the origin of that file.

After each segment, verify the receipt and export the group scores. Strict validation checks each
log's internal seed, player identities, and hand and game boundaries. It rejects duplicate or missing
rotations, then verifies the log digest and compares the reconstructed placements with the arena histogram.

```bash
python jax_rl/mjai_bot/group_ci.py --strict --require-provenance --seed-key 20260711 \
  --log-dir "$candidate_4k_logs" --seed-lo 10000 --seed-hi 10999 --dump candidate-4k.npz
```

Use the same command for the other three log directories. For the 8,000-game segment, set
`--seed-lo 14000 --seed-hi 15999`. Then calculate the paired difference on the matching groups.

```bash
python jax_rl/mjai_bot/merge12k.py --require-provenance control-4k.npz candidate-4k.npz control-8k.npz candidate-8k.npz
```

Check that the merged output reports 3,000 groups. Keep game logs and score dumps local.

For the milestone, name each dump `<prefix>_s<first>_gpufp32.npz` and pass the two prefixes.

```bash
python jax_rl/mjai_bot/pair100k.py control candidate --directory "$dumps" --require-provenance
```

Both sides must contain every seed from 10000 through 34999 exactly once. Fixed comparisons verify
the execution settings, weight identities, raw placements and four-seat means. Use `--amp off`
to disable PyTorch AMP and TF32. The online ranking histogram provides the point estimate.
Use the reconstructed group means for confidence intervals.

## 7. Compare rotation coverage

The matched trainer accepts feature blocks extracted locally from four-seat, self-generated 1v3 play.
Use a training seed key disjoint from the fixed benchmark. Keep the frozen encoder, opponent, precision
and action convention identical across all rotations. On ordinary discards with at least two legal
tiles and no other legal action, play the native runner-up with probability 0.05 and the top tile
otherwise. Exclude the second kan-selection pass. For training, keep only decisions where the two
highest legal Q values differ by at most 0.05.
Verify the chosen action, mask, terminal score and complete game boundaries before extraction.

Each file `b000.npz`, `b001.npz`, … covers the next 100 wall seeds. Store numeric NumPy arrays
without pickled objects. The input has two scalars, `first` (the first wall in that block) and
`key` (the training seed key), and the following aligned rows.

| Field | Shape | Meaning |
| --- | --- | --- |
| `wall`, `seat`, `index` | each [N] | Wall seed, absolute seat 0–3, zero-based eligible near-tie index within that game |
| `x` | [N, 1024] | FP32 frozen, non-oracle encoder output before the action |
| `choices` | [N, 3] | Top and second legal discard IDs (0–36), then 1 if the second was played or 0 otherwise |
| `bucket` | [N] | Four times the zero-based hand index capped at 8, plus the seat's zero-based rank at hand start |
| `reward` | [N] | Final placement points divided by 45, one of 2, 1, 0, −3 |

```bash
python jax_rl/mjai_bot/rotation_train.py "$features" "$output" \
  --first "$first" --groups "$groups" --key "$training_key" --device cuda:0
```

Use a dedicated output directory. Retrying the same command resumes at a block boundary.
The trainer saves `repeat.pth`, `rotate.pth` and a local `fit.json` receipt. The two heads have
the same number of optimizer updates including partial batches. A wall's four rotations stay
in the same fold. The shared baseline uses only the initial seat of other folds.

For an arena run, add `--rotation-head "$output/rotate.pth"` or `--rotation-head "$output/repeat.pth"`
to the Mortal challenger command with `--amp off`. Use the same base checkpoint for all three arms.
Omit the head to run the frozen reference. The switch uses a log-odds increment of at least
`log(1.1)` on the near-tie subset. This is a deterministic action rule. A small change to the
training probability can trigger a full switch, so measure switching frequency and compare both
heads to the base on fresh walls before considering a benchmark.
