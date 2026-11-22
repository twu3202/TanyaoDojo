# scripts

Operation scripts of the value line (Mortal stack) and a few Sichuan runs. Most are tied to the machines they ran on
(paths, proxies); they are kept as the record of how each run was driven. Later experiments keep their scripts next to
their patch under [`patches/`](../patches).

| Group | Scripts |
| --- | --- |
| Data download and repair | `download_all_data.sh`, `download_data_remote.sh`, `dl_server_data.sh`, `dl_all_parallel.sh`, `dl_one_year.sh`, `gzip_2025_2026.sh`, `gzip_fix_local_2025_2026.sh` |
| Offline training pipeline | `queue_train.sh`, `run_track.sh`, `restart_pipeline.sh`, `v18_autostart.sh`, `v18_plateau_watch.sh`, `run_phase1.sh`, `run_phase1b.sh` |
| Online self-play RL | `run_selfplay.sh`, `stop_selfplay.sh`, `switch_v4pool.sh`, `online_dryrun.sh`, `selfplay_smoke.py` |
| Guards and snapshots | `trainer_guard.sh` (restart a vanished trainer), `collapse_guard.py` (stop on two test_play readings below −8), `archiver.sh`, `archiver_steps.sh` (snapshot every 8,000 steps, step-checked), `gpugate.sh`, `gpucheck.py` |
| Evaluation | `eval_watcher.sh`, `gpu_watch_eval.sh`, `srv_evalwatch.sh`, `srv_evalone.sh`, `probe_par.sh`, `run_eval_cprime.sh`, `aggregate_eval.py`, `ako_eval.py` (cross-lineage check against akochan) |
| Analyses and checks | `build_deal_in_table.py`, `verify_v5_obs.py`, `rho_kyoku.py` |
| Mahjax / Sichuan runs | `run_clean.sh`, `resume_clean.sh`, `resume_shaped.sh`, `run_srv3.sh`, `run_p3cap.sh`, `run_p3cap_seed.sh`, `run_sc_cap_eval.sh` |

## Six-room rule-policy evaluation

The CPU runner compares the shipped tile-efficiency AI with the candidate in
[`representative_ai_policy.py`](representative_ai_policy.py). Both arms use the same engine and legal move set.
For each seed, the baseline plays all seats. Then the candidate replaces one baseline seat at a time and rotates
through every seat on the same opening. The reported difference uses only the replaced seat. The seed group is the
bootstrap unit. Beijing and Hangzhou include matched opening streaks. A separate eight-hand panel for Tianjin,
Beijing and Hangzhou uses the same wall seed sequence and carries each match's own dealer changes and draws.

The final common panel used 256 seeds per room and completed 7,424 hands across both arms. Score units are specific
to each room. Rates are per focal seat-hand. Deal-in means a discard that someone claimed to win. Robbed kongs are
counted separately. The candidate can read its rack, the legal actions, the public rivers and calls, and the hand
exposed by an open-ready declaration. Timing is CPU process time on macOS arm64 with Python 3.13.9. Both selectors
ran on the same 384 positions per room with warm caches, including the cost of projecting their observations.

| Room | Candidate score change per hand, paired 95% CI | Deal-in | Self-draw win | CPU p95, baseline → candidate |
| --- | ---: | ---: | ---: | ---: |
| Tianjin Double Hun | +0.116 [−0.036, +0.284] | 0% → 0% | 18.26% → 19.04% | 0.46 → 0.92 ms |
| Beijing Upstairs Hun | +0.057 [0.000, +0.133] | 9.08% → 8.98% | 15.62% → 15.62% | 0.88 → 1.77 ms |
| Hong Kong Old Style | +0.406 [−0.156, +1.125] | 1.76% → 1.66% | 13.96% → 14.26% | 0.29 → 0.62 ms |
| Hangzhou Four-Player | −0.023 [−0.157, +0.121] | 0% → 0% | 25.00% → 24.90% | 0.91 → 1.81 ms |
| Xiangyang Ka Wu Xing | +0.415 [+0.296, +0.547] | 19.92% → 10.68% | 13.41% → 13.93% | 0.29 → 0.61 ms |
| Hongzhong Double Ma | −0.141 [−0.389, +0.115] | 0% → 0% | 25.00% → 24.12% | 0.27 → 0.59 ms |

All 2,304 concealed-tile reshuffles preserved the observed information, legal choices and selected action. On Xiangyang,
only avoiding a visible open-ready wait yielded +0.374 [+0.264, +0.491] and 11.59% deal-in. The full candidate added
+0.042 [−0.014, +0.104] over that simpler baseline on the same walls. Its gain against the shipped AI also held on the
separate 40,000 seed panel at +0.482 [+0.352, +0.620]. The eight-hand panels covered 1,280 hands in each of the
three rooms. Tianjin scored +0.231 [−0.095, +0.575], Beijing +0.007 [−0.041, +0.062], and Hangzhou +0.048
[−0.273, +0.312] per hand. Early Hangzhou and Hongzhong candidates rarely changed a move. The final common panel
uses a new seed range after adding Hangzhou call choices and Hongzhong tile-connectivity scoring.

For a first RL comparison, freeze the open-ready guard as the Xiangyang baseline. Test incremental value from learning
when to push a live hand and when to give up an uncertain discard. Use two fresh panels of 2,048 seed groups each,
rotate all three seats, and record score change, deal-in and CPU latency. Test Suizhou separately before sharing weights
because its multi-winner and pass rules differ. Run a larger CPU panel for Tianjin's consistently positive point estimates.
Use targeted Hangzhou float and feed positions before assigning training time to that family. Retain the shipped policy
in the other rooms while the return on a policy change is uncertain.

Run from the repository root.

```bash
python -m scripts.eval_representative_ai --seed 100000 --groups 256 --jobs 6
python -m scripts.eval_representative_ai --seed 100000 --groups 256 --rooms xiangyang-kawuxing --open-ready-only
python -m scripts.eval_representative_ai --seed 60000 --groups 32 --match --rooms tianjin-double-hun beijing-upstairs-mixed
python -m scripts.eval_representative_ai --seed 120000 --groups 32 --match --rooms hangzhou-three-feeds
python -m scripts.eval_representative_ai --seed 140000 --timing-positions 384
```
