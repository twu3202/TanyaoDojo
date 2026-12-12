"""
复核我们自己的评测口径:複式 1v3 的置信区间该按"局"还是按"牌局组"算?

按局的对照值:ci = 1.96 * std(每局顺位点) / sqrt(n),n = 4 × seed 数。
但複式的设计就是同一副牌换四个座位各打一遍——组内四局**不独立**,把它们当
4 个独立样本会把有效样本量当成 4 倍。方向取决于组内相关 ICC:
  ICC < 0(座位优势被抵消,複式的本意) → 真 SE 更小,现行 CI **偏保守**
  ICC > 0(牌型本身对挑战者有利/不利)   → 真 SE 更大,现行 CI **偏窄,显著性被高估**

本脚本从 leanjax_eval/ 的 mjai 日志直接重算两种 CI 并给出 ICC。
自检:按局重算的 avg_pt 必须复现 run_eval 打印的值,否则座位映射错了。

用法: python group_ci.py [--log-dir ...] [--seed-lo 14000] [--seed-hi 15999]
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
from collections import defaultdict

import numpy as np

from eval_provenance import RECEIPT, log_names, log_sha256, validate_receipt

PTS = np.array([90.0, 45.0, 0.0, -135.0])
SUFFIX_SEAT = {"a": 0, "b": 1, "c": 2, "d": 3}   # 旋转后缀 → 挑战者座位
NAME_RE = re.compile(r"(\d+)_(\d+)_([a-d])\.json\.gz$")


def final_scores(path, *, identity=None):
    """终局点数。⚠️ 不能只累加 hora/ryukyoku 的 deltas —— mjai 的 reach_accepted
    不带 deltas,立直的 1000 点押金是隐含的;漏掉它会把终局分算高、顺位算错
    (实测整段 avg_pt 偏差 0.47pt)。故以每局 start_kyoku 的权威 scores 为准,
    只对最后一局手工结算:押金 + deltas + 流局时残留供托归第一名(天凤规则)。"""
    sc = None
    kyotaku = 0
    reaches = [0, 0, 0, 0]
    deltas = [0, 0, 0, 0]
    hora = False
    ended = False
    first = True
    in_hand = False
    settled = False
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            ev = json.loads(line)
            t = ev.get("type")
            if identity is not None:
                seed, key, seat, players = identity
                if first:
                    names = ev.get("names")
                    if t != "start_game" or ev.get("seed") != [seed, key]:
                        raise ValueError("first event must be start_game with the filename seed and seed key")
                    if not isinstance(names, list) or len(names) != 4 or not all(isinstance(n, str) and n for n in names):
                        raise ValueError("start_game must name all four players")
                    challenger = names[seat]
                    opponents = {n for i, n in enumerate(names) if i != seat}
                    if len(opponents) != 1 or challenger in opponents:
                        raise ValueError("player names do not match the challenger rotation")
                    names_pair = (challenger, opponents.pop())
                    if players and names_pair != players[0]:
                        raise ValueError("player names do not match the run")
                    if not players:
                        players.append(names_pair)
                    first = False
                elif ended or t == "start_game":
                    raise ValueError("game has a repeated start_game or an event after end_game")
                elif t not in ("start_kyoku", "end_game") and not in_hand:
                    raise ValueError("event outside a hand")
                elif t == "start_kyoku":
                    scores = ev.get("scores")
                    if in_hand or not isinstance(scores, list) or len(scores) != 4 or any(type(n) is not int for n in scores):
                        raise ValueError("invalid start_kyoku boundary or seat scores")
                    in_hand, settled = True, False
                elif t in ("hora", "ryukyoku"):
                    delta = ev.get("deltas")
                    if not in_hand or (delta is not None and (
                        not isinstance(delta, list) or len(delta) != 4 or any(type(n) is not int for n in delta)
                    )):
                        raise ValueError("invalid hand settlement or seat deltas")
                    settled = True
                elif t == "end_kyoku":
                    if not in_hand or not settled:
                        raise ValueError("end_kyoku requires a hand and its settlement")
                    in_hand = False
                elif t == "end_game" and (in_hand or sc is None):
                    raise ValueError("end_game requires at least one completed hand")
            if t == "end_game":
                ended = True
            if t == "start_kyoku":
                sc = list(ev["scores"])
                kyotaku = int(ev.get("kyotaku", 0))
                reaches = [0, 0, 0, 0]
                deltas = [0, 0, 0, 0]
                hora = False
            elif t == "reach_accepted":
                reaches[int(ev["actor"])] += 1
            elif t in ("hora", "ryukyoku"):
                if t == "hora":
                    hora = True
                for i, v in enumerate(ev.get("deltas") or [0] * 4):
                    deltas[i] += int(v)
    if sc is None:
        return [25000] * 4, ended
    fin = [sc[i] - 1000 * reaches[i] + deltas[i] for i in range(4)]
    if not hora:                       # 流局:台上残留立直棒归终局第一名
        left = kyotaku + sum(reaches)
        if left:
            top = max(range(4), key=lambda i: (fin[i], -i))
            fin[top] += 1000 * left
    return fin, ended


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default=os.path.expanduser(
        "~/Projects/better_mortal/runs/leanjax_eval"))
    ap.add_argument("--seed-lo", type=int, default=14000)
    ap.add_argument("--seed-hi", type=int, default=15999)
    ap.add_argument("--seed-key", type=int, metavar="KEY",
                    help="only read logs whose filename has this seed key")
    ap.add_argument("--newer-than", type=float, default=0.0,
                    help="只取 mtime 晚于该 epoch 秒的文件(隔离本次 run 的日志)")
    ap.add_argument("--dump", default=None,
                    help="把逐牌局组的顺位点存成 npz(seed, pt4, mean),供配对比较。"
                         "⚠️ 日志目录按 seed 命名会被后续 run 覆盖,要配对就必须先 dump")
    ap.add_argument("--strict", action="store_true",
                    help="every seed in [seed-lo, seed-hi] must have all four rotations, each ending in end_game; "
                         "otherwise print INCOMPLETE, dump nothing and exit 2 (chains key on the '正确口径' line)")
    ap.add_argument("--challenger-name", help="expected challenger in every strict rotation")
    ap.add_argument("--champion-name", help="expected opponent name in every strict rotation")
    ap.add_argument("--require-provenance", action="store_true",
                    help="require and verify the complete run.json emitted by run_eval.py --record-provenance")
    args = ap.parse_args()
    if (args.challenger_name is None) != (args.champion_name is None):
        ap.error("supply both expected player names")
    if (args.challenger_name or args.require_provenance) and not args.strict:
        ap.error("player or provenance checks require --strict")
    players = [(args.challenger_name, args.champion_name)] if args.challenger_name is not None else []
    receipt = None
    receipt_path = os.path.join(args.log_dir, RECEIPT)
    if args.strict and (args.require_provenance or os.path.exists(receipt_path)):
        try:
            with open(receipt_path, encoding="utf-8") as handle:
                receipt = json.load(handle)
            validate_receipt(receipt)
            if (receipt["first"] != args.seed_lo or
                    receipt["groups"] != args.seed_hi - args.seed_lo + 1):
                raise ValueError("run.json does not cover this full seed segment")
            if args.seed_key is not None and receipt["seed_key"] != args.seed_key:
                raise ValueError("run.json uses a different seed key")
            args.seed_key = receipt["seed_key"]
            inventory = {os.path.basename(p) for p in glob.glob(os.path.join(args.log_dir, "*.json.gz"))}
            if inventory != log_names(receipt["first"], receipt["groups"], args.seed_key):
                raise ValueError("log directory does not match the receipt inventory")
            names = (receipt["challenger_name"], receipt["champion_name"])
            if players and players[0] != names:
                raise ValueError("run.json player names do not match the requested matchup")
            players = [names]
        except (OSError, ValueError, TypeError, KeyError) as error:
            print(f"INCOMPLETE: invalid run provenance: {error}")
            raise SystemExit(2)

    groups = defaultdict(dict)
    seed_keys = set()
    for p in glob.glob(os.path.join(args.log_dir, "*.json.gz")):
        m = NAME_RE.search(os.path.basename(p))
        if not m:
            continue
        seed = int(m.group(1))
        if not (args.seed_lo <= seed <= args.seed_hi):
            continue
        if os.path.getmtime(p) < args.newer_than:
            continue
        seed_key = int(m.group(2))
        if args.seed_key is not None and seed_key != args.seed_key:
            continue
        suf = m.group(3)
        if args.strict and (os.path.basename(p) != f"{seed}_{seed_key}_{suf}.json.gz" or suf in groups[seed]):
            if suf in groups[seed] and seed_key not in seed_keys:
                print("INCOMPLETE: mixed seed keys; use --seed-key to select one")
            else:
                print(f"INCOMPLETE: noncanonical or duplicate rotation {os.path.basename(p)}")
            raise SystemExit(2)
        seed_keys.add(seed_key)
        groups[seed][suf] = p

    if args.strict and len(seed_keys) > 1:
        print("INCOMPLETE: mixed seed keys; use --seed-key to select one")
        raise SystemExit(2)

    full = {s: d for s, d in groups.items() if len(d) == 4}
    print(f"完整牌局组 = {len(full):,}  (局数 {4*len(full):,})")
    if not full:
        if args.strict:
            print(f"INCOMPLETE: 0 of {args.seed_hi - args.seed_lo + 1:,} groups")
            raise SystemExit(2)
        return

    scores, unended = {}, set()
    for seed in sorted(full):
        for suf, path in full[seed].items():
            try:
                identity = (seed, next(iter(seed_keys)), SUFFIX_SEAT[suf], players) if args.strict else None
                sc, ended = final_scores(path, identity=identity)
            except (OSError, EOFError, ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
                if not args.strict:
                    raise
                print(f"INCOMPLETE: {os.path.basename(path)}: {error}")
                raise SystemExit(2)
            scores[seed, suf] = sc
            if not ended:
                unended.add(seed)
    if unended:
        print(f"⚠️ {len(unended):,} 组有日志没有 end_game(对局被截断)")
    if args.strict:
        want = args.seed_hi - args.seed_lo + 1
        ok = len(full) - len(unended & set(full))
        if ok != want:
            print(f"INCOMPLETE: {ok:,} of {want:,} groups complete "
                  f"({want - len(full):,} missing or partial, {len(unended):,} truncated)")
            raise SystemExit(2)

    per_game, per_group, seeds = [], [], []
    rows = []
    for seed in sorted(full):
        pts = []
        for suf in sorted(full[seed]):
            sc = scores[seed, suf]
            seat = SUFFIX_SEAT[suf]
            order = sorted(range(4), key=lambda i: (-sc[i], i))
            rank = order.index(seat)
            pts.append(PTS[rank])
        per_game.extend(pts)
        per_group.append(np.mean(pts))
        seeds.append(seed)
        rows.append(pts)
    if receipt is not None:
        paths = [path for rotations in full.values() for path in rotations.values()]
        expected_histogram = [per_game.count(value) for value in PTS]
        if log_sha256(paths) != receipt.get("logs_sha256") or expected_histogram != receipt.get("rankings"):
            print("INCOMPLETE: log hashes or reconstructed placement histogram do not match run.json")
            raise SystemExit(2)
    if args.dump:
        fields = {"seed": np.array(seeds), "pt4": np.array(rows), "mean": np.array(per_group)}
        if args.strict:
            fields["seed_key"] = np.array(next(iter(seed_keys)))
        if receipt is not None:
            fields["provenance"] = np.array(json.dumps(receipt, sort_keys=True))
        from pathlib import Path
        import tempfile
        dest = Path(args.dump if args.dump.endswith(".npz") else args.dump + ".npz")
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            with tmp.open("wb") as handle:
                np.savez_compressed(handle, **fields)
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"dump -> {args.dump}  ({len(seeds):,} 组)")

    g = np.array(per_game)
    gr = np.array(per_group)
    n, k = len(g), len(gr)
    ci_game = 1.96 * g.std(ddof=1) / np.sqrt(n)
    print(f"avg_pt(按局重算) = {g.mean():+.3f}")
    print(f"  对照口径(按局, n={n:,})   : ±{ci_game:.3f}")
    if k == 1:
        print("  正确口径(按组, k=1)   : interval unavailable for one group")
        return
    ci_group = 1.96 * gr.std(ddof=1) / np.sqrt(k)
    print(f"  正确口径(按组, k={k:,})   : ±{ci_group:.3f}")
    if ci_game:
        icc = (4 * gr.var(ddof=1) / g.var(ddof=1) - 1) / 3
        print(f"  比值 = {ci_group/ci_game:.3f}   组内相关 ICC = {icc:+.4f}")


if __name__ == "__main__":
    main()
