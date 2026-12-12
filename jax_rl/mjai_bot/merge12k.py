"""Compare the two fixed complete duplicate segments, paired by wall group."""
import argparse
import json

import numpy as np

from eval_provenance import SCHEMA, check_panel, check_scores, validate_receipt


KEY = 20260711
PTS = (90.0, 45.0, 0.0, -135.0)


def load_segment(path, start, stop, require_provenance):
    with np.load(path, allow_pickle=False) as data:
        seeds = data["seed"]
        points = data["pt4"]
        mean = data["mean"]
        if seeds.dtype.kind not in 'iu' or not np.array_equal(seeds, np.arange(start, stop)):
            raise ValueError(f"{path}: expected every seed from {start} through {stop - 1}, once and in order")
        check_scores(points, mean)
        if "seed_key" in data and data["seed_key"].item() != KEY:
            raise ValueError(f"{path}: expected seed key {KEY}")
        if "provenance" not in data:
            if require_provenance:
                raise ValueError(f"{path}: missing run provenance")
            return mean, None
        run = json.loads(data["provenance"].item())
        validate_receipt(run)
        if (run["schema"], run["first"], run["groups"], run["seed_key"], tuple(run["pts"])) != (
            SCHEMA, start, stop - start, KEY, PTS
        ):
            raise ValueError(f"{path}: run provenance does not match the fixed segment")
        check_scores(points, mean, run)
        return mean, run


def summarize(label, a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    difference = b - a
    se = difference.std(ddof=1) / np.sqrt(len(difference))
    halfwidth = 1.96 * b.std(ddof=1) / np.sqrt(len(b))
    z = f"{difference.mean() / se:+.2f}" if se else "n/a"
    correlation = f"{np.corrcoef(a, b)[0, 1]:+.3f}" if a.std() and b.std() else "n/a"
    print(f"  {label:7s} 组数 {len(difference):5d}  B avg_pt = {b.mean():+.3f} ± {halfwidth:.3f}   "
          f"(A {a.mean():+.3f})   B - A = {difference.mean():+.3f} ± {1.96 * se:.3f}  "
          f"z = {z}  r = {correlation}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control_4k", "candidate_4k", "control_8k", "candidate_8k"):
        parser.add_argument(name)
    parser.add_argument("--require-provenance", action="store_true")
    args = parser.parse_args()
    try:
        a1, ra1 = load_segment(args.control_4k, 10000, 11000, args.require_provenance)
        b1, rb1 = load_segment(args.candidate_4k, 10000, 11000, args.require_provenance)
        a2, ra2 = load_segment(args.control_8k, 14000, 16000, args.require_provenance)
        b2, rb2 = load_segment(args.candidate_8k, 14000, 16000, args.require_provenance)
        check_panel(((ra1, ra2), (rb1, rb2)), args.require_provenance)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"INCOMPLETE: {error}\n")

    if ra1 is None:
        print("Legacy score dumps: runtime and checkpoint identity unverified")
    summarize("s10000", a1, b1)
    summarize("s14000", a2, b2)
    summarize("12k", np.concatenate([a1, a2]), np.concatenate([b1, b2]))


if __name__ == "__main__":
    main()
