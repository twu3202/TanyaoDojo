"""Compare exactly 25,000 four-seat groups across one or more score dumps."""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

from eval_provenance import check_panel, check_scores, validate_receipt
from merge12k import KEY, summarize


def load(directory, prefix, require):
    series = []
    receipts = []
    for path in sorted(directory.glob(f"{glob.escape(prefix)}_s[0-9]*_gpufp32.npz")):
        with np.load(path, allow_pickle=False) as data:
            seeds, means = data["seed"], data["mean"]
            if (not seeds.size or seeds.ndim != 1 or seeds.dtype.kind not in "iu"
                    or means.shape != seeds.shape or not np.isfinite(means).all()):
                raise ValueError(f"{path.name}: invalid score vector")
            if "seed_key" in data and data["seed_key"].item() != KEY:
                raise ValueError(f"{path.name}: wrong seed key")
            run = json.loads(data["provenance"].item()) if "provenance" in data else None
            if run is not None:
                validate_receipt(run)
                expected = np.arange(run["first"], run["first"] + run["groups"])
                if not np.array_equal(seeds, expected):
                    raise ValueError(f"{path.name}: mismatched run range")
            if require or run is not None or "pt4" in data:
                check_scores(data["pt4"], means, run)
            series.append((seeds, means))
            receipts.append(run)
    if not series:
        raise ValueError("no score dumps for this prefix")
    seeds, means = map(np.concatenate, zip(*series))
    order = np.argsort(seeds)
    if not np.array_equal(seeds[order], np.arange(10000, 35000)):
        raise ValueError("need every seed 10000..34999 exactly once")
    return means[order], receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control")
    parser.add_argument("candidate")
    parser.add_argument("--directory", type=Path,
                        default=Path.home() / "Projects" / "better_mortal" / "runs" / "evaldump")
    parser.add_argument("--require-provenance", action="store_true")
    args = parser.parse_args()
    try:
        a, ra = load(args.directory, args.control, args.require_provenance)
        b, rb = load(args.directory, args.candidate, args.require_provenance)
        check_panel((ra, rb), args.require_provenance)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(2, f"INCOMPLETE: {error}\n")
    if ra[0] is None:
        print("Legacy score dumps: runtime and checkpoint identity unverified")
    summarize("100k", a, b)


if __name__ == "__main__":
    main()
