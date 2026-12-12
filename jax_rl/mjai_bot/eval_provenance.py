"""Run receipts for isolated duplicate-evaluation directories."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


RECEIPT = "run.json"
SCHEMA = 1


def file_sha256(path):
    with open(path, "rb") as handle:
        digest = hashlib.sha256()
        for data in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def log_sha256(paths):
    digest = hashlib.sha256()
    for path in sorted(map(Path, paths)):
        digest.update(f"{path.name} {file_sha256(path)}\n".encode("utf-8"))
    return digest.hexdigest()


def log_names(first, groups, key):
    return {f"{seed}_{key}_{seat}.json.gz"
            for seed in range(first, first + groups) for seat in "abcd"}


def write_receipt(directory, run):
    directory = Path(directory)
    paths = list(directory.glob("*.json.gz"))
    if {p.name for p in paths} != log_names(run["first"], run["groups"], run["seed_key"]):
        raise ValueError("Arena output does not match the complete run inventory")
    receipt = dict(run, schema=SCHEMA, logs_sha256=log_sha256(paths))
    temporary = directory / (RECEIPT + ".partial")
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    temporary.replace(directory / RECEIPT)


def validate_receipt(run):
    def digest(value):
        return (isinstance(value, str) and len(value) == 64
                and all(c in "0123456789abcdef" for c in value))

    if run["schema"] != SCHEMA or tuple(run["pts"]) != (90.0, 45.0, 0.0, -135.0):
        raise ValueError("unsupported receipt schema or placement points")
    if not isinstance(run["source_sha256"], dict) or not run["source_sha256"]:
        raise ValueError("run receipt is missing source hashes")
    weights = run["challenger_sha256"]
    if not isinstance(weights, list) or not weights:
        raise ValueError("run receipt is missing challenger weights")
    if not all(digest(h) for h in (*weights, run["champion_sha256"], run["logs_sha256"],
                                   *run["source_sha256"].values())):
        raise ValueError("invalid SHA-256 in run receipt")
    for key in ("device", "champion_name", "challenger_name", "torch_version"):
        if not isinstance(run[key], str) or not run[key]:
            raise ValueError(f"run receipt is missing {key}")
    for key in ("champion_amp", "tf32_matmul", "tf32_cudnn"):
        if type(run[key]) is not bool:
            raise ValueError(f"run receipt is missing effective {key}")
    if run["challenger_amp"] is not None and type(run["challenger_amp"]) is not bool:
        raise ValueError("invalid challenger precision in run receipt")
    if "code_commit" not in run:
        raise ValueError("run receipt is missing the code revision field")
    if any(type(run[key]) is not int or run[key] < 0 for key in ("first", "groups", "seed_key")) or run["groups"] == 0:
        raise ValueError("invalid run inventory")
    if run["challenger_name"] == run["champion_name"]:
        raise ValueError("identical player names")
    ranks = run["rankings"]
    if len(ranks) != 4 or any(type(n) is not int or n < 0 for n in ranks) or sum(ranks) != 4 * run["groups"]:
        raise ValueError("run receipt contains an incomplete placement histogram")


def check_panel(receipts, require=False):
    """Compare runtime settings across every segment, and weights within each arm."""
    runs = [run for arm in receipts for run in arm]
    if not require and all(r is None for r in runs):
        return
    if any(r is None for r in runs):
        raise ValueError("missing run provenance")
    common = ("champion_name", "champion_sha256", "device", "champion_amp",
              "challenger_amp", "tf32_matmul", "tf32_cudnn", "code_commit",
              "source_sha256", "torch_version")
    for run in runs:
        validate_receipt(run)
        if run["seed_key"] != 20260711:
            raise ValueError("unexpected benchmark seed key")
        if any(run[k] != runs[0][k] for k in common):
            raise ValueError("execution provenance differs between runs")
        if require and (run["champion_amp"] or run["challenger_amp"]
                        or run["tf32_matmul"] or run["tf32_cudnn"]):
            raise ValueError("fixed evaluation requires FP32 with AMP and TF32 off")
    for arm in receipts:
        for run in arm:
            if (run["challenger_sha256"] != arm[0]["challenger_sha256"]
                    or run.get("challenger_type") != arm[0].get("challenger_type")):
                raise ValueError("challenger differs between segments")


def check_scores(points, means, run=None):
    import numpy as np
    values = (90, 45, 0, -135)
    if points.shape != (len(means), 4) or not np.isin(points, values).all():
        raise ValueError("expected four valid rotation scores per seed")
    if not np.array_equal(means, points.mean(axis=1)):
        raise ValueError("group scores do not match the rotations")
    if run is not None and [int((points == v).sum()) for v in values] != run["rankings"]:
        raise ValueError("score dump differs from the recorded histogram")
