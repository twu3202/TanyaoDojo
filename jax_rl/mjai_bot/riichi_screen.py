"""Score complete, first-trigger riichi/dama panels using only the standard library.

The historical panels played both continuations. Count where the alternative
could be omitted in a future screen, without changing the replay engine here.
"""
import argparse
import json
import math
from pathlib import Path

from replay_checks import audit_wall


GROUPS = 3200
POINTS = (90, 45, 0, -135)
CONTRASTS = ("candidate - pooled", "candidate - native", "pooled - native")
PAIRS = ((0, 1), (0, 2), (1, 2))
PUBLISHED = Path(__file__).resolve().parents[2] / "artifacts" / "riichi_screens.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_record(text):
    """Reject contradictory duplicate fields, including inside seat objects."""
    def unique_fields(pairs):
        record = {}
        for field, value in pairs:
            require(field not in record, f"duplicate field: {field}")
            record[field] = value
        return record
    return json.loads(text, object_pairs_hook=unique_fields)


def aggregate(walls, first, key):
    """Read one completed record per wall. Each seat is a trigger or explicit null."""
    require(type(first) is int and first >= 0, "expected a nonnegative first seed")
    require(type(key) is int and key >= 0 and key != 20260711, "use a separate diagnostic key")
    groups = triggers = native_riichi = audited = skippable = 0
    switches, sums, squares = [0] * 3, [0] * 3, [0] * 3
    for wall in walls:
        require(isinstance(wall, dict) and type(wall.get("seed")) is int
                and type(wall.get("key")) is int and wall["key"] == key
                and wall["seed"] == first + groups and groups < GROUPS,
                "missing, duplicate, unordered or out-of-panel wall")
        seats = wall.get("seats")
        require(isinstance(seats, list) and len(seats) == 4, "expected four seat slots")
        sampled = audit_wall(wall["seed"], key)
        delta = [0] * 3
        for seat in seats:
            if seat is None:
                continue
            require(isinstance(seat, dict), "invalid trigger")
            choices = [seat.get(k) for k in ("candidate", "pooled", "native")]
            require(all(type(a) is int and a in (0, 1) for a in choices), "invalid action")
            points = seat.get("points")
            require(isinstance(points, list) and len(points) == 2 and
                    all(type(p) in (int, float) and p in POINTS for p in points), "invalid terminal pair")
            require(seat.get("native_verified") is True, "unverified native control")
            checked = seat.get("audited")
            require(type(checked) is bool and (checked or not sampled), "missing branch audit")
            triggers += 1
            native_riichi += choices[2] == 0
            audited += checked
            skippable += not checked and choices[0] == choices[1] == choices[2]
            for j, (a, b) in enumerate(PAIRS):
                switches[j] += choices[a] != choices[b]
                delta[j] += points[choices[a]] - points[choices[b]]
        for j, total in enumerate(delta):
            # Keep all four rotations in the denominator, even an all-null wall.
            sums[j] += total / 4
            squares[j] += (total / 4) ** 2
        groups += 1
    require(groups == GROUPS, "incomplete panel")
    return dict(groups=groups, triggers=triggers, native_riichi=native_riichi,
                audited=audited, skippable=skippable, switches=switches,
                sums=sums, squares=squares)


def evaluate(panel):
    """Recover the paired intervals and the original two-endpoint screening rule."""
    n, t, r = panel["groups"], panel["triggers"], panel["native_riichi"]
    audited, skip = panel["audited"], panel["skippable"]
    switches, sums, squares = panel["switches"], panel["sums"], panel["squares"]
    require(all(type(v) is int for v in (n, t, r, audited, skip))
            and n == GROUPS and 0 <= r <= t <= 4 * n and 0 <= audited <= t,
            "invalid coverage")
    require(all(len(v) == 3 for v in (switches, sums, squares)), "expected three contrasts")
    # For three binary policies, every non-unanimous trigger changes exactly two pairs.
    require(all(type(v) is int and v >= 0 for v in switches), "invalid switch count")
    split, parity = divmod(sum(switches), 2)
    require(not parity and max(switches) <= split <= t, "impossible switch counts")
    require(max(0, t - split - audited) <= skip <= min(t - split, t - audited),
            "invalid unanimous count outside audits")
    require(all(type(v) in (int, float) and math.isfinite(v) for v in sums + squares)
            and sums[0] == sums[1] - sums[2], "inconsistent contrast sums")
    # Wall means are multiples of 45/4. Use integer units for the covariance check.
    step = 45 / 4
    require(all(s % step == 0 and ss % (step ** 2) == 0 for s, ss in zip(sums, squares)),
            "moments off the placement-point grid")
    intervals = []
    scatter = []
    for changes, total, ss in zip(switches, sums, squares):
        # Each changed seat can contribute at most 225 / 4 to a wall mean.
        require(abs(total) <= changes * 225 / 4 and total ** 2 <= ss * min(n, changes)
                and 0 <= ss <= 225 ** 2 * min(n, changes / 4), "impossible wall moments")
        scatter.append(n * int(ss / step ** 2) - int(total / step) ** 2)
        mean = total / n
        half = 1.96 * math.sqrt((n * ss - total ** 2) / (n ** 2 * (n - 1)))
        intervals.append((mean, mean - half, mean + half))
    # The third contrast is the second minus the first, so Cauchy-Schwarz applies.
    a, b, c = scatter
    require((a + b - c) ** 2 <= 4 * a * b, "inconsistent contrast variances")
    coverage = (t >= 2500 and min(r, t - r) >= 500
                and switches[1] >= 300 and switches[0] >= 200)
    decision = "insufficient_coverage"
    if coverage:
        advance = all(mean >= threshold and low > 0
                      for (mean, low, _), threshold in zip(intervals[:2], (.40, .35)))
        decision = "replicate" if advance else "close"
    return dict(coverage=coverage, decision=decision,
                intervals=dict(zip(CONTRASTS, intervals)), unanimous=t - split)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--published", action="store_true", help="recompute the published summaries")
    source.add_argument("--walls", type=Path, help="local JSONL in ascending seed order")
    parser.add_argument("--first", type=int)
    parser.add_argument("--seed-key", type=int)
    args = parser.parse_args()
    if args.published:
        if args.first is not None or args.seed_key is not None:
            parser.error("seed arguments apply only to --walls")
        panels = parse_record(PUBLISHED.read_text(encoding="utf-8"))
    else:
        if args.first is None or args.seed_key is None:
            parser.error("--walls requires --first and --seed-key")
        with args.walls.open(encoding="utf-8") as stream:
            panels = {"local": aggregate(map(parse_record, stream), args.first, args.seed_key)}
    for name, panel in panels.items():
        result = evaluate(panel)
        print(f"{name}  {panel['groups']} walls  {panel['triggers']} triggers  "
              f"{panel['skippable']} unanimous outside audits  coverage={result['coverage']}  {result['decision']}")
        if not result["coverage"]:
            continue
        for label, (mean, low, high) in result["intervals"].items():
            print(f"  {label:20} {mean:+.4f}  [{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    main()
