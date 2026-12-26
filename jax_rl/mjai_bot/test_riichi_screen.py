"""Offline regressions for first-trigger, two-action riichi diagnostics."""
import json
import unittest

from replay_checks import audit_wall
from riichi_screen import CONTRASTS, GROUPS, PUBLISHED, aggregate, evaluate, parse_record


KEY = 12345


def trigger(candidate=0, pooled=1, native=1, **changes):
    record = dict(native=native, pooled=pooled, candidate=candidate,
                  points=[45.0, 0.0], audited=True, native_verified=True)
    return {**record, **changes}


def walls(*seats, n=GROUPS):
    for i in range(n):
        yield dict(seed=i, key=KEY, seats=list(seats) + [None] * (4 - len(seats)))


class RiichiScreenTest(unittest.TestCase):
    def test_published_moments(self):
        panels = json.loads(PUBLISHED.read_text(encoding="utf-8"))
        expected = {
            "Split agreement": (-.024609375, -.23758244, .18836369),
            "No explicit prior": (.00703125, -.25449034, .26855284),
            "Context interactions": (.080859375, -.12713245, .28885120),
        }
        self.assertEqual(set(panels), set(expected))
        for name, panel in panels.items():
            report = evaluate(panel)
            self.assertTrue(report["coverage"])
            self.assertEqual(report["decision"], "close")
            for actual, target in zip(report["intervals"][CONTRASTS[0]], expected[name]):
                self.assertAlmostEqual(actual, target)
        self.assertEqual(sum(p["triggers"] for p in panels.values()), 13088)
        self.assertEqual(sum(p["skippable"] for p in panels.values()), 9383)

    def test_untriggered_walls_and_seats_keep_their_weight(self):
        records = list(walls())
        records[0]["seats"] = [trigger(), trigger(), None, None]
        panel = aggregate(records, 0, KEY)
        self.assertEqual(panel["sums"], [22.5, 22.5, 0])
        self.assertEqual(panel["squares"], [22.5 ** 2, 22.5 ** 2, 0])
        report = evaluate(panel)
        mean, low, high = report["intervals"][CONTRASTS[0]]
        self.assertEqual(mean, 22.5 / GROUPS)
        self.assertAlmostEqual(high - low, 2 * 1.96 * mean)
        self.assertFalse(report["coverage"])
        self.assertEqual(report["decision"], "insufficient_coverage")

    def test_no_triggers_do_not_support_a_decision(self):
        report = evaluate(aggregate(walls(), 0, KEY))
        self.assertEqual(report["decision"], "insufficient_coverage")

    def test_reject_duplicate_json_fields(self):
        with self.assertRaisesRegex(ValueError, "duplicate field"):
            parse_record('{"seats":[{"native_verified":false,"native_verified":true}]}')

    def test_reject_incompatible_moments(self):
        panel = parse_record(PUBLISHED.read_text(encoding="utf-8"))["Split agreement"]
        with self.assertRaisesRegex(ValueError, "variances"):
            evaluate(dict(panel, sums=[1440, 1440, 0], squares=[16200, 16200, 1265625]))
        with self.assertRaisesRegex(ValueError, "grid"):
            evaluate(dict(panel, sums=[0.5, 0.5, 0]))

    def test_both_comparisons_must_pass(self):
        left = trigger()
        right = trigger(1, 0, 0, points=[0, 45])
        report = evaluate(aggregate(walls(left, right), 0, KEY))
        self.assertEqual(report["decision"], "replicate")
        left["pooled"] = 0
        right["points"] = [45, 0]
        report = evaluate(aggregate(walls(left, right), 0, KEY))
        self.assertTrue(report["coverage"])
        self.assertEqual(report["decision"], "close")

    def test_zero_sum_from_equal_payoffs_is_not_action_agreement(self):
        rows = list(walls())
        row = next(w for w in rows if not audit_wall(w["seed"], KEY))
        row["seats"] = [trigger(0, 0, 0, audited=False), trigger(1, 1, 1),
                        trigger(points=[45, 45], audited=False), None]
        panel = aggregate(rows, 0, KEY)
        self.assertEqual(evaluate(panel)["unanimous"], 2)
        self.assertEqual(panel["skippable"], 1)

    def test_reject_invalid_triggers(self):
        for item in (trigger(native=True), trigger(candidate=2), trigger(points=[45, 80]),
                     trigger(points=[False, 45]), trigger(native_verified=False)):
            with self.subTest(item=item), self.assertRaises(ValueError):
                aggregate(walls(item), 0, KEY)
        with self.assertRaisesRegex(ValueError, "branch audit"):
            aggregate(walls(trigger(audited=False)), 0, KEY)

    def test_reject_invalid_inventory(self):
        for change in (dict(seed=1), dict(key=0), dict(seats=[None] * 3)):
            rows = list(walls())
            rows[2].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                aggregate(rows, 0, KEY)
        for n in (GROUPS - 1, GROUPS + 1):
            with self.assertRaises(ValueError):
                aggregate(walls(n=n), 0, KEY)
        with self.assertRaisesRegex(ValueError, "diagnostic key"):
            aggregate(walls(), 0, 20260711)

    def test_reject_inconsistent_summaries(self):
        panel = aggregate(walls(trigger()), 0, KEY)
        for change in (dict(switches=[1, 2, 0]), dict(skippable=1),
                       dict(sums=[0, 1, 0]), dict(squares=[0, 0, 0])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate({**panel, **change})


if __name__ == "__main__":
    unittest.main()
