"""Strict duplicate-evaluation log and provenance regressions."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from eval_provenance import check_panel, write_receipt
from pair100k import load as load_milestone


SCRIPT = Path(__file__).with_name("group_ci.py")
BENCHMARK_KEY = 20260711
OTHER_KEY = 12345


class GroupCITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.dump = self.directory / "scores.npz"

    def log(self, seed, key, rotation, *, ended=True, corruption=None):
        scores = [43_000, 29_000, 20_000, 8_000]
        if key == OTHER_KEY or (seed == 10001 and rotation == "a"):
            scores.reverse()
        names = ["mortal-v4"] * 4
        names["abcd".index(rotation)] = "candidate"
        if corruption == "wrong seat":
            names = ["candidate", "mortal-v4", "mortal-v4", "mortal-v4"]
        internal_key = OTHER_KEY if corruption == "wrong key" else key
        events = [{"type": "start_game", "seed": [seed, internal_key], "names": names},
                  {"type": "start_kyoku", "scores": scores},
                  {"type": "ryukyoku", "deltas": [0] * 4}, {"type": "end_kyoku"}]
        if ended:
            events.append({"type": "end_game"})
        if corruption == "empty game":
            events = events[-1:]
        if corruption == "unsettled hand":
            del events[2]
        if corruption == "event after end":
            events.append(events[1])
        basename = f"{seed}_{key}_{rotation}.json.gz"
        if corruption == "alias":
            basename = "copy_" + basename
        with gzip.open(self.directory / basename, "wt", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event) + "\n")

    def score(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--strict", "--log-dir", str(self.directory),
             "--seed-lo", "10000", "--seed-hi", "10001", "--dump", str(self.dump), *args],
            capture_output=True, text=True,
        )

    def complete(self, corruption=None):
        for seed in (10000, 10001):
            for rotation in "abcd":
                self.log(seed, BENCHMARK_KEY, rotation,
                         corruption=corruption if (seed, rotation) == (10000, "b") else None)

    def assert_rejected(self, result, expected):
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn(expected, result.stdout)
        self.assertFalse(self.dump.exists())

    def test_mixed_keys_cannot_complete_one_group(self):
        for seed in (10000, 10001):
            for rotation in "ab":
                self.log(seed, BENCHMARK_KEY, rotation)
            for rotation in "cd":
                self.log(seed, OTHER_KEY, rotation)
        self.assert_rejected(self.score(), "mixed seed keys")
        self.assert_rejected(self.score("--seed-key", str(BENCHMARK_KEY)), "INCOMPLETE")

    def test_explicit_key_selects_only_its_own_games(self):
        self.complete()
        for seed in (10000, 10001):
            for rotation in "abcd":
                self.log(seed, OTHER_KEY, rotation)
        result = self.score("--seed-key", str(BENCHMARK_KEY))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with np.load(self.dump) as scores:
            self.assertEqual(scores["seed"].tolist(), [10000, 10001])
            self.assertEqual(scores["pt4"][0].tolist(), [90, 45, 0, -135])

    def test_existing_single_key_invocation_still_works(self):
        self.complete()
        result = self.score()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.dump.exists())

    def test_unfinished_rotation_still_fails(self):
        self.complete()
        self.log(10000, BENCHMARK_KEY, "b", ended=False)
        self.assert_rejected(self.score(), "truncated")

    def test_malformed_games_are_rejected(self):
        cases = {"wrong key": "filename seed", "wrong seat": "challenger rotation",
                 "empty game": "first event", "event after end": "after end_game",
                 "unsettled hand": "requires a hand and its settlement"}
        for case, reason in cases.items():
            with self.subTest(case=case):
                self.complete(case)
                self.assert_rejected(self.score(), reason)

    def test_duplicate_alias_is_rejected(self):
        self.complete()
        self.log(10000, BENCHMARK_KEY, "b", corruption="alias")
        self.assert_rejected(self.score(), "noncanonical or duplicate")

    def test_receipt_binds_raw_logs_and_engine_rankings(self):
        self.complete()
        args = ("--require-provenance", "--seed-key", str(BENCHMARK_KEY))
        self.assert_rejected(self.score(*args), "invalid run provenance")
        receipt = {"first": 10000, "groups": 2, "seed_key": BENCHMARK_KEY,
                   "challenger_name": "candidate", "champion_name": "mortal-v4",
                   "rankings": [1, 1, 1, 5], "pts": [90, 45, 0, -135],
                   "source_sha256": {"run_eval.py": "a" * 64}, "code_commit": None,
                   "challenger_sha256": ["b" * 64], "champion_sha256": "c" * 64,
                   "device": "cpu", "torch_version": "test", "champion_amp": False,
                   "challenger_amp": False, "tf32_cudnn": False, "tf32_matmul": False}
        write_receipt(self.directory, receipt)
        self.assert_rejected(self.score(*args), "placement histogram")
        receipt["rankings"] = [1, 2, 2, 3]
        write_receipt(self.directory, receipt)
        result = self.score(*args)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with np.load(self.dump) as scores:
            self.assertEqual(scores["seed_key"].item(), BENCHMARK_KEY)
            self.assertEqual(json.loads(scores["provenance"].item())["rankings"], receipt["rankings"])
        self.dump.unlink()
        self.log(10001, BENCHMARK_KEY, "b")
        path = self.directory / f"10001_{BENCHMARK_KEY}_b.json.gz"
        with gzip.open(path, "at", encoding="utf-8") as handle:
            handle.write("\n")
        self.assert_rejected(self.score(*args), "log hashes")

    def test_fixed_panel_cannot_mix_execution_settings(self):
        run = dict(schema=1, first=10000, groups=1, seed_key=BENCHMARK_KEY,
                   challenger_name="candidate", champion_name="mortal-v4", rankings=[1]*4,
                   pts=[90, 45, 0, -135], source_sha256={"engine": "a"*64},
                   champion_sha256="b"*64, challenger_sha256=["c"*64], logs_sha256="d"*64,
                   code_commit="test", device="cpu", torch_version="test",
                   champion_amp=False, challenger_amp=False, tf32_matmul=False, tf32_cudnn=False)
        check_panel(((run, run), (run, run)), True)
        for field, bad in (("tf32_matmul", True), ("code_commit", "other"),
                           ("challenger_amp", True), ("source_sha256", {"engine": "f"*64})):
            changed = dict(run, **{field: bad})
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_panel(((run, changed), (run, changed)), True)
        with self.assertRaises(ValueError):
            check_panel(((run,), (None,)), True)

    def test_strict_panel_commands_and_cross_segment_identity(self):
        def sample(name, first, count, weights):
            path = self.directory / f"{name}_s{first}_gpufp32.npz"
            run = dict(schema=1, first=first, groups=count, seed_key=BENCHMARK_KEY,
                       challenger_name=name, champion_name="mortal-v4", rankings=[count] * 4,
                       pts=[90, 45, 0, -135], source_sha256={"engine": "a" * 64},
                       champion_sha256="b" * 64, challenger_sha256=[weights * 64],
                       logs_sha256="d" * 64, code_commit="test", device="cpu",
                       torch_version="test", champion_amp=False, challenger_amp=False,
                       tf32_matmul=False, tf32_cudnn=False)
            points = np.tile([90, 45, 0, -135], (count, 1))
            np.savez(path, seed=np.arange(first, first + count), seed_key=BENCHMARK_KEY,
                     pt4=points, mean=points.mean(axis=1), provenance=json.dumps(run))
            return path

        def compare(script, *args):
            return subprocess.run([sys.executable, str(SCRIPT.with_name(script)),
                                   "--require-provenance", *args], text=True, capture_output=True)

        paths = [sample(name, start, count, weights)
                 for start, count in ((10000, 1000), (14000, 2000))
                 for name, weights in (("base", "e"), ("head", "f"))]
        result = compare("merge12k.py", *paths)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("12k", result.stdout)
        sample("head", 14000, 2000, "c")
        result = compare("merge12k.py", *paths)
        self.assertEqual(result.returncode, 2)
        self.assertIn("challenger differs", result.stderr)
        sample("left", 10000, 25000, "e")
        sample("right", 10000, 10000, "f")
        sample("right", 20000, 15000, "f")
        args = ("left", "right", "--directory", self.directory)
        result = compare("pair100k.py", *args)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("25000", result.stdout)
        sample("right", 20000, 14999, "f")
        result = compare("pair100k.py", *args)
        self.assertEqual(result.returncode, 2)
        self.assertIn("exactly once", result.stderr)

    def test_milestone_requires_exact_coverage_and_valid_rotations(self):
        path = self.directory / "arm_s10000_gpufp32.npz"
        seeds = np.arange(10000, 35000)
        scores = np.tile([90, 45, 0, -135], (len(seeds), 1))
        np.savez(path, seed=seeds, pt4=scores, mean=scores.mean(axis=1))
        self.assertEqual(len(load_milestone(self.directory, "arm", False)[0]), 25000)
        for bad in (seeds[:-1], seeds + 1, np.repeat(10000, len(seeds))):
            np.savez(path, seed=bad, mean=np.zeros(len(bad)))
            with self.assertRaisesRegex(ValueError, "exactly once"):
                load_milestone(self.directory, "arm", False)
        np.savez(path, seed=seeds, pt4=scores[:, :3], mean=np.zeros(len(seeds)))
        with self.assertRaisesRegex(ValueError, "four valid"):
            load_milestone(self.directory, "arm", False)


if __name__ == "__main__":
    unittest.main()
