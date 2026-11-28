"""Regressions for seed-key isolation in duplicate evaluation."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


SCRIPT = Path(__file__).with_name("group_ci.py")
BENCHMARK_KEY = 20260711
OTHER_KEY = 12345


class GroupCITest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.dump = self.directory / "scores.npz"

    def log(self, seed, key, rotation, *, ended=True):
        scores = [43_000, 29_000, 20_000, 8_000]
        if key == OTHER_KEY or (seed == 10001 and rotation == "a"):
            scores.reverse()
        events = [{"type": "start_kyoku", "scores": scores}]
        if ended:
            events.append({"type": "end_game"})
        path = self.directory / f"{seed}_{key}_{rotation}.json.gz"
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for event in events:
                handle.write(json.dumps(event) + "\n")

    def score(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--strict", "--log-dir", str(self.directory),
             "--seed-lo", "10000", "--seed-hi", "10001", "--dump", str(self.dump), *args],
            capture_output=True, text=True,
        )

    def test_mixed_keys_cannot_complete_one_group(self):
        for seed in (10000, 10001):
            for rotation in "ab":
                self.log(seed, BENCHMARK_KEY, rotation)
            for rotation in "cd":
                self.log(seed, OTHER_KEY, rotation)

        mixed = self.score()
        self.assertEqual(mixed.returncode, 2, mixed.stdout + mixed.stderr)
        self.assertIn("mixed seed keys", mixed.stdout)
        self.assertFalse(self.dump.exists())

        filtered = self.score("--seed-key", str(BENCHMARK_KEY))
        self.assertEqual(filtered.returncode, 2, filtered.stdout + filtered.stderr)
        self.assertFalse(self.dump.exists())

    def test_explicit_key_selects_only_its_own_games(self):
        for seed in (10000, 10001):
            for rotation in "abcd":
                self.log(seed, BENCHMARK_KEY, rotation)
                self.log(seed, OTHER_KEY, rotation)

        result = self.score("--seed-key", str(BENCHMARK_KEY))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        with np.load(self.dump) as scores:
            self.assertEqual(scores["seed"].tolist(), [10000, 10001])
            self.assertEqual(scores["pt4"][0].tolist(), [90, 45, 0, -135])

    def test_existing_single_key_invocation_still_works(self):
        for seed in (10000, 10001):
            for rotation in "abcd":
                self.log(seed, BENCHMARK_KEY, rotation)

        result = self.score()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.dump.exists())

    def test_unfinished_rotation_still_fails(self):
        for seed in (10000, 10001):
            for rotation in "abcd":
                self.log(seed, BENCHMARK_KEY, rotation, ended=(seed, rotation) != (10000, "a"))

        result = self.score("--seed-key", str(BENCHMARK_KEY))
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertFalse(self.dump.exists())


if __name__ == "__main__":
    unittest.main()
