"""Regression checks for paired rotation training and one-switch audits."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from replay_checks import audit_wall, first_trigger, verify_branches, wall_mean
from rotation_train import fit, held_out_centers, initial_seat, matched_indices
from rotation_policy import proposals


class RotationTest(unittest.TestCase):
    def test_matched_sampling_is_order_independent(self):
        wall = np.repeat(1, 7)
        seat = np.array([0, 1, 2, 3, 1, 2, 3])
        index = np.array([0, 0, 0, 0, 1, 1, 1])
        actual = matched_indices(wall, seat, index, 123)
        self.assertEqual(actual.shape, (4, 1))
        reverse = matched_indices(wall[::-1], seat[::-1], index[::-1], 123)
        np.testing.assert_array_equal(actual, 6 - reverse)
        self.assertEqual(seat[actual[0, 0]], initial_seat(1, 123))
        with self.assertRaises(ValueError):
            matched_indices(wall, seat, index * 0, 123)

    def test_fold_exclusion(self):
        hist = np.zeros((5, 36, 2))
        prior = np.ones((5, 2))
        baseline = held_out_centers(hist, prior)
        hist[2, 5] = [99, 1]
        prior[2] = [99, 1]
        updated = held_out_centers(hist, prior)
        np.testing.assert_array_equal(updated[2], baseline[2])
        self.assertNotEqual(updated[0, 5], baseline[0, 5])

    def test_training_budget_first_epoch_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            n = 400
            rows = dict(wall=np.repeat(np.arange(100), 4), seat=np.tile(np.arange(4), 100),
                        index=np.zeros(n, dtype=int), bucket=np.arange(n) % 36,
                        reward=np.tile([2, 1, 0, -3], 100), choices=np.tile([1, 2, 1], (n, 1)),
                        x=np.random.default_rng(5).standard_normal((n, 1024), dtype=np.float32))
            np.savez(root / "b000.npz", **rows, first=0, key=123)
            args = (root, root / "out", 0, 100, 123, "cpu")
            plan = fit(*args)
            self.assertEqual((plan["steps_per_arm"], plan["rows_per_arm"]), (4, n))
            self.assertEqual(plan, fit(*args))
            state = [torch.load(root / "out" / f"{arm}.resume.pt", weights_only=True)
                     for arm in ("repeat", "rotate")]
            self.assertEqual(state[0]["first_epoch"], state[1]["first_epoch"])
            self.assertFalse(torch.equal(state[0]["head"]["weight"], state[1]["head"]["weight"]))
            rows["reward"][0] = 0
            np.savez(root / "b000.npz", **rows, first=0, key=123)
            with self.assertRaisesRegex(ValueError, "different run"):
                fit(*args)

    def test_shadow_excludes_kan_and_non_discard_actions(self):
        obs = torch.zeros((3, 2, 34))
        obs[1, 1, 0] = 1
        mask = torch.zeros((3, 46), dtype=torch.bool)
        mask[:, :2] = True
        mask[2, 37] = True
        q = torch.full((3, 46), -torch.inf)
        q[:, :2] = torch.tensor([1., .96])
        phi = torch.zeros((3, 37))
        phi[:, 1] = .1
        *_, switches, probabilities = proposals(obs, mask, phi, q, torch.nn.Identity(), 1)
        self.assertEqual(switches.tolist(), [True, False, False])
        self.assertAlmostEqual(float(probabilities[0]), .05497, places=4)

    def test_first_trigger_zero_and_complete_audit(self):
        def events():
            yield False
            yield True
            self.fail("read beyond first trigger")
        self.assertIs(first_trigger(events(), bool), True)
        self.assertEqual(wall_mean({0: 45, 1: None, 2: None, 3: None}), 11.25)
        with self.assertRaises(ValueError):
            wall_mean({0: None})
        self.assertTrue(audit_wall(123, 456, every=1))
        calls = []
        def singleton(spec):
            calls.append(spec)
            return SimpleNamespace(final_scores=[spec])
        specs = list(range(8))
        batch = [SimpleNamespace(final_scores=[i]) for i in specs]
        verify_branches(specs, batch, singleton, lambda *_: None)
        self.assertEqual(calls, specs)


if __name__ == "__main__":
    unittest.main()
