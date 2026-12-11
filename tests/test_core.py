import json
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DAVI = ROOT / "davi"
sys.path.insert(0, str(DAVI))

import cube_np as cube
import mlp


class CubeTests(unittest.TestCase):
    def test_move_table_shape_and_bijections(self):
        self.assertEqual(cube.PERMS.shape, (18, 54))
        expected = np.arange(54)
        for permutation in cube.PERMS:
            np.testing.assert_array_equal(np.sort(permutation), expected)

    def test_each_quarter_turn_has_order_four(self):
        for face in range(6):
            state = cube.SOLVED.copy()
            permutation = cube.PERMS[3 * face]
            for _ in range(4):
                state = state[permutation]
            np.testing.assert_array_equal(state, cube.SOLVED)

    def test_encoding_shape(self):
        states = np.stack([cube.SOLVED, cube.SOLVED])
        encoded = cube.encode(states)
        self.assertEqual(encoded.shape, (2, 324))
        np.testing.assert_array_equal(encoded.sum(axis=1), np.array([54.0, 54.0]))


class ModelTests(unittest.TestCase):
    def test_forward_and_gradient_shapes(self):
        params = mlp.init([4, 8, 1], seed=7)
        x = np.zeros((3, 4), dtype=np.float32)
        y = np.ones(3, dtype=np.float32)
        prediction = mlp.forward(params, x)
        loss, gradients = mlp.loss_and_grads(params, x, y)
        self.assertEqual(prediction.shape, (3,))
        self.assertTrue(np.isfinite(loss))
        trainable = {key for key in params if key.startswith(("W", "b"))}
        self.assertEqual(set(gradients), trainable)
        for key in trainable:
            self.assertEqual(gradients[key].shape, params[key].shape)


class ResultArtifactTests(unittest.TestCase):
    def test_headline_benchmark_artifact(self):
        path = DAVI / "runs" / "bench1000_w16384.json"
        data = json.loads(path.read_text())
        summary = data["summary"]
        self.assertEqual(summary["n"], 1000)
        self.assertEqual(summary["solve_rate"], 1.0)
        self.assertAlmostEqual(summary["htm_mean"], 20.675, places=3)

    def test_exact_domain_artifact(self):
        path = DAVI / "noise_equilibrium_results" / "results.json"
        data = json.loads(path.read_text())
        self.assertEqual(data["enumeration"]["8-puzzle"]["states"], 181440)
        self.assertEqual(data["enumeration"]["2x2x2"]["states"], 3674160)
        self.assertEqual(data["verdicts"]["8-puzzle"]["verdict"], "REJECTED")
        self.assertEqual(data["verdicts"]["2x2x2"]["verdict"], "NOT REJECTED")


if __name__ == "__main__":
    unittest.main()
