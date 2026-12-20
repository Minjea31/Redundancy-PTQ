"""Unit tests for svcca.py."""

import unittest

import numpy as np

from svcca import svcca


class TestSVCCA(unittest.TestCase):
    def test_duplicate_and_basic_properties(self):
        rng = np.random.default_rng(0)
        layer0 = rng.normal(size=(25, 10))
        layer1 = layer0.copy()
        layer2 = rng.normal(size=(25, 10))
        x = np.stack([layer0, layer1, layer2], axis=0)

        sim, ranks = svcca(x, rank=16, energy=0.99)
        self.assertEqual(sim.shape, (3, 3))
        self.assertEqual(ranks.shape, (3,))
        self.assertTrue(np.issubdtype(sim.dtype, np.floating))
        self.assertTrue(np.issubdtype(ranks.dtype, np.integer))
        np.testing.assert_allclose(sim, sim.T, atol=1e-12)
        self.assertTrue(np.all((sim >= 0.0) & (sim <= 1.0)))
        np.testing.assert_allclose(np.diag(sim), [1.0, 1.0, 1.0], atol=1e-12)
        self.assertAlmostEqual(sim[0, 1], 1.0, places=12)
        self.assertEqual(ranks[0], ranks[1])

    def test_orthogonal_and_shift_invariance_both_gram_paths(self):
        rng = np.random.default_rng(1)
        for n, d in [(25, 8), (12, 30)]:
            with self.subTest(n=n, d=d):
                base = rng.normal(size=(n, d))
                q, _ = np.linalg.qr(rng.normal(size=(d, d)))
                shift = rng.normal(size=(1, d)) * 50.0
                transformed = base @ q + shift
                x = np.stack([base, transformed], axis=0)

                sim, ranks = svcca(x, rank=16, energy=0.99)
                self.assertEqual(ranks[0], ranks[1])
                self.assertAlmostEqual(sim[0, 1], 1.0, places=10)

    def test_constant_layers_zero_entries_including_diagonal(self):
        rng = np.random.default_rng(2)
        n, d = 20, 6
        active = rng.normal(size=(n, d))
        zeros = np.zeros((n, d), dtype=np.float64)
        const = np.full((n, d), 7.25, dtype=np.float64)
        x = np.stack([active, zeros, const], axis=0)

        sim, ranks = svcca(x, rank=16, energy=0.99)
        self.assertGreater(ranks[0], 0)
        self.assertEqual(ranks[1], 0)
        self.assertEqual(ranks[2], 0)
        self.assertAlmostEqual(sim[0, 0], 1.0, places=12)
        np.testing.assert_array_equal(sim[1, :], np.zeros(3))
        np.testing.assert_array_equal(sim[:, 1], np.zeros(3))
        np.testing.assert_array_equal(sim[2, :], np.zeros(3))
        np.testing.assert_array_equal(sim[:, 2], np.zeros(3))

    def test_rank_caps_and_energy_selection(self):
        rng = np.random.default_rng(3)
        # Cap by floor((n - 1) / 3): n=10 -> cap=3
        x_small_n = rng.normal(size=(2, 10, 20))
        _, ranks_small_n = svcca(x_small_n, rank=16, energy=0.99)
        self.assertTrue(np.all(ranks_small_n <= 3))
        self.assertTrue(np.all(ranks_small_n >= 1))

        # Cap by explicit rank parameter when smaller than floor((n - 1) / 3)
        x_large_n = rng.normal(size=(2, 40, 15))
        _, ranks_capped = svcca(x_large_n, rank=4, energy=0.999)
        self.assertTrue(np.all(ranks_capped == 4))

        # Exact energy threshold selection on known singular values [10, 3, 1]
        # Squared singular values: [100, 9, 1], total = 110 -> cum = [0.9091, 0.9909, 1.0]
        u, _ = np.linalg.qr(rng.normal(size=(30, 3)))
        u = u - u.mean(axis=0, keepdims=True)
        u, _ = np.linalg.qr(u)
        v, _ = np.linalg.qr(rng.normal(size=(6, 3)))
        layer = u @ np.diag([10.0, 3.0, 1.0]) @ v.T
        x_spec = layer[None, :, :]

        _, r_90 = svcca(x_spec, rank=16, energy=0.90)
        _, r_95 = svcca(x_spec, rank=16, energy=0.95)
        _, r_995 = svcca(x_spec, rank=16, energy=0.995)
        self.assertEqual(r_90[0], 1)
        self.assertEqual(r_95[0], 2)
        self.assertEqual(r_995[0], 3)

    def test_minimum_examples_boundary(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(2, 4, 5))
        sim, ranks = svcca(x, rank=16, energy=0.99)
        self.assertEqual(sim.shape, (2, 2))
        np.testing.assert_array_equal(ranks, [1, 1])

    def test_invalid_inputs(self):
        rng = np.random.default_rng(5)
        valid = rng.normal(size=(2, 10, 4))

        # Invalid shapes and n < 4
        for bad in [
            np.zeros((10, 4)),
            np.zeros((1, 2, 10, 4)),
            np.zeros((0, 10, 4)),
            np.zeros((2, 10, 0)),
            np.zeros((2, 3, 4)),
            np.zeros((2, 1, 4)),
        ]:
            with self.subTest(shape=bad.shape):
                with self.assertRaises(ValueError):
                    svcca(bad)

        # Non-finite values
        for bad_val in [np.nan, np.inf, -np.inf]:
            arr = valid.copy()
            arr[1, 3, 2] = bad_val
            with self.subTest(bad_val=bad_val):
                with self.assertRaises(ValueError):
                    svcca(arr)

        # Invalid dtypes
        with self.assertRaises(ValueError):
            svcca(valid.astype(np.complex128))
        with self.assertRaises(ValueError):
            svcca(valid > 0)

        # Invalid rank
        for bad_rank in [0, -2, 1.5, True, "4"]:
            with self.subTest(bad_rank=bad_rank):
                with self.assertRaises(ValueError):
                    svcca(valid, rank=bad_rank)

        # Invalid energy
        for bad_energy in [0.0, -0.1, 1.01, np.nan, np.inf, False, "0.99"]:
            with self.subTest(bad_energy=bad_energy):
                with self.assertRaises(ValueError):
                    svcca(valid, energy=bad_energy)


if __name__ == "__main__":
    unittest.main()
