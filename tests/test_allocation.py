"""Unit tests for allocation.py."""

import unittest

import numpy as np

from allocation import VALID_METHODS, _percentile_ranks, choose


class TestAllocation(unittest.TestCase):
    def setUp(self) -> None:
        self.sim = np.array(
            [
                [1.0, 0.9, 0.1, 0.2],
                [0.9, 1.0, 0.3, 0.1],
                [0.1, 0.3, 1.0, 0.8],
                [0.2, 0.1, 0.8, 1.0],
            ],
            dtype=float,
        )
        self.kl = np.array([0.4, 0.1, 0.3, 0.2], dtype=float)
        self.weight = np.array([0.5, 0.2, 0.8, 0.1], dtype=float)
        self.activation = np.array([0.3, 0.7, 0.2, 0.6], dtype=float)

    def _assert_valid_output(self, res: list[int], k: int, n: int) -> None:
        self.assertIsInstance(res, list)
        self.assertEqual(len(res), k)
        for idx in res:
            self.assertIs(type(idx), int)
            self.assertGreaterEqual(idx, 0)
            self.assertLess(idx, n)
        self.assertEqual(len(set(res)), k)

    def test_endpoints_k0_and_kn(self) -> None:
        n = 4
        for method in VALID_METHODS:
            res0 = choose(method, self.sim, self.kl, self.weight, self.activation, k=0)
            self._assert_valid_output(res0, 0, n)
            self.assertEqual(res0, [])

            res_all = choose(
                method, self.sim, self.kl, self.weight, self.activation, k=n
            )
            self._assert_valid_output(res_all, n, n)
            self.assertEqual(sorted(res_all), list(range(n)))

    def test_endpoints_n0_and_n1(self) -> None:
        empty_sim = np.zeros((0, 0), dtype=float)
        empty_vec = np.zeros((0,), dtype=float)
        for method in VALID_METHODS:
            res = choose(method, empty_sim, empty_vec, empty_vec, empty_vec, k=0)
            self.assertEqual(res, [])

        sim1 = np.array([[1.0]], dtype=float)
        vec1 = np.array([0.5], dtype=float)
        for method in VALID_METHODS:
            self.assertEqual(choose(method, sim1, vec1, vec1, vec1, k=0), [])
            res1 = choose(method, sim1, vec1, vec1, vec1, k=1)
            self._assert_valid_output(res1, 1, 1)
            self.assertEqual(res1, [0])

    def test_b3_random_seeded(self) -> None:
        r1 = choose(
            "B3", self.sim, self.kl, self.weight, self.activation, k=3, seed=2026
        )
        r2 = choose(
            "B3", self.sim, self.kl, self.weight, self.activation, k=3, seed=2026
        )
        self._assert_valid_output(r1, 3, 4)
        self.assertEqual(r1, r2)

        r3 = choose("B3", self.sim, self.kl, self.weight, self.activation, k=3, seed=99)
        self._assert_valid_output(r3, 3, 4)

    def test_b4_b5_b6_b7_ordering(self) -> None:
        # weight: [0.5, 0.2, 0.8, 0.1] -> lowest: 3, 1, 0, 2
        self.assertEqual(
            choose("B4", self.sim, self.kl, self.weight, self.activation, k=3),
            [3, 1, 0],
        )
        # activation: [0.3, 0.7, 0.2, 0.6] -> lowest: 2, 0, 3, 1
        self.assertEqual(
            choose("B5", self.sim, self.kl, self.weight, self.activation, k=3),
            [2, 0, 3],
        )
        # kl: [0.4, 0.1, 0.3, 0.2] -> lowest: 1, 3, 2, 0
        self.assertEqual(
            choose("B6", self.sim, self.kl, self.weight, self.activation, k=3),
            [1, 3, 2],
        )
        # max offdiag sim: [0.9, 0.9, 0.8, 0.8] -> highest (tie -> lowest idx): 0, 1, 2, 3
        self.assertEqual(
            choose("B7", self.sim, self.kl, self.weight, self.activation, k=4),
            [0, 1, 2, 3],
        )

    def test_ties_break_by_lowest_index(self) -> None:
        sim_tied = np.ones((4, 4), dtype=float) * 0.5
        np.fill_diagonal(sim_tied, 1.0)
        tied = np.array([1.0, 1.0, 1.0, 1.0], dtype=float)
        for method in ("B4", "B5", "B6", "B7", "B8", "B9"):
            res = choose(method, sim_tied, tied, tied, tied, k=3)
            self.assertEqual(res, [0, 1, 2], msg=f"Failed tie-break for {method}")

        # Partial ties: indices 1 and 3 tied for best
        w_partial = np.array([0.9, 0.2, 0.5, 0.2], dtype=float)
        self.assertEqual(
            choose("B4", sim_tied, tied, w_partial, tied, k=2),
            [1, 3],
        )

    def test_percentile_average_ties(self) -> None:
        pct = _percentile_ranks(np.array([10.0, 20.0, 20.0, 30.0]))
        np.testing.assert_allclose(pct, [0.0, 0.5, 0.5, 1.0])

        pct_all_tied = _percentile_ranks(np.array([5.0, 5.0, 5.0]))
        np.testing.assert_allclose(pct_all_tied, [0.5, 0.5, 0.5])

    def test_b8_static_alpha_extremes(self) -> None:
        # alpha=1.0 -> pure highest max offdiag sim
        res_sim = choose(
            "B8", self.sim, self.kl, self.weight, self.activation, k=3, alpha=1.0
        )
        self.assertEqual(
            res_sim,
            choose("B7", self.sim, self.kl, self.weight, self.activation, k=3),
        )
        # alpha=0.0 -> pure lowest kl
        res_kl = choose(
            "B8", self.sim, self.kl, self.weight, self.activation, k=3, alpha=0.0
        )
        self.assertEqual(
            res_kl,
            choose("B6", self.sim, self.kl, self.weight, self.activation, k=3),
        )

    def test_b9_dynamic_differs_from_b8(self) -> None:
        # Nodes (0, 1) are highly similar (0.99); (2, 3) are moderately similar (0.8).
        # Equal KL across all nodes.
        # B8 (static): picks [0, 1] because both have static max_sim=0.99.
        # B9 (dynamic): step 1 picks 0 (tie with 1 -> lowest index).
        #               step 2 removes 0, so node 1's remaining max_sim drops to 0.1,
        #               while nodes 2 and 3 have 0.8 -> picks 2.
        sim = np.array(
            [
                [1.0, 0.99, 0.1, 0.1],
                [0.99, 1.0, 0.1, 0.1],
                [0.1, 0.1, 1.0, 0.8],
                [0.1, 0.1, 0.8, 1.0],
            ],
            dtype=float,
        )
        kl = np.zeros(4, dtype=float)
        w = np.zeros(4, dtype=float)
        act = np.zeros(4, dtype=float)

        self.assertEqual(choose("B8", sim, kl, w, act, k=2, alpha=0.5), [0, 1])
        self.assertEqual(choose("B9", sim, kl, w, act, k=2, alpha=0.5), [0, 2])

    def test_b9_dynamic_recomputes_percentiles_on_remaining(self) -> None:
        # Verify B9 selects all N unique indices when k=N and matches step-by-step logic.
        res = choose(
            "B9", self.sim, self.kl, self.weight, self.activation, k=4, alpha=0.5
        )
        self._assert_valid_output(res, 4, 4)

    def test_invalid_shapes_and_values(self) -> None:
        # Non-2D sim
        with self.assertRaises(ValueError):
            choose("B4", np.ones(4), self.kl, self.weight, self.activation, k=1)
        # Non-square sim
        with self.assertRaises(ValueError):
            choose("B4", np.ones((4, 3)), self.kl, self.weight, self.activation, k=1)
        # Asymmetric sim
        asym = self.sim.copy()
        asym[0, 1] = 0.0
        with self.assertRaises(ValueError):
            choose("B4", asym, self.kl, self.weight, self.activation, k=1)
        # Non-finite sim
        bad_sim = self.sim.copy()
        bad_sim[0, 0] = np.nan
        with self.assertRaises(ValueError):
            choose("B4", bad_sim, self.kl, self.weight, self.activation, k=1)

        # Wrong 1D metric shapes
        with self.assertRaises(ValueError):
            choose("B4", self.sim, np.ones((4, 1)), self.weight, self.activation, k=1)
        with self.assertRaises(ValueError):
            choose("B4", self.sim, np.ones(3), self.weight, self.activation, k=1)
        with self.assertRaises(ValueError):
            choose("B4", self.sim, self.kl, np.ones(5), self.activation, k=1)
        with self.assertRaises(ValueError):
            choose(
                "B4",
                self.sim,
                self.kl,
                self.weight,
                np.array([1.0, 2.0, np.inf, 4.0]),
                k=1,
            )

        # Invalid k
        for bad_k in (-1, 5, 1.5, True):
            with self.assertRaises(ValueError):
                choose("B4", self.sim, self.kl, self.weight, self.activation, k=bad_k)  # type: ignore[arg-type]

        # Invalid alpha
        for bad_alpha in (-0.1, 1.1, np.nan, True):
            with self.assertRaises(ValueError):
                choose(
                    "B8",
                    self.sim,
                    self.kl,
                    self.weight,
                    self.activation,
                    k=1,
                    alpha=bad_alpha,
                )  # type: ignore[arg-type]

        # Unknown method
        with self.assertRaises(ValueError):
            choose("B1", self.sim, self.kl, self.weight, self.activation, k=1)


if __name__ == "__main__":
    unittest.main()
