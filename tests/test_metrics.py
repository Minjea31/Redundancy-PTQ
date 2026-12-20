"""Unit tests for metrics.py."""

import math
import unittest

import numpy as np

from metrics import bootstrap, similarity, spearman, subspace


class TestSimilarity(unittest.TestCase):
    def test_shapes_and_known_values(self) -> None:
        # 3 layers, 2 tokens, 2 hidden dims
        x = np.array(
            [
                [[1.0, 0.0], [0.0, 3.0]],
                [[2.0, 0.0], [0.0, 6.0]],  # scaled copy of layer 0
                [[0.0, 1.0], [-1.0, 0.0]],  # orthogonal to layer 0 per token
            ],
            dtype=np.float32,
        )
        res = similarity(x, seed=2026)
        self.assertEqual(set(res.keys()), {"cosine", "cka", "shuffled", "norm"})
        self.assertEqual(res["norm"].shape, (3,))
        for key in ("cosine", "cka", "shuffled"):
            self.assertEqual(res[key].shape, (3, 3))

        np.testing.assert_allclose(res["norm"], [2.0, 4.0, 1.0], rtol=1e-6, atol=1e-6)
        expected_cos = np.array(
            [
                [1.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        np.testing.assert_allclose(res["cosine"], expected_cos, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            np.diag(res["shuffled"]), [1.0, 1.0, 1.0], rtol=1e-6, atol=1e-6
        )

    def test_cka_matches_double_centered_gram_and_invariance(self) -> None:
        rng = np.random.default_rng(7)
        x = rng.normal(size=(4, 15, 6)).astype(np.float32)
        # Make layer 1 an orthogonal rotation + scaling of layer 0
        q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        x[1] = (2.5 * (x[0] @ q)).astype(np.float32)

        res = similarity(x, seed=123)
        cka = res["cka"]

        # Explicit double-centered Gram reference
        x64 = x.astype(np.float64)
        ref = np.zeros((4, 4), dtype=np.float64)
        grams = []
        for i in range(4):
            k = x64[i] @ x64[i].T
            kc = (
                k
                - k.mean(axis=1, keepdims=True)
                - k.mean(axis=0, keepdims=True)
                + k.mean()
            )
            grams.append(kc)
        for i in range(4):
            for j in range(4):
                denom = np.linalg.norm(grams[i]) * np.linalg.norm(grams[j])
                ref[i, j] = np.sum(grams[i] * grams[j]) / denom if denom > 0 else 0.0

        np.testing.assert_allclose(cka, ref, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(cka[0, 1], 1.0, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(np.diag(cka), np.ones(4), rtol=1e-6, atol=1e-6)

    def test_shuffled_reproducibility(self) -> None:
        rng = np.random.default_rng(99)
        x = rng.normal(size=(3, 20, 8)).astype(np.float32)
        r1 = similarity(x, seed=42)
        r2 = similarity(x, seed=42)
        np.testing.assert_allclose(r1["shuffled"], r2["shuffled"], rtol=0.0, atol=0.0)

    def test_stable_zeros_and_edge_shapes(self) -> None:
        # Layer 0: all zeros; Layer 1: constant across tokens; Layer 2: normal
        x = np.zeros((3, 5, 4), dtype=np.float32)
        x[1, :, :] = np.array([1.0, 2.0, 0.0, 0.0], dtype=np.float32)
        x[2, :, 0] = np.arange(5, dtype=np.float32)

        res = similarity(x, seed=2026)
        for v in res.values():
            self.assertFalse(np.isnan(v).any())
            self.assertFalse(np.isinf(v).any())

        # Layer 0 has zero norm and zero cosine/cka with everything
        self.assertEqual(res["norm"][0], 0.0)
        np.testing.assert_allclose(res["cosine"][0, :], 0.0)
        np.testing.assert_allclose(res["cka"][0, :], 0.0)
        # Constant layer 1 has zero centered Gram, so CKA with everything is 0
        np.testing.assert_allclose(res["cka"][1, :], 0.0)
        self.assertAlmostEqual(res["cka"][2, 2], 1.0, places=6)

        # Empty tokens / layers
        res_t0 = similarity(np.zeros((2, 0, 4), dtype=np.float32))
        self.assertEqual(res_t0["cosine"].shape, (2, 2))
        self.assertEqual(res_t0["norm"].shape, (2,))
        np.testing.assert_allclose(res_t0["cosine"], 0.0)

        res_l0 = similarity(np.zeros((0, 3, 4), dtype=np.float32))
        self.assertEqual(res_l0["cosine"].shape, (0, 0))
        self.assertEqual(res_l0["norm"].shape, (0,))

        with self.assertRaises(ValueError):
            similarity(np.zeros((2, 3), dtype=np.float32))


class TestSubspace(unittest.TestCase):
    def test_known_subspaces_and_svd_equivalence(self) -> None:
        # 3 layers, rank 2, width 4
        v = np.zeros((3, 2, 4), dtype=np.float64)
        # Layer 0: span{e0, e1}
        v[0, 0, 0] = 1.0
        v[0, 1, 1] = 1.0
        # Layer 1: rotated basis of span{e0, e1}
        c, s = math.cos(0.7), math.sin(0.7)
        v[1, 0, :2] = [c, s]
        v[1, 1, :2] = [-s, c]
        # Layer 2: span{e1, e2} (1 shared dim with layer 0 -> mean cos^2 = 0.5)
        v[2, 0, 1] = 1.0
        v[2, 1, 2] = 1.0

        mat = subspace(v)
        expected = np.array(
            [
                [1.0, 1.0, 0.5],
                [1.0, 1.0, 0.5],
                [0.5, 0.5, 1.0],
            ]
        )
        np.testing.assert_allclose(mat, expected, rtol=1e-12, atol=1e-12)

    def test_matches_svd_principal_cosines(self) -> None:
        rng = np.random.default_rng(11)
        layers, rank, width = 4, 3, 10
        bases = []
        for _ in range(layers):
            q, _ = np.linalg.qr(rng.normal(size=(width, rank)))
            bases.append(q.T)
        v = np.stack(bases, axis=0)

        mat = subspace(v)
        ref = np.zeros((layers, layers), dtype=np.float64)
        for i in range(layers):
            for j in range(layers):
                sv = np.linalg.svd(v[i] @ v[j].T, compute_uv=False)
                ref[i, j] = np.mean(sv**2)
        np.testing.assert_allclose(mat, ref, rtol=1e-12, atol=1e-12)

    def test_edge_cases(self) -> None:
        self.assertEqual(subspace(np.zeros((0, 2, 4))).shape, (0, 0))
        np.testing.assert_allclose(subspace(np.zeros((3, 0, 4))), np.zeros((3, 3)))
        with self.assertRaises(ValueError):
            subspace(np.zeros((2, 3)))


class TestSpearman(unittest.TestCase):
    def test_monotonic_and_ties(self) -> None:
        x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        self.assertAlmostEqual(spearman(x, y), 1.0, places=12)
        self.assertAlmostEqual(spearman(x, -y), -1.0, places=12)

        # Ties:
        # a = [1, 2, 2, 4] -> ranks [1.0, 2.5, 2.5, 4.0]
        # b = [10, 20, 30, 40] -> ranks [1.0, 2.0, 3.0, 4.0]
        # Pearson of [1, 2.5, 2.5, 4] and [1, 2, 3, 4]:
        # centered: [-1.5, 0, 0, 1.5] and [-1.5, -0.5, 0.5, 1.5]
        # dot = 4.5, norms = sqrt(4.5) and sqrt(5.0) -> 4.5 / sqrt(22.5) = 3 / sqrt(10)
        a = np.array([1.0, 2.0, 2.0, 4.0])
        b = np.array([10.0, 20.0, 30.0, 40.0])
        self.assertAlmostEqual(spearman(a, b), 3.0 / math.sqrt(10.0), places=12)

        # Identical tie patterns -> 1.0
        self.assertAlmostEqual(spearman(a, a * 2.0), 1.0, places=12)

    def test_edge_cases(self) -> None:
        self.assertTrue(math.isnan(spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])))
        self.assertTrue(math.isnan(spearman([1.0], [2.0])))
        self.assertTrue(math.isnan(spearman([1.0, np.nan], [1.0, 2.0])))
        with self.assertRaises(ValueError):
            spearman([1.0, 2.0], [1.0])


class TestBootstrap(unittest.TestCase):
    def test_exact_and_reproducible(self) -> None:
        counts = np.array([10, 20, 30, 40], dtype=np.float64)
        # Zero delta -> (0.0, 0.0)
        low, high = bootstrap(np.zeros(4), counts, seed=2026, draws=200)
        self.assertAlmostEqual(low, 0.0, places=12)
        self.assertAlmostEqual(high, 0.0, places=12)

        # Constant per-token delta c -> exact expm1(c)
        c = -0.05
        low_c, high_c = bootstrap(c * counts, counts, seed=2026, draws=200)
        self.assertAlmostEqual(low_c, math.expm1(c), places=12)
        self.assertAlmostEqual(high_c, math.expm1(c), places=12)

        # Non-trivial distribution: reproducible and ordered
        rng = np.random.default_rng(5)
        n = 500
        cnt = rng.integers(50, 200, size=n).astype(np.float64)
        dlt = rng.normal(loc=-0.02, scale=0.05, size=n) * cnt
        ci1 = bootstrap(dlt, cnt, seed=2026, draws=1000)
        ci2 = bootstrap(dlt, cnt, seed=2026, draws=1000)
        self.assertEqual(ci1, ci2)
        point_est = math.expm1(dlt.sum() / cnt.sum())
        self.assertLessEqual(ci1[0], point_est)
        self.assertLessEqual(point_est, ci1[1])

    def test_chunked_large_draws_and_validation(self) -> None:
        # Force multiple chunks with small draw count and large n
        n = 5000
        counts = np.ones(n, dtype=np.float64)
        delta = np.linspace(-0.01, 0.01, n)
        low, high = bootstrap(delta, counts, seed=7, draws=1200)
        self.assertLess(low, high)

        with self.assertRaises(ValueError):
            bootstrap([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            bootstrap([], [])
        with self.assertRaises(ValueError):
            bootstrap([1.0], [1.0], draws=0)
        with self.assertRaises(ValueError):
            bootstrap([1.0, 2.0], [1.0, -1.0])
        with self.assertRaises(ValueError):
            bootstrap([1.0, 2.0], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
